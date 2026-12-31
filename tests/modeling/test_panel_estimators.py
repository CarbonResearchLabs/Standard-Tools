"""Fitting contracts and numerical controls for the built-in panel estimators."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.adapters import RankingAdapter
from standard_quant_tools.modeling.engine import run_experiment
from standard_quant_tools.modeling.estimators.hazard import DiscreteHazard
from standard_quant_tools.modeling.estimators.objectives import (
    ListNetLinear,
    VarianceLogLink,
)
from standard_quant_tools.modeling.estimators.registry import validate_params
from standard_quant_tools.modeling.estimators.splines import (
    SplineClassifier,
    SplineRegressor,
)
from standard_quant_tools.modeling.estimators.temporal import CausalConvRegressor
from standard_quant_tools.modeling.estimators.workspace import extra_fit_bytes
from standard_quant_tools.modeling.plan import plan_experiment
from standard_quant_tools.modeling.preprocessing import FoldContext, apply_pipeline
from standard_quant_tools.modeling.registry.model_registry import (
    load_model,
    load_preprocessing_state,
)
from standard_quant_tools.modeling.samples import SampleIndex
from standard_quant_tools.modeling.scoring import _survival_time_grid
from standard_quant_tools.modeling.specs import ModelSpec, RankingSpec, SearchSpec
from standard_quant_tools.modeling.validation.ranking import ndcg_at_k, relevance_grades
from standard_quant_tools.modeling.validation.search import _score
from standard_quant_tools.modeling.validation.variance import qlike, variance_metrics

from .test_ranking import _ranking_dataset, _ranking_spec
from .test_survival import _planted_dataset, _spec


def _regression(name, **kwargs):
    return ModelSpec(
        task="regression",
        estimator={"type": name},
        validation={"train_window": 80, "test_window": 30, "embargo": 5},
        **kwargs,
    )


def test_xgboost_query_weights_are_not_mistaken_for_row_weights():
    panel = _ranking_dataset(n_dates=3, n_entities=4)["panel"].iloc[::-1]
    x = panel[["f1", "f2"]]
    index = SampleIndex.from_frame(panel)
    y = panel["target"].to_numpy()
    w = np.repeat([0.9, 0.5, 0.25], 4)
    spec = _ranking_spec("xgboost_ranker")
    prepared = RankingAdapter().prepare(spec, index, x, y, w)
    np.testing.assert_array_equal(prepared.sample_weight, [0.25, 0.5, 0.9])
    w[0] = 0.4
    with pytest.raises(ValidationError, match="one weight per date"):
        RankingAdapter().prepare(spec, index, x, y, w)
    linear = RankingAdapter().prepare(_ranking_spec("listnet_linear"), index, x, y, w)
    np.testing.assert_array_equal(linear.sample_weight, w[::-1])


def test_listnet_group_weights_and_degenerate_queries():
    # Opposite orderings in the two dates offset each other until one
    # receives more weight. A constant-grade query carries no information.
    x = np.array([[-1], [1], [-1], [1], [-10], [20]], dtype=float)
    y = np.array([0, 1, 1, 0, 1, 1])
    neutral = ListNetLinear().fit(x, y, group=[2, 2, 2])
    assert neutral.n_queries_ == 2 and neutral.skipped_queries_ == 1
    assert neutral.coef_[0] == pytest.approx(0, abs=1e-9)
    model = ListNetLinear().fit(
        x, y, group=[2, 2, 2], sample_weight=[10, 10, 1, 1, 1, 1]
    )
    assert model.coef_[0] > 0
    # Doubling the universe on the first date retains one unit of loss.
    repeated = ListNetLinear().fit(
        x[[0, 1, 0, 1, 2, 3]], y[[0, 1, 0, 1, 2, 3]], group=[4, 2]
    )
    np.testing.assert_allclose(repeated.coef_, neutral.coef_, atol=1e-12)
    with pytest.raises(ValidationError, match="distinct"):
        ListNetLinear().fit(x, y, group=[2, 2, 2], sample_weight=[1, 0, 0, 1, 1, 1])
    for invalid in ([0, 6], [2, 3], [2.5, 3.5], [True, True]):
        with pytest.raises(ValidationError, match="query sizes"):
            ListNetLinear().fit(x, y, group=invalid)


def test_ndcg_search_matches_requested_evaluation_and_honors_large_cutoffs():
    y = np.array([5.0, 2.0, 3.0, 1.0, 10.0, 25.0])
    pred = np.array([3.0, 2.0, 1.0, 2.0, 0.0, 1.0])
    dates = np.repeat([1, 2], 3)
    spec = RankingSpec(n_grades=2, ndcg_at=[1, 3])
    grades = relevance_grades(y, dates, 2)
    actual = _score("ranking", "ndcg", y, pred, None, dates, ranking_spec=spec)
    assert actual == ndcg_at_k(pred, grades, dates, 1)
    assert actual != ndcg_at_k(pred, grades, dates, 3)
    assert ndcg_at_k(pred, grades, dates, 10**12) == ndcg_at_k(pred, grades, dates, 3)
    experiment = _ranking_spec(
        "listnet_linear",
        ranking=spec,
        search=SearchSpec(scoring="ndcg", param_grid={"temperature": [1.0, 2.0]}),
    )
    result = run_experiment(
        _ranking_dataset(n_entities=8), experiment, "ds", register=False
    )
    report = result["validation_report"]["final_search"]
    assert report["searched"] and report["ndcg_at"] == 1 and report["n_grades"] == 2
    assert report["best_score"] == max(c["score"] for c in report["candidates"])
    with pytest.raises(ValueError, match="ranking"):
        _regression("ridge", search=experiment.search)


def test_variance_constant_mle_bounds_and_loss():
    x = np.ones((4, 1))
    y = np.array([0.0, 0.01, 0.03, 0.05])
    w = np.array([1, 3, 2, 0])
    model = VarianceLogLink().fit(x, y, sample_weight=w)
    np.testing.assert_allclose(model.predict(x), np.average(y, weights=w))
    pred = model.predict(x)
    assert qlike(y, pred) == pytest.approx(np.mean(np.log(pred) + y / pred))
    assert _score("regression", "neg_qlike", y, pred, None, np.arange(4)) == -qlike(
        y, pred
    )
    assert VarianceLogLink(floor=1e-9).fit(x, np.zeros(4)).predict(x)[
        0
    ] == pytest.approx(1e-9)
    with pytest.raises(ValidationError, match="nonnegative"):
        VarianceLogLink().fit(x, -y)
    with pytest.raises(ValidationError, match="floor < ceiling"):
        validate_params(
            "regression", "variance_log_link", {"floor": 0.5, "ceiling": 0.01}
        )
    with pytest.raises(ValidationError, match="positive"):
        qlike(y, y)
    with pytest.raises(ValueError, match="variance_log_link"):
        _regression(
            "ridge", search=SearchSpec(scoring="neg_qlike", param_grid={"alpha": [1.0]})
        )


def test_variance_log_link_in_walk_forward_search():
    dataset = _ranking_dataset(n_dates=155, n_entities=8)
    spec = _regression(
        "variance_log_link",
        search=SearchSpec(scoring="neg_qlike", param_grid={"alpha": [0.001, 100.0]}),
    )
    with pytest.raises(ValidationError, match="future_realized_variance"):
        run_experiment(dataset, spec, "variance", register=False)
    dataset["target_id"] = "future_realized_variance:5"
    panel = dataset["panel"]
    panel["target"] = np.exp(0.5 * panel["f1"]) * 1e-4
    result = run_experiment(dataset, spec, "variance", register=False)
    metrics = result["oos_metrics"]
    assert metrics["qlike_improvement"] > 0
    assert metrics["qlike_improvement"] == pytest.approx(
        metrics["baseline_mean_qlike"] - metrics["qlike"]
    )
    assert 0.95 < metrics["variance_calibration_ratio"] < 1.05
    report = result["validation_report"]["final_search"]
    assert report["searched"] and report["best_params"]["alpha"] == 0.001


def test_variance_diagnostics_use_only_training_labels_for_the_benchmark():
    realized = np.array([0.0, 0.0])
    forecast = np.array([2e-5, 3e-5])
    # log(1) + 0 / 1 = 0. Relative loss cannot divide by this baseline.
    zero_loss = variance_metrics(realized, forecast, train_y=np.array([0.0, 2.0]))
    assert zero_loss["baseline_mean_qlike"] == 0
    assert zero_loss["qlike_improvement"] == -zero_loss["qlike"]
    assert zero_loss["variance_calibration_ratio"] == 0
    flat = variance_metrics(realized, forecast, train_y=realized)
    assert all(np.isfinite(list(flat.values())))
    assert flat["qlike_improvement"] < 0
    calibrated = variance_metrics(forecast[::-1], forecast)
    assert calibrated["variance_calibration_ratio"] == 1
    assert "baseline_mean_qlike" not in calibrated
    assert calibrated["mean_realized_variance"] == pytest.approx(2.5e-5)
    extreme = np.full(4, 1e308)
    metrics = variance_metrics(extreme, extreme, train_y=extreme)
    assert all(np.isfinite(list(metrics.values())))
    with pytest.raises(ValidationError, match="training"):
        variance_metrics(realized, forecast, train_y=-forecast)


def test_splines_flat_tails_constant_column_and_zero_weight_outlier():
    x = np.linspace(-2, 2, 401)
    X = np.column_stack([x, np.ones_like(x)])
    weights = np.ones(len(x))
    weights[-1] = 0
    X[-1] = [1e7, 9]
    model = SplineRegressor(alpha=0.001, n_knots=8).fit(X, x**2, weights)
    assert model.maxima_[0] < 2.0
    assert np.mean((model.predict(X[:-1]) - x[:-1] ** 2) ** 2) < 1e-4
    np.testing.assert_allclose(model.predict(X[-2:]), model.predict(X[-2:-1])[0])
    classifier = SplineClassifier().fit(X, (x**2 > 1).astype(int), weights)
    proba = classifier.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert (classifier.predict(X) == (x**2 > 1)).mean() > 0.96


def test_discrete_hazard_censoring_and_endpoint_contract():
    X = np.arange(7, dtype=float)[:, None]
    labels = np.array([[1, 1], [2, 1], [3, 1], [1.5, 0], [2, 0], [0.25, 0], [9, 1]])
    fitted = DiscreteHazard(risk_horizon=2).fit(X, labels, [1, 1, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(fitted.time_grid_, [1, 2, 3])
    np.testing.assert_array_equal(fitted.n_at_risk_, [5, 3, 1])
    np.testing.assert_array_equal(fitted.n_events_, [1, 1, 1])
    grid, knots = _survival_time_grid(fitted, None, "test", None, 20)
    np.testing.assert_array_equal(grid, [0, 1, 2, 3])
    assert knots is None
    curves = fitted.predict_survival_function(X, [0, 0.5, 1, 2, 3, 4])
    assert np.all(curves[:, :2] == 1)
    assert np.all(np.diff(curves, axis=1) <= 0)
    assert np.all((0 <= curves) & (curves <= 1))
    np.testing.assert_array_equal(curves[:, -2], curves[:, -1])
    np.testing.assert_allclose(fitted.predict(X), 1 - curves[:, 3])
    with pytest.raises(ValidationError, match="observed event"):
        DiscreteHazard().fit(X, labels, [0, 0, 0, 1, 1, 1, 0])


def test_discrete_hazard_evaluates_censored_labels():
    dataset = _planted_dataset(n_dates=245, n_entities=12)
    result = run_experiment(dataset, _spec("discrete_hazard"), "hazard", register=False)
    assert result["oos_metrics"]["concordance"] > 0.65
    assert 0 < result["oos_metrics"]["integrated_brier"] < 0.5


def test_temporal_history_is_per_row_and_reproducible():
    X = pd.DataFrame(
        np.random.default_rng(17).normal(size=(600, 4)),
        columns=["f__lag2", "f", "other", "f__lag1"],
    )
    y = np.tanh(1.5 * (X["f__lag2"] - X["f__lag1"]))
    model = CausalConvRegressor(epochs=50).fit(X, y)
    np.testing.assert_array_equal(model.channels_, [[0, 3, 1]])
    pred = model.predict(X)
    assert np.corrcoef(pred, y)[0, 1] > 0.95
    np.testing.assert_allclose(model.predict(X.iloc[::-1]), pred[::-1], atol=1e-12)
    np.testing.assert_allclose(model.predict(X.iloc[:1]), pred[:1], atol=1e-12)
    again = CausalConvRegressor(epochs=50).fit(X, y)
    np.testing.assert_allclose(again.predict(X), pred, atol=1e-12)
    with pytest.raises(ValidationError, match="contiguous"):
        CausalConvRegressor().fit(X.drop(columns=["f__lag1"]), y)
    with pytest.raises(ValidationError, match="feature order"):
        model.predict(X.iloc[:, ::-1])


def test_temporal_engine_uses_named_entity_lags_for_search_and_refit():
    dataset = _ranking_dataset(n_dates=155, n_entities=8)
    panel = dataset["panel"]
    panel["f1__lag1"] = panel.groupby("entity")["f1"].shift(1)
    dataset["feature_ids"].append("f1__lag1")
    dataset["panel"] = panel.dropna().reset_index(drop=True)
    spec = _regression(
        "causal_conv", search=SearchSpec(param_grid={"epochs": [3, 6]}, inner_splits=2)
    )
    result = run_experiment(dataset, spec, "temporal")
    model = load_model(result["model_id"])
    assert result["validation_report"]["final_search"]["searched"]
    assert list(model.feature_names_in_) == dataset["feature_ids"]
    np.testing.assert_array_equal(model.channels_, [[2, 0]])


def test_temporal_gradient_matches_finite_differences():
    X = np.random.default_rng(43).normal(size=(10, 3))
    y = X[:, 0] - 0.5 * X[:, 1]
    w = np.arange(1, 11) / 5.5
    model = CausalConvRegressor(filters=2, epochs=1, alpha=0.0).fit(
        X, y, feature_names=["a", "a__lag1", "b"]
    )
    gradient = model._gradient(X, y, w)
    params = [model.kernel_, model.bias_, model.readout_, model.skip_, model.offset_]

    def loss(flat):
        offset = 0
        for p in params:
            p[:] = flat[offset : offset + p.size].reshape(p.shape)
            offset += p.size
        return 0.5 * np.mean(w * (model._forward(X)[0] - y) ** 2)

    flat = np.concatenate([p.ravel() for p in params])
    grad = np.concatenate([g.ravel() for g in gradient])
    assert check_grad(loss, lambda _: grad, flat) < 1e-6


def test_workspace_uses_largest_search_value_and_refuses_shapes():
    dataset = _ranking_dataset(n_dates=155, n_entities=8)
    panel = dataset["panel"]
    spline = _regression("spline", search=SearchSpec(param_grid={"n_knots": [4, 12]}))
    plan = plan_experiment(
        spline, pd.Index(panel["date"].unique()), panel=panel, feature_ids=["f1", "f2"]
    )
    widest = max(f.n_train_rows + f.n_test_rows for f in plan.folds)
    assert plan.max_fold_bytes == widest * 2 * (1 + 12 + 3 - 2) * 8
    with pytest.raises(ValidationError, match="expanded cells"):
        extra_fit_bytes(spline, ["f1", "f2"], 2_000_000)
    with pytest.raises(ValidationError, match="contiguous"):
        extra_fit_bytes(_regression("causal_conv"), ["f1", "f1__lag2"], 50)
    stack = ModelSpec(
        task="regression",
        estimator={
            "type": "stacked",
            "params": {"base": [{"type": "spline"}, {"type": "ridge"}]},
        },
        validation=spline.validation,
    )
    assert extra_fit_bytes(stack, ["f1", "f2"], 50) == 50 * 2 * 6 * 8


def test_graph_model_and_skops_replay_the_deployed_pipeline():
    pytest.importorskip("skops")
    dataset = _ranking_dataset(n_dates=155, n_entities=8)
    spec = _regression(
        "spline",
        preprocessing={
            "steps": [
                {
                    "type": "graph_aggregate",
                    "params": {"on": ["f1"], "signals": ["f2"], "neighbors": 3},
                }
            ]
        },
    )
    result = run_experiment(dataset, spec, "graph_spline")
    # One peer feature plus a six-term basis for each of three columns.
    assert extra_fit_bytes(spec, dataset["feature_ids"], 100) == 8 * 100 * 19
    model_id = result["model_id"]
    state = load_preprocessing_state(model_id)
    panel = dataset["panel"]
    transformed = apply_pipeline(
        state, panel[dataset["feature_ids"]], FoldContext.from_frame(panel)
    )
    assert list(transformed) == ["f1", "f2", "f2__peer_mean"]
    restored = load_model(model_id, format="skops")
    expected = SplineRegressor().fit(transformed, panel["target"])
    np.testing.assert_allclose(
        restored.predict(transformed), expected.predict(transformed)
    )
    np.testing.assert_array_equal(
        restored.predict(transformed), load_model(model_id).predict(transformed)
    )
