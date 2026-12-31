"""Linear algebra, graph causality, joint label purging and deployment."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import artifacts, engine
from standard_quant_tools.modeling.advanced_models import (
    ReducedRankRegressor,
    RegimeMixtureRegressor,
)
from standard_quant_tools.modeling.preprocessing import FoldContext
from standard_quant_tools.modeling.preprocessing.graph import GraphAggregate
from standard_quant_tools.modeling.registry.model_registry import load_manifest
from standard_quant_tools.modeling.scoring import score_model
from standard_quant_tools.modeling.specs import ModelSpec, TargetSpec

from .test_auxiliary_targets import _dataset, _run
from .test_scoring import _dataset_spec, _train_a_model_with_spec


def _data():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(120, 6))
    y = x @ rng.normal(size=(6, 3)) + rng.normal(size=(120, 3))
    return x, y, rng.integers(0, 5, size=len(x))


def test_full_rank_is_multivariate_ridge():
    x, y, w = _data()
    model = ReducedRankRegressor(alpha=1.2, rank=3).fit(x, y, sample_weight=w)
    expected = Ridge(alpha=1.2).fit(x, y, sample_weight=w)
    np.testing.assert_allclose(model.predict_all(x), expected.predict(x), atol=1e-12)
    np.testing.assert_allclose(model.predict(x), expected.predict(x)[:, 0], atol=1e-12)
    np.testing.assert_allclose(model.coef_, expected.coef_[0], atol=1e-12)
    one = ReducedRankRegressor(alpha=1.2).fit(x, y[:, 0], sample_weight=w)
    np.testing.assert_allclose(one.predict(x), model.predict(x), atol=1e-12)


def test_truncated_ridge_uses_the_penalized_metric_and_learns_an_intercept():
    x, y, w = _data()
    x[:, 0] *= 12.0
    y[:, 1] += 100.0
    model = ReducedRankRegressor(alpha=0.7, rank=1, balance_targets=False).fit(x, y, w)
    assert np.linalg.matrix_rank(model.components_) == 1
    # Independent construction via the augmented least squares design.
    a = x - np.average(x, axis=0, weights=w)
    b = y - np.average(y, axis=0, weights=w)
    design = np.vstack([a * np.sqrt(w[:, None]), np.sqrt(0.7) * np.eye(a.shape[1])])
    response = np.vstack([b * np.sqrt(w[:, None]), np.zeros((a.shape[1], b.shape[1]))])
    q, r = np.linalg.qr(design)
    u, s, v = np.linalg.svd(q.T @ response, full_matrices=False)
    expected = np.linalg.solve(r, (u[:, :1] * s[:1]) @ v[:1])
    np.testing.assert_allclose(model.components_, expected, atol=1e-12)
    copied = ReducedRankRegressor(alpha=0.7, rank=1, balance_targets=False).fit(
        np.repeat(x, w, axis=0), np.repeat(y, w, axis=0)
    )
    np.testing.assert_allclose(model.predict_all(x), copied.predict_all(x), atol=1e-11)


def test_target_scaling_keeps_shared_subspace_when_units_change():
    x, y, w = _data()
    units = np.array([1.0, 1000.0, 0.001])
    a = ReducedRankRegressor().fit(x, y, w)
    b = ReducedRankRegressor().fit(x, y * units, w)
    np.testing.assert_allclose(a.predict_all(x) * units, b.predict_all(x), atol=1e-10)


@pytest.mark.parametrize("model", [ReducedRankRegressor(), RegimeMixtureRegressor()])
def test_invalid_inputs_fail_at_the_boundary(model):
    x, y, w = _data()
    with pytest.raises(ValidationError, match="sample_weight"):
        model.fit(x, y[:, 0], sample_weight=np.zeros_like(w))
    with pytest.raises(ValidationError, match="finite"):
        model.fit(x * np.nan, y[:, 0])
    model.fit(x, y[:, 0])
    with pytest.raises(ValidationError):
        model.predict(x[:, :3])


def test_mixture_learns_opposite_slopes_and_never_updates_the_gate_during_inference():
    rng = np.random.default_rng(908)
    x = pd.DataFrame(rng.normal(size=(1200, 2)), columns=["exposure", "regime"])
    y = (np.sign(x.regime) * x.exposure).to_numpy()
    train = x.iloc[:900]
    test = x.iloc[900:]
    model = RegimeMixtureRegressor(
        gate_feature="regime", temperature=0.05, shared_mass=0.001
    ).fit(train, y[:900])
    result = model.predict(test)
    base = Ridge().fit(train, y[:900]).predict(test)
    assert np.mean((result - y[900:]) ** 2) < 0.1 * np.mean((base - y[900:]) ** 2)
    np.testing.assert_allclose(model.predict(test.iloc[:10]), result[:10])
    assert model.center_ == pytest.approx(train.regime.mean())
    with pytest.raises(ValidationError, match="gate_feature"):
        RegimeMixtureRegressor(gate_feature="absent").fit(train, y[:900])


def test_constant_gate_collapses_to_one_ridge():
    x, y, w = _data()
    x[:, 0] = 3.0
    model = RegimeMixtureRegressor().fit(x, y[:, 0], w)
    np.testing.assert_allclose(model.regime_probability(x), 0.5)
    np.testing.assert_allclose(
        model.predict(x), Ridge().fit(x, y[:, 0], sample_weight=w).predict(x)
    )


def test_joint_label_ends_are_required_and_purged():
    data = _dataset()
    spec = {"type": "reduced_rank"}
    shared = _run(data, estimator=spec, auxiliary_targets=["clean"])
    assert shared["oos_metrics"]["mae__clean"] > 0
    data["panel"].loc[0, "label_end_date__clean"] = pd.NaT
    with pytest.raises(ValidationError, match="label end"):
        _run(data, estimator=spec, auxiliary_targets=["clean"])
    del data["panel"]["label_end_date__clean"]
    with pytest.raises(ValidationError, match="label end"):
        _run(data, estimator=spec, auxiliary_targets=["clean"])


def test_horizon_includes_delayed_entry():
    assert engine._target_horizon("next_open_return:5") == 5
    assert engine._label_span("next_open_return:5") == 6
    assert engine._target_horizon("next_open_to_close_return:5") == 5
    assert engine._target_horizon("forward_return:5") == 5
    data = _dataset()
    data["target_id"] = "next_open_return:5"
    del data["panel"]["label_end_date"]
    rebuilt, _, _ = engine.panel_with_label_end(
        data["panel"], data["target_id"], "test"
    )
    assert rebuilt.label_end_date.iloc[0] == data["panel"].date.unique()[6]
    report = _run(data, estimator={"type": "ridge"})["validation_report"]
    assert report["target_horizon"] == 5
    assert report["label_span"] == 6


def test_intraday_cutoff_preserves_instant_even_at_midnight():
    from standard_quant_tools.modeling.scoring import _utc_clock

    stamp = pd.Timestamp("2026-01-01 00:00:00+00:00")
    for bar in ("100ms", "1s", "1h", "5m"):
        assert (
            engine._manifest_time(stamp, {"dataset_spec": {"interval": bar}})
            == stamp.isoformat()
        )
    assert (
        engine._manifest_time(stamp, {"dataset_spec": {"interval": "1d"}})
        == "2026-01-01"
    )
    assert _utc_clock(stamp) == _utc_clock(stamp.tz_convert("America/New_York"))
    assert _utc_clock(stamp) == pd.Timestamp("2026-01-01")


def test_scoring_comparison_uses_instants_and_refuses_future_trained_bars(
    patched_multi_factory,
):
    model_id = _train_a_model_with_spec(_dataset_spec(), "clock_scoring")
    cutoff = pd.Timestamp(load_manifest(model_id).training_information_cutoff, tz="UTC")
    with pytest.raises(ValidationError, match="training information cutoff"):
        score_model(
            model_id,
            cutoff.tz_convert("America/New_York").isoformat(),
            ["AAA", "BBB", "CCC"],
        )
    result = score_model(
        model_id, (cutoff + pd.Timedelta(days=1)).isoformat(), ["AAA", "BBB", "CCC"]
    )
    assert result["staleness_days"] == 1
    assert result["effective_score_date"] == cutoff.date().isoformat()


def test_variance_model_requires_defined_units():
    with pytest.raises(ValidationError, match="future_realized_variance"):
        _run(_dataset(), estimator={"type": "variance_log_link"})


def _peers(frame, **kw):
    step = GraphAggregate(on=["coordinate"], signals=["value"], neighbors=1, **kw)
    return step.transform(
        frame[["coordinate", "value"]], {}, FoldContext.from_frame(frame)
    )


def test_date_local_graph_is_deterministic_excludes_self_and_has_no_future_edges():
    frame = pd.DataFrame(
        {
            "entity": ["C", "A", "B", "A", "B", "C"],
            "date": pd.to_datetime(["2022-01-01"] * 3 + ["2022-01-02"] * 3),
            "coordinate": [2.0, 0.0, 1.0, 50.0, 95.0, 22.0],
            "value": [7.0, 1.0, 4.0, 5.0, 10.0, 12.0],
        }
    )
    expected = _peers(frame)
    assert expected["value__peer_mean"].tolist() == [4.0, 4.0, 1.0, 12.0, 5.0, 5.0]
    pd.testing.assert_frame_equal(
        _peers(frame.sample(frac=1.0, random_state=9)).sort_index(), expected
    )
    pd.testing.assert_frame_equal(_peers(frame.iloc[:3]), expected.iloc[:3])
    diff = _peers(frame, output="difference")
    np.testing.assert_allclose(
        diff["value__peer_difference"], frame.value - expected["value__peer_mean"]
    )
    assert _peers(frame.iloc[:1])["value__peer_mean"].iloc[0] == 0.0
    with pytest.raises(ValidationError, match="duplicate"):
        _peers(pd.concat([frame, frame]))
    frame.loc[0, "coordinate"] = np.nan
    with pytest.raises(ValidationError, match="finite"):
        _peers(frame)


@pytest.mark.parametrize("estimator", ["reduced_rank", "regime_mixture"])
def test_graph_pipeline_scored_from_registered_model(estimator, patched_multi_factory):
    joint = estimator == "reduced_rank"
    data = _dataset_spec(target=TargetSpec(horizons=[2, 5]))
    spec = ModelSpec(
        task="regression",
        estimator={
            "type": estimator,
            "params": {} if joint else {"gate_feature": "technical.rsi"},
        },
        auxiliary_targets=["h5"] if joint else [],
        validation={
            "train_window": 250,
            "test_window": 100,
            "embargo": 5,
            "min_folds": 1,
        },
        preprocessing={
            "steps": [
                {
                    "type": "graph_aggregate",
                    "params": {"on": ["technical.rsi"], "signals": ["market.momentum"]},
                },
                {"type": "zscore"},
            ]
        },
    )
    model_id = _train_a_model_with_spec(data, "graph_" + estimator, spec)
    manifest = load_manifest(model_id)
    assert "market.momentum__peer_mean" in manifest.model_input_columns
    assert manifest.prediction_contract["horizon"] == 2
    assert manifest.prediction_contract["validation_method"] == spec.validation.method
    result = score_model(model_id, "2023-12-29", data.universe)
    frame = artifacts.load_artifact(result["predictions_uri"])
    assert frame.attrs["prediction_contract"] == manifest.prediction_contract
    assert np.isfinite(frame.prediction).all()
    if joint:
        assert manifest.auxiliary_targets == ["h5"]
        assert np.isfinite(frame.prediction__h5).all()
        assert "mae__h5" in manifest.oos_metrics
    with pytest.raises(ValidationError, match="cross-section"):
        score_model(model_id, "2023-12-29", data.universe[:2])
