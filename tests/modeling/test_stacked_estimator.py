"""
A stacked estimator, fitted by nested temporal cross-fitting inside every
outer fold.

Planted answers: a target that is a nonlinear function of one feature, a
linear base that can see part of it and a boosted base that can see all of
it -- the stack must weight the booster, and score with it out of sample;
the inner folds must purge a label that reaches into their block, which a
stack fitted with the purge removed fails; the plan must count every base
fit; and every refusal says what to change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import engine
from standard_quant_tools.modeling.engine import run_experiment
from standard_quant_tools.modeling.estimators.registry import (
    ESTIMATOR_REGISTRY,
    validate_params,
)
from standard_quant_tools.modeling.plan import fits_inside_one
from standard_quant_tools.modeling.samples import SampleIndex
from standard_quant_tools.modeling.specs import (
    EstimatorSpec,
    ModelSpec,
    ValidationSpec,
)

DATES = pd.bdate_range("2020-01-01", periods=360)
ENTITIES = [f"E{i:02d}" for i in range(12)]
HORIZON = 5
#: Always installed, unlike lightgbm, so the stack is tested everywhere.
BOOST = {
    "type": "hist_gradient_boosting",
    "params": {"max_iter": 60, "max_depth": 3},
}
STACK = {"base": [{"type": "ridge"}, BOOST], "inner_folds": 3}
VALIDATION = ValidationSpec(
    scheme="expanding", train_window=150, test_window=50, embargo=HORIZON
)


def _dataset(seed=0):
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([DATES, ENTITIES], names=["date", "entity"])
    n = len(index)
    f0, f1 = rng.normal(size=n), rng.normal(size=n)
    target = 0.5 * np.sin(2 * f0) + 0.5 * rng.normal(size=n)
    panel = pd.DataFrame({"f0": f0, "f1": f1, "target": target}, index=index)
    panel = panel.reset_index()
    position = {d: i for i, d in enumerate(DATES)}
    panel["label_end_date"] = [
        DATES[min(position[d] + HORIZON, len(DATES) - 1)] for d in panel["date"]
    ]
    return {
        "panel": panel,
        "feature_ids": ["f0", "f1"],
        "target_id": f"forward_return:{HORIZON}",
        "data_hash": f"planted{seed}",
    }


def _run(estimator: EstimatorSpec, **spec):
    return run_experiment(
        _dataset(),
        ModelSpec(
            task="regression", estimator=estimator, validation=VALIDATION, **spec
        ),
        dataset_id="planted",
    )


class TestWhatItLearns:
    @pytest.fixture(scope="class")
    def stacked(self):
        return _run(EstimatorSpec(type="stacked", params=STACK))

    def test_the_base_that_sees_the_signal_gets_the_weight(self, stacked):
        for fold in stacked["validation_report"]["folds"]:
            weights = fold["stacking"]["weights"]
            assert weights["hist_gradient_boosting"] > weights["ridge"]
        refit = stacked["validation_report"]["refit_stacking"]["weights"]
        assert refit["hist_gradient_boosting"] > 0.8

    def test_it_scores_like_its_best_base_out_of_sample(self, stacked):
        ridge = _run(EstimatorSpec(type="ridge"))
        assert stacked["oos_metrics"]["r2"] > ridge["oos_metrics"]["r2"] + 0.1

    def test_each_fold_says_what_its_weights_were_fitted_on(self, stacked):
        record = stacked["validation_report"]["folds"][0]["stacking"]
        assert set(record) == {
            "weights",
            "intercept",
            "inner_rows",
            "inner_correlation",
        }
        assert record["inner_rows"] > 0
        assert all(w >= 0 for w in record["weights"].values())


def _regimes(seed=0):
    """A target that is f0 where the gate g is low and sin(3 f1) where it is
    high: no single weighting of two bases fits both halves."""
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([DATES, ENTITIES], names=["date", "entity"])
    n = len(index)
    f0, f1, g = rng.normal(size=n), rng.normal(size=n), rng.uniform(size=n)
    target = np.where(g < 0.5, f0, np.sin(3 * f1)) + 0.5 * rng.normal(size=n)
    panel = pd.DataFrame({"f0": f0, "f1": f1, "g": g, "target": target}, index=index)
    data = _dataset(seed)
    data.update(
        panel=panel.reset_index().assign(
            label_end_date=data["panel"]["label_end_date"].to_numpy()
        ),
        feature_ids=["f0", "f1", "g"],
        data_hash=f"regimes{seed}",
    )
    return data


class TestAGateLearnsARegime:
    @pytest.fixture(scope="class")
    def runs(self):
        weak = {
            "type": "hist_gradient_boosting",
            "params": {"max_iter": 60, "max_depth": 1},
        }
        base = {"base": [{"type": "ridge"}, weak], "inner_folds": 3}

        def run(params):
            return run_experiment(
                _regimes(),
                ModelSpec(
                    task="regression",
                    estimator=EstimatorSpec(type="stacked", params=params),
                    validation=VALIDATION,
                ),
                dataset_id="regimes",
                register=False,
            )

        return run(base), run({**base, "gate": "g"})

    def test_the_gated_stack_scores_better_out_of_sample(self, runs):
        plain, gated = runs
        assert gated["oos_metrics"]["r2"] > plain["oos_metrics"]["r2"] + 0.05

    def test_the_weights_differ_by_regime(self, runs):
        _, gated = runs
        refit = gated["validation_report"]["refit_stacking"]
        assert refit["gate"] == "g"
        # The linear part lives where g is low.
        assert refit["weights_low_gate"]["ridge"] > refit["weights_high_gate"]["ridge"]
        for fold in gated["validation_report"]["folds"]:
            assert set(fold["stacking"]) >= {"weights_low_gate", "weights_high_gate"}

    def test_the_gate_reads_a_rank_so_scaling_it_changes_nothing(self):
        model = engine._instantiate(
            ESTIMATOR_REGISTRY[("regression", "stacked")],
            {"base": STACK["base"], "gate": "g"},
            7,
        )
        model.gate_column_ = 0
        model.gate_values_ = np.sort(np.random.default_rng(3).normal(size=200))
        X = np.random.default_rng(4).normal(size=(50, 1))
        predictions = np.ones((50, 2))
        before = model._meta_inputs(X, predictions)
        model.gate_values_ = 3.0 * model.gate_values_ + 1.0
        after = model._meta_inputs(3.0 * X + 1.0, predictions)
        np.testing.assert_array_equal(before, after)

    def test_a_gate_the_model_does_not_see_is_refused(self):
        with pytest.raises(ValidationError, match="among the model's input columns"):
            run_experiment(
                _dataset(),
                ModelSpec(
                    task="regression",
                    estimator=EstimatorSpec(
                        type="stacked", params={**STACK, "gate": "absent"}
                    ),
                    validation=VALIDATION,
                ),
                dataset_id="planted",
                register=False,
            )


def _fit_directly(y, label_end, inner_folds=3):
    """One stack fit, on one window, as the engine makes it."""
    rng = np.random.default_rng(1)
    n = len(y)
    X = rng.normal(size=(n, 2))
    dates = np.repeat(
        np.asarray(DATES[: n // len(ENTITIES)], dtype="datetime64[ns]"), len(ENTITIES)
    )
    index = SampleIndex(
        dates=dates, entities=np.tile(ENTITIES, n // len(ENTITIES)), label_end=label_end
    )
    model = engine._instantiate(
        ESTIMATOR_REGISTRY[("regression", "stacked")],
        {"base": [{"type": "ridge"}, {"type": "lasso"}], "inner_folds": inner_folds},
        7,
    )
    engine._fit(model, X, y, None, index=index, horizon=0)
    return model, X, dates


class TestTheInnerFoldsArePurged:
    def test_a_label_reaching_into_an_inner_block_does_not_train_it(self):
        """Labels that run to the window's end reach into every inner test
        block, so every inner training row is purged and the stack has no
        out-of-sample prediction to fit its weights on. A stack without the
        purge fits weights here, on rows whose outcomes it then scores."""
        n = 120 * len(ENTITIES)
        y = np.random.default_rng(2).normal(size=n)
        far = np.full(n, np.datetime64(DATES[200], "ns"))
        with pytest.raises(ValidationError, match="no out-of-sample base"):
            _fit_directly(y, far)

    def test_labels_that_end_in_time_fit(self):
        n = 120 * len(ENTITIES)
        y = np.random.default_rng(2).normal(size=n)
        model, _, dates = _fit_directly(y, None)
        assert model.inner_rows_ > 0

    def test_it_needs_the_dates_the_engine_supplies(self):
        model = engine._instantiate(
            ESTIMATOR_REGISTRY[("regression", "stacked")], {"base": STACK["base"]}, 7
        )
        with pytest.raises(ValidationError, match="given none"):
            model.fit(np.zeros((10, 2)), np.zeros(10))


class TestTheSpecIsChecked:
    def test_base_is_required(self):
        with pytest.raises(ValidationError, match="needs params.base"):
            validate_params("regression", "stacked", {"inner_folds": 3})

    def test_a_stack_cannot_hold_a_stack(self):
        with pytest.raises(ValidationError, match="cannot contain a stack"):
            validate_params(
                "regression",
                "stacked",
                {"base": [{"type": "ridge"}, {"type": "stacked"}]},
            )

    def test_a_base_param_is_checked_by_its_own_schema(self):
        with pytest.raises(ValidationError, match="does not accept"):
            validate_params(
                "regression",
                "stacked",
                {"base": [{"type": "ridge", "params": {"bogus": 1}}, BOOST]},
            )

    def test_one_base_is_not_a_stack(self):
        with pytest.raises(ValidationError, match="2 to 5"):
            validate_params("regression", "stacked", {"base": [{"type": "ridge"}]})

    def test_it_is_a_regression_estimator(self):
        assert ("classification", "stacked") not in ESTIMATOR_REGISTRY

    def test_too_short_a_window_says_so(self):
        n = 3 * len(ENTITIES)
        with pytest.raises(ValidationError, match="inner"):
            _fit_directly(np.zeros(n), None, inner_folds=4)


def test_the_plan_counts_every_base_fit():
    spec = ModelSpec(
        task="regression",
        estimator=EstimatorSpec(type="stacked", params=STACK),
        validation=VALIDATION,
    )
    assert fits_inside_one(spec) == 2 * (3 + 1)
    plain = ModelSpec(
        task="regression", estimator=EstimatorSpec(type="ridge"), validation=VALIDATION
    )
    assert fits_inside_one(plain) == 1


def test_a_stack_with_nothing_to_weight_says_it_predicts_a_constant():
    """Pure noise: no base's inner predictions correlate positively with
    the target in every fold, so some weights are all zero, and the run
    says which folds -- and whether the deployed refit is one -- predict a
    constant."""
    data = _dataset()
    data["panel"]["target"] = np.random.default_rng(5).normal(size=len(data["panel"]))
    result = run_experiment(
        data,
        ModelSpec(
            task="regression",
            estimator=EstimatorSpec(
                type="stacked", params={"base": [{"type": "ridge"}, {"type": "lasso"}]}
            ),
            validation=VALIDATION,
        ),
        dataset_id="noise",
    )
    empty = [
        f
        for f in result["validation_report"]["folds"]
        if not any(w > 0 for w in f["stacking"]["weights"].values())
    ]
    warned = [w for w in result["warnings"] if "weights are all zero" in w]
    assert bool(empty) == bool(warned)
    assert empty, "the planted noise should leave at least one fold unweighted"
