"""
`budget.max_parallelism`: a knob that controls something.

It was not built in phase 4 because nothing ran in parallel and no
estimator read `n_jobs`, so it would have controlled nothing. It now
fans the grid search's candidates out over threads and hands `n_jobs` to
any estimator whose constructor accepts it. The property that matters is
that the RESULT does not depend on it: the same spec at 1 and at 4
threads selects the same parameters with the same candidate scores.
"""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as PydanticValidationError
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from standard_quant_tools.modeling.engine import _instantiate, run_experiment
from standard_quant_tools.modeling.specs import (
    ComputeBudgetSpec,
    EstimatorSpec,
    ModelSpec,
    SearchSpec,
    ValidationSpec,
)


def _dataset(n_entities=12, n_dates=240, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.bdate_range("2021-01-01", periods=n_dates), n_entities)
    entities = np.tile([f"E{i:02d}" for i in range(n_entities)], n_dates)
    X = rng.normal(size=(n_entities * n_dates, 3))
    target = X @ np.array([0.5, -0.3, 0.1]) + rng.normal(scale=0.8, size=len(X))
    panel = pd.DataFrame(
        {
            "date": dates,
            "entity": entities,
            "f1": X[:, 0],
            "f2": X[:, 1],
            "f3": X[:, 2],
            "target": target,
        }
    )
    return {
        "panel": panel,
        "feature_ids": ["f1", "f2", "f3"],
        "target_id": "forward_return:5",
        "data_hash": f"parallel-{seed}",
    }


def _spec(max_parallelism: int) -> ModelSpec:
    return ModelSpec(
        task="regression",
        estimator=EstimatorSpec(type="ridge", params={}),
        validation=ValidationSpec(
            train_window=120, test_window=40, embargo=0, min_folds=1
        ),
        search=SearchSpec(
            param_grid={"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}, inner_splits=2
        ),
        budget=ComputeBudgetSpec(max_parallelism=max_parallelism),
        random_seed=3,
    )


@pytest.mark.parametrize(
    "solver, penalty, ratio",
    [
        ("liblinear", "l1", 1.0),
        ("lbfgs", "l2", 0.0),
        ("saga", "elasticnet", 0.35),
        ("saga", "l1", 1.0),
        ("lbfgs", None, 0.0),
    ],
)
def test_logistic_budget_and_saved_penalties_fit(solver, penalty, ratio):
    import warnings
    from inspect import signature

    from sklearn.linear_model import LogisticRegression

    from standard_quant_tools.modeling.estimators.registry import validate_params

    params = dict(solver=solver, penalty=penalty, C=2.5, max_iter=500)
    if penalty == "elasticnet":
        params["l1_ratio"] = ratio
    validate_params("classification", "logistic", params)
    original = dict(params)
    rng = np.random.default_rng(19)
    x = rng.normal(size=(200, 5))
    y = (x[:, 0] - x[:, 3] + rng.normal(size=200) > 0).astype(int)
    arguments = signature(LogisticRegression).parameters
    modern = "penalty" not in arguments or arguments["penalty"].default == "deprecated"
    reference = dict(solver=solver, max_iter=500, random_state=71)
    if modern:
        reference["l1_ratio"] = ratio
        if "alpha" in arguments:
            reference["alpha"] = 0.0 if penalty is None else 0.4
        else:
            reference["C"] = np.inf if penalty is None else 2.5
    else:
        reference.update(params)
        if penalty is None:
            reference.pop("C")
    # The SDK may warn about an explicitly requested solver. Preserve
    # that choice and require exactly the warnings of the direct fit.
    with warnings.catch_warnings(record=True) as baseline:
        warnings.simplefilter("always")
        expected = LogisticRegression(**reference).fit(x, y)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        actual = _instantiate(LogisticRegression, params, 71, n_jobs=3)
        actual.fit(x, y)
    assert [str(w.message) for w in recorded] == [str(w.message) for w in baseline]
    assert params == original
    jobs = None if modern or solver == "liblinear" else 3
    assert getattr(actual, "n_jobs", None) == jobs
    np.testing.assert_array_equal(actual.predict_proba(x), expected.predict_proba(x))


class TestTheKnob:
    def test_it_reaches_an_estimator_that_accepts_it_and_never_overrides_params(self):
        assert _instantiate(RandomForestRegressor, {}, 0, n_jobs=3).n_jobs == 3
        assert (
            _instantiate(RandomForestRegressor, {"n_jobs": 1}, 0, n_jobs=3).n_jobs == 1
        )
        assert _instantiate(RandomForestRegressor, {}, 0, n_jobs=1).n_jobs is None
        assert not hasattr(_instantiate(Ridge, {"alpha": 1.0}, 0, n_jobs=3), "n_jobs")

    def test_the_bounds_are_a_budget(self):
        # 'auto' by default since the CHANGELOG entry of 2026-10-04.
        assert ComputeBudgetSpec().max_parallelism == "auto"
        assert ComputeBudgetSpec(max_parallelism=1).max_parallelism == 1
        with pytest.raises(PydanticValidationError):
            ComputeBudgetSpec(max_parallelism=0)
        with pytest.raises(PydanticValidationError):
            ComputeBudgetSpec(max_parallelism=65)

    def test_the_result_does_not_depend_on_it(self):
        dataset = _dataset()
        sequential = run_experiment(dataset, _spec(1), "ds", register=False)
        threaded = run_experiment(dataset, _spec(4), "ds", register=False)
        for key, value in sequential["oos_metrics"].items():
            other = threaded["oos_metrics"][key]
            assert (np.isnan(value) and np.isnan(other)) or value == pytest.approx(
                other, rel=1e-9
            )
        for one, four in zip(
            sequential["validation_report"]["hyperparameter_search"],
            threaded["validation_report"]["hyperparameter_search"],
        ):
            assert one["best_params"] == four["best_params"]
            assert [c["params"] for c in one["candidates"]] == [
                c["params"] for c in four["candidates"]
            ]
            assert np.allclose(
                [c["score"] for c in one["candidates"]],
                [c["score"] for c in four["candidates"]],
            )
            assert one["max_parallelism"] == 1 and four["max_parallelism"] == 4
        assert sequential["validation_report"]["fits"]["max_parallelism"] == 1
        assert threaded["validation_report"]["fits"]["max_parallelism"] == 4
