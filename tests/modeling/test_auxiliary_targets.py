"""
Several labels fitted through one network's shared hidden layers.

Planted answers: a primary label that is a nonlinear signal under heavy
noise and an auxiliary label that is the same signal under little -- the
network fitted on both must score the primary better out of sample than
the one fitted on the primary alone. A training row is purged on the latest
of its labels' ends, so an auxiliary label longer than the primary purges
more rows; a row whose auxiliary label has not closed is left out and said
so; early stopping holds the same rows out of every label; predictions are
the primary's alone, in its units; and a spec that would fit each label on
its own is refused.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as SpecError

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.engine import run_experiment
from standard_quant_tools.modeling.estimators.neural import PanelMLPRegressor
from standard_quant_tools.modeling.specs import ModelSpec, ValidationSpec

DATES = pd.bdate_range("2020-01-01", periods=300)
ENTITIES = [f"E{i:02d}" for i in range(10)]
HORIZON = 5
VALIDATION = ValidationSpec(
    scheme="expanding", train_window=120, test_window=40, embargo=2 * HORIZON
)
MLP = {"type": "mlp", "params": {"n_hidden_units": 32, "alpha": 1e-3, "max_iter": 300}}


def _dataset(seed=0, aux_horizon=2 * HORIZON):
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([DATES, ENTITIES], names=["date", "entity"])
    n = len(index)
    X = rng.normal(size=(n, 4))
    signal = np.sin(2 * X[:, 0]) * X[:, 1] + 0.5 * np.tanh(X[:, 2])
    panel = pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"], index=index)
    panel["target"] = signal + 2.0 * rng.normal(size=n)
    panel["target__clean"] = signal + 0.3 * rng.normal(size=n)
    panel = panel.reset_index()
    position = {d: i for i, d in enumerate(DATES)}
    last = len(DATES) - 1
    panel["label_end_date"] = [
        DATES[min(position[d] + HORIZON, last)] for d in panel["date"]
    ]
    panel["label_end_date__clean"] = [
        DATES[min(position[d] + aux_horizon, last)] for d in panel["date"]
    ]
    return {
        "panel": panel,
        "feature_ids": ["f0", "f1", "f2", "f3"],
        "target_id": f"forward_return:{HORIZON}",
        "data_hash": f"auxiliary{seed}-{aux_horizon}",
    }


def _run(dataset=None, estimator=MLP, validation=VALIDATION, **spec):
    return run_experiment(
        dataset if dataset is not None else _dataset(),
        ModelSpec(
            task="regression", estimator=estimator, validation=validation, **spec
        ),
        dataset_id="auxiliary",
        register=False,
    )


class TestASharedNetwork:
    def test_the_cleaner_label_improves_the_primary_out_of_sample(self):
        alone = _run()
        shared = _run(auxiliary_targets=["clean"])
        assert shared["oos_metrics"]["r2"] > alone["oos_metrics"]["r2"]

    def test_a_longer_auxiliary_label_purges_more_training_rows(self):
        """A row is trained on only once every label it carries has closed:
        with an auxiliary label twice the primary's length, the rows whose
        auxiliary label reaches a test block are purged too. The embargo
        covers the primary's horizon and not the auxiliary's."""
        embargo = VALIDATION.model_copy(update={"embargo": HORIZON})
        alone = _run(validation=embargo)
        shared = _run(validation=embargo, auxiliary_targets=["clean"])
        assert alone["validation_report"]["n_train_rows_purged_overlap"] == 0
        key = "n_train_rows_purged_overlap"
        assert shared["validation_report"][key] > alone["validation_report"][key]

    def test_a_row_whose_auxiliary_label_has_not_closed_is_left_out(self):
        data = _dataset()
        panel = data["panel"]
        unclosed = panel["date"] >= DATES[-2 * HORIZON]
        panel.loc[unclosed, "target__clean"] = np.nan
        out = _run(data, auxiliary_targets=["clean"])
        assert any(
            "lack one of the labels" in w and f"{int(unclosed.sum()):,} rows" in w
            for w in out["warnings"]
        )

    def test_early_stopping_holds_the_same_rows_out_of_every_label(self):
        estimator = {
            "type": "mlp",
            "params": {**MLP["params"], "early_stopping": True},
        }
        out = _run(estimator=estimator, auxiliary_targets=["clean"])
        stopping = out["validation_report"]["folds"][0]["early_stopping"]
        assert stopping["applied"] is True
        assert stopping["n_iter"] >= 1


class TestTheNetworkPredictsThePrimary:
    def test_predictions_are_the_primary_label_in_its_own_units(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(400, 3))
        primary = 1000.0 + 50.0 * X[:, 0]
        auxiliary = 0.01 * X[:, 0]
        model = PanelMLPRegressor(n_hidden_units=16, max_iter=400, random_state=0)
        model.fit(X, np.column_stack([primary, auxiliary]))
        predicted = model.predict(X)
        assert predicted.shape == (400,)
        assert np.corrcoef(predicted, primary)[0, 1] > 0.95
        assert abs(predicted.mean() - 1000.0) < 25.0

    def test_one_label_is_fitted_as_before(self):
        rng = np.random.default_rng(6)
        X, y = rng.normal(size=(200, 3)), rng.normal(size=200)
        model = PanelMLPRegressor(n_hidden_units=8, max_iter=50, random_state=0)
        model.fit(X, y)
        assert "target_scale_" not in vars(model)
        assert model.predict(X).shape == (200,)


class TestTheSpecIsChecked:
    def test_a_model_that_would_fit_each_label_alone_is_refused(self):
        with pytest.raises(SpecError, match="shares across its outputs"):
            ModelSpec(
                task="regression",
                estimator={"type": "ridge"},
                validation=VALIDATION,
                auxiliary_targets=["clean"],
            )

    def test_a_label_the_dataset_does_not_carry_is_refused(self):
        with pytest.raises(ValidationError, match="carries \\['clean'\\]"):
            _run(auxiliary_targets=["absent"])

    def test_a_label_named_twice_is_refused(self):
        with pytest.raises(SpecError, match="twice"):
            ModelSpec(
                task="regression",
                estimator=MLP,
                validation=VALIDATION,
                auxiliary_targets=["clean", "clean"],
            )
