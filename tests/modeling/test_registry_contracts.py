"""Estimator parameter round trips, catalog views and ensemble alignment."""

from types import SimpleNamespace

import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.agent import tools
from standard_quant_tools.modeling.estimators.survival import (
    CoxPHRegressor,
    XGBAFTSurvival,
)
from standard_quant_tools.modeling.targets.registry import (
    CROSS_SECTIONAL_TARGETS,
    EXTERNAL_TARGETS,
    TARGET_KINDS,
    TARGET_REGISTRY,
)


def test_survival_hyperparameters_round_trip_without_fitting():
    cox = CoxPHRegressor()
    assert cox.set_params(max_iter=25) is cox
    assert cox.get_params()["max_iter"] == 25
    aft = XGBAFTSurvival(max_depth=4, aft_loss_distribution_scale=1.25)
    params = aft.get_params()
    assert params["aft_loss_distribution_scale"] == 1.25
    assert params["max_depth"] == 4
    assert XGBAFTSurvival(**params).get_params() == params


def test_target_views_describe_the_same_live_registry():
    names = [k for k, v in TARGET_REGISTRY.items() if not v.buildable]
    assert list(EXTERNAL_TARGETS) == names
    assert len(EXTERNAL_TARGETS) == len(names)
    assert repr(EXTERNAL_TARGETS) == f"EXTERNAL_TARGETS({names})"
    assert repr(TARGET_KINDS) == f"TARGET_KINDS({sorted(TARGET_REGISTRY)})"
    ranked = sorted(k for k, v in TARGET_REGISTRY.items() if v.cross_sectional)
    assert list(CROSS_SECTIONAL_TARGETS) == ranked
    assert len(CROSS_SECTIONAL_TARGETS) == len(ranked)


@pytest.mark.parametrize("field", ["target_id", "dataset_id"])
def test_stacking_rejects_different_outcome_sources_before_reading_data(
    monkeypatch, field
):
    def manifest(name):
        meta = {"target_id": "return", "dataset_id": "first"}
        if name == "second":
            meta[field] = "other"
        return SimpleNamespace(**meta)

    monkeypatch.setattr(tools, "load_manifest", manifest)
    args = tools.BuildEnsembleInput(
        run_id="validation",
        name="combined",
        method="stacked",
        model_ids=["first", "second"],
    )
    with pytest.raises(ValidationError, match="same dataset and target"):
        tools.build_model_ensemble(args)
