"""Rehearse the same interval on held-out blocks, OOS and live snapshots."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import artifacts, engine
from standard_quant_tools.modeling.intervals import (
    calibration_splits,
    conditional_diagnostics,
    interval_bounds,
)
from standard_quant_tools.modeling.plan import fits_per_estimator
from standard_quant_tools.modeling.registry.model_registry import load_manifest
from standard_quant_tools.modeling.samples import SampleIndex
from standard_quant_tools.modeling.scoring import score_model
from standard_quant_tools.modeling.specs import ConformalSpec, ModelSpec, ValidationSpec
from standard_quant_tools.modeling.validation.distributional import (
    distributional_metrics,
    quantile_column,
    quantile_columns,
)

from .test_distributional import _gaussian_dataset, _spec
from .test_scoring import _dataset_spec, _train_a_model_with_spec

VALIDATION = ValidationSpec(train_window=45, test_window=25, embargo=1, min_folds=1)


def test_grouped_intervals_handle_ties_singletons_and_small_groups():
    with pytest.raises(ValueError, match="diagnostic_feature"):
        ConformalSpec(calibration_bins=2)
    frame = pd.DataFrame(
        {"date": [1, 1, 1, 1, 2, 2, 3], "risk": [0.0, 0.0, 1.0, 2.0, 4.0, 4.0, 5.0]}
    )
    state = {
        "radius": 2.0,
        "diagnostic_feature": "risk",
        "calibration_bins": 2,
        "bin_radii": [1.0, 3.0],
    }
    lo, hi = interval_bounds(np.zeros(len(frame)), {}, state, frame)
    np.testing.assert_allclose(hi, [1.0, 1.0, 3.0, 3.0, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(lo, -hi)
    spec = _spec(
        "ridge",
        intervals=ConformalSpec(
            diagnostic_feature="f1", calibration_bins=4, min_bin_rows=9999
        ),
        validation=VALIDATION,
    )
    result = engine.run_experiment(
        _gaussian_dataset(n_dates=100, n_entities=8), spec, "grouped"
    )
    stored = load_manifest(result["model_id"]).distribution["conformal"]
    assert stored["bin_radii"] == [stored["radius"]] * 4
    assert sum(stored["bin_counts"]) == stored["n_calibration"]


def test_empirical_group_radii_and_one_day_scoring(patched_multi_factory):
    data = _dataset_spec()
    spec = _spec(
        "ridge",
        intervals=ConformalSpec(
            diagnostic_feature="technical.rsi",
            calibration_bins=3,
            calibration_scheme="forward",
        ),
        validation=ValidationSpec(
            train_window=250, test_window=120, embargo=5, min_folds=1
        ),
    )
    model_id = _train_a_model_with_spec(data, "ds_grouped", spec)
    state = load_manifest(model_id).distribution["conformal"]
    assert len(set(state["bin_radii"])) == 3
    scored = score_model(model_id, "2023-12-29", data.universe)
    frame = artifacts.load_artifact(scored["predictions_uri"])
    raw = artifacts.load_artifact(scored["features_uri"])
    bins = raw["technical.rsi"].rank().to_numpy(dtype=int) - 1
    np.testing.assert_allclose(
        frame.upper - frame.lower, 2 * np.asarray(state["bin_radii"])[bins]
    )
    with pytest.raises(ValidationError, match="cross-section"):
        score_model(model_id, "2023-12-29", data.universe[:2])


def test_pooled_diagnostics_follow_rows_and_conditional_counts():
    from standard_quant_tools.modeling.validation.metrics import average_fold_metrics

    folds = [
        dict(
            interval_width=1.0,
            interval_width_std=0.0,
            interval_n_high=0.0,
            mean_realized_variance=1.0,
            mean_predicted_variance=2.0,
            variance_calibration_ratio=0.5,
        ),
        dict(
            interval_width=3.0,
            interval_width_std=0.0,
            interval_n_high=2.0,
            interval_coverage_high=0.5,
            mean_realized_variance=4.0,
            mean_predicted_variance=1.0,
            variance_calibration_ratio=4.0,
        ),
    ]
    pooled = average_fold_metrics(folds, [3.0, 1.0])
    assert pooled["interval_width_std"] == pytest.approx(np.std([1.0, 1.0, 1.0, 3.0]))
    assert pooled["interval_n_high"] == 2.0
    assert pooled["interval_coverage_high"] == 0.5
    assert pooled["variance_calibration_ratio"] == pytest.approx(1.0)


def test_auto_endpoints_are_counted_once_in_the_plan():
    spec = _spec(
        quantiles=[0.1, 0.5],
        intervals=ConformalSpec(method="cqr", alpha=0.2, calibration_folds=4),
    )
    assert spec.quantiles == [0.1, 0.5, 0.9]
    assert fits_per_estimator(spec) == 1 + 3 + 8
    assert ModelSpec.model_validate_json(spec.model_dump_json()) == spec
    assert quantile_column(0.0225) == "q02.25"
    assert quantile_columns(["q02.25", "q97.75"]) == {
        "q02.25": 0.0225,
        "q97.75": 0.9775,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "scaled"},
        {"method": "split", "scale_feature": "f1"},
        {"method": "scaled", "scale_feature": "f1", "scale_floor": 0},
        {"method": "split", "crossing": "raise"},
    ],
)
def test_unusable_interval_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ConformalSpec(**kwargs)


def test_interval_bounds_respect_crossings_and_keep_raw_quantiles_intact():
    q = {"q05": np.array([5.0, 1.0]), "q95": np.array([2.0, 6.0])}
    state = {
        "method": "cqr",
        "endpoint_columns": ["q05", "q95"],
        "crossing": "sort",
        "radius": 1.0,
    }
    lo, hi = interval_bounds(np.zeros(2), q, state, pd.DataFrame())
    np.testing.assert_allclose(lo, [1.0, 0.0])
    np.testing.assert_allclose(hi, [6.0, 7.0])
    np.testing.assert_allclose(q["q05"], [5.0, 1.0])
    with pytest.raises(ValidationError, match="Crossed"):
        interval_bounds([], q, dict(state, crossing="raise"), pd.DataFrame())
    with pytest.raises(ValidationError, match="endpoint"):
        interval_bounds([], {}, state, pd.DataFrame())
    lo, hi = interval_bounds([2.0, 4.0], {}, {"radius": 1.0}, pd.DataFrame())
    np.testing.assert_allclose(lo, [1.0, 3.0])
    np.testing.assert_allclose(hi, [3.0, 5.0])


def test_proper_interval_score_and_conditional_width():
    y = np.array([-2.0, 0.0, 1.0, 4.0, 2.0])
    lo = np.zeros(5)
    hi = np.array([1.0, 1.0, 1.0, 3.0, 2.0])
    metrics = distributional_metrics(y, {}, lower=lo, upper=hi, alpha=0.2)
    assert metrics["interval_shortfall"] == pytest.approx(0.6)
    assert metrics["interval_score"] == pytest.approx(1.6 + 6.0)
    frame = pd.DataFrame({"date": [1] * 5, "size": np.arange(5)})
    tails = conditional_diagnostics(frame, "size", y, lo, hi)
    assert tails["interval_width_low"] == 1.0
    assert tails["interval_width_high"] == 2.0
    assert tails["interval_coverage_low"] == 0.0
    assert tails["interval_coverage_high"] == 1.0


def test_forward_blocks_have_a_warmup_and_an_embargo_and_purge():
    frame = _gaussian_dataset(n_dates=81, n_entities=4)["panel"]
    frame["label_end_date"] = frame["date"] + pd.offsets.BDay(5)
    index = SampleIndex.from_frame(frame)
    blocks = list(calibration_splits(index, 3, 2, "forward"))
    assert len(blocks) == 3
    for train, test in blocks:
        assert index.label_end[train].max() < index.dates[test].min()
        assert len(np.unique(index.dates[test])) == 20
        assert not (train & test).any()
    assert sum(test.sum() for _, test in blocks) == 60 * 4


@pytest.mark.parametrize("scheme", ["blocked", "forward"])
def test_calibration_refits_the_raw_transform_on_each_block(monkeypatch, scheme):
    data = _gaussian_dataset(n_dates=100, n_entities=5)
    data["panel"]["f1"] = data["panel"]["f1"].abs() + 0.01
    spec = _spec(
        "ridge",
        intervals=ConformalSpec(
            method="scaled",
            scale_feature="f1",
            diagnostic_feature="f1",
            calibration_scheme=scheme,
        ),
        validation=VALIDATION,
    )
    original = engine._preprocess
    seen = []

    def traced(spec, tr, te, features, *args, **kw):
        if len(te.date.unique()) < 25:
            seen.append((tr.copy(), te.copy()))
        return original(spec, tr, te, features, *args, **kw)

    monkeypatch.setattr(engine, "_preprocess", traced)
    result = engine.run_experiment(data, spec, "calibration", register=False)
    assert len(seen) >= 3
    for tr, te in seen:
        assert not set(tr.date).intersection(te.date)
        if scheme == "forward":
            assert tr.label_end_date.max() < te.date.min()
    metrics = result["oos_metrics"]
    assert metrics["interval_width_low"] < metrics["interval_width_high"]
    assert metrics["interval_width_std"] > 0.0


def test_raw_scale_must_be_a_declared_finite_nonnegative_observable():
    data = _gaussian_dataset(n_dates=100, n_entities=5)
    for name, match in [
        ("target", "declared"),
        ("label_end_date", "declared"),
        ("f1", "nonnegative"),
    ]:
        spec = _spec(
            "ridge",
            intervals=ConformalSpec(method="scaled", scale_feature=name),
            validation=VALIDATION,
        )
        with pytest.raises(ValidationError, match=match):
            engine.run_experiment(data, spec, "reject", register=False)
    data["panel"].loc[0, "f1"] = np.nan
    with pytest.raises(ValidationError, match="finite"):
        engine.run_experiment(data, spec, "reject", register=False)


def test_cqr_real_fold_metrics_and_registered_package():
    data = _gaussian_dataset(n_dates=100, n_entities=5)
    spec = _spec(
        quantiles=[0.5],
        intervals=ConformalSpec(method="cqr", alpha=0.2, calibration_folds=2),
        validation=VALIDATION,
    )
    result = engine.run_experiment(data, spec, "cqr")
    state = load_manifest(result["model_id"]).distribution["conformal"]
    assert state["calibration_scheme"] == "forward"
    assert state["blocks_used"] == 2
    oos = artifacts.load_artifact(result["oos_predictions_uri"])
    assert oos.attrs["prediction_contract"] == result["prediction_contract"]
    assert {"q10", "q90", "q50", "lower", "upper"} <= set(oos)
    assert (oos.lower <= oos[["q10", "q90"]].min(axis=1)).all()
    assert (oos.upper >= oos[["q10", "q90"]].max(axis=1)).all()
    assert (
        result["oos_metrics"]["interval_score"]
        >= result["oos_metrics"]["interval_width"]
    )


@pytest.mark.parametrize("method", ["scaled", "cqr"])
def test_scoring_reconstructs_the_saved_recipe(method, patched_multi_factory):
    kwargs = {"method": method, "calibration_folds": 2}
    if method == "scaled":
        kwargs.update(scale_feature="technical.rsi", scale_floor=35.0)
    spec = _spec(
        "ridge" if method == "scaled" else "quantile",
        intervals=ConformalSpec(**kwargs),
        validation=ValidationSpec(
            train_window=300, test_window=150, embargo=5, min_folds=1
        ),
    )
    model_id = _train_a_model_with_spec(_dataset_spec(), "interval_" + method, spec)
    state = load_manifest(model_id).distribution["conformal"]
    result = score_model(model_id, "2023-12-29", ["AAA", "BBB", "CCC"])
    frame = artifacts.load_artifact(result["predictions_uri"])
    raw = artifacts.load_artifact(result["features_uri"])
    if method == "scaled":
        expansion = state["radius"] * np.maximum(raw["technical.rsi"], 35.0)
        np.testing.assert_allclose(frame.upper, frame.prediction + expansion)
        np.testing.assert_allclose(frame.lower, frame.prediction - expansion)
    else:
        np.testing.assert_allclose(
            frame.upper, np.maximum(frame.q05, frame.q95) + state["radius"]
        )
        np.testing.assert_allclose(
            frame.lower, np.minimum(frame.q05, frame.q95) - state["radius"]
        )
