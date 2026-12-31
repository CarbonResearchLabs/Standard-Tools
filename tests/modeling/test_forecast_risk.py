"""Forecast integration, independently verifying alignment, eligibility and sizing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import artifacts
from standard_quant_tools.modeling.plan import fit_count, fits_inside_one
from standard_quant_tools.modeling.portfolio_eval import mean_variance_weights
from standard_quant_tools.modeling.registry.model_registry import (
    load_manifest,
    resolve_model_artifact,
)
from standard_quant_tools.modeling.risk_forecast import (
    ForecastRisk,
    aligned_forecasts,
    load_forecast_risk,
    rescale_covariance,
)
from standard_quant_tools.modeling.specs import (
    ModelSpec,
    TargetSpec,
    VarianceForecastSpec,
)

from .test_mean_variance_transform import _hadamard_closes, _spec
from .test_scoring import _dataset_spec, _train_a_model_with_spec


def test_rescaling_preserves_correlations_and_psd_even_for_singular_input():
    design = np.array([[1.0, -2.0, 0.0, 2.0], [3.0, 2.0, 0.0, 1.0]])
    matrix = design.T @ design
    target = np.array([9.0, 16.0, 1.0, np.nan])
    changed = rescale_covariance(matrix, target, blend=0.5)
    np.testing.assert_allclose(np.diag(changed), [9.5, 12.0, 0.5, 5.0])
    assert np.linalg.eigvalsh(changed).min() >= -1e-12

    def correlations(cov):
        nonconstant = cov[np.ix_([0, 1, 3], [0, 1, 3])]
        sd = np.sqrt(nonconstant.diagonal())
        return nonconstant / np.outer(sd, sd)

    np.testing.assert_allclose(correlations(matrix), correlations(changed))
    np.testing.assert_allclose(changed[2], [0.0, 0.0, 0.5, 0.0])
    np.testing.assert_array_equal(matrix, design.T @ design)
    np.testing.assert_array_equal(rescale_covariance(matrix, target, blend=0.0), matrix)


@pytest.mark.parametrize("forecast", [[0.0, 1.0], [1.0, -1.0], [1.0, np.inf], [2.0]])
def test_unusable_risk_fails_closed(forecast):
    with pytest.raises(ValidationError):
        rescale_covariance(np.eye(2), forecast)


def test_no_carry_backfill_or_local_clock_coercion():
    dates = pd.date_range("2026-11-01 05:00", tz="UTC", freq="h", periods=3)
    predictions = pd.DataFrame(
        {
            "date": dates[[0, 1, 2]],
            "entity": ["A", "B", "A"],
            "prediction": [2.0, 3.0, 4.0],
        }
    )
    schedule = dates.tz_convert("America/New_York")
    out = aligned_forecasts(predictions, schedule, ["B", "A"])
    np.testing.assert_allclose(out, [[np.nan, 2.0], [3.0, np.nan], [np.nan, 4.0]])
    with pytest.raises(ValidationError, match="aware"):
        aligned_forecasts(predictions, dates.tz_localize(None), ["A"])
    with pytest.raises(ValidationError, match="Duplicate"):
        aligned_forecasts(pd.concat([predictions, predictions]), dates, ["A"])
    with pytest.raises(ValidationError, match="no matching"):
        aligned_forecasts(predictions, dates + pd.Timedelta("1min"), ["A"])


def test_fallback_is_explicit_counts_only_tradable_names_and_uses_no_future_dates():
    matrix = np.diag([2.0, 4.0])
    values = np.array([[np.nan, 9.0, 1.0], [7.0, 0.5, 9.0]])
    spec = VarianceForecastSpec(model_id="mdl_example")
    risk = ForecastRisk(spec, values, {})
    with pytest.raises(ValidationError, match="Missing variance"):
        risk.covariance(matrix, 0, np.array([0, 1]), "2025-01-01", ["A", "B"])
    risk = ForecastRisk(spec.model_copy(update={"missing": "historical"}), values, {})
    changed, used = risk.covariance(
        matrix, 0, np.array([0, 1]), "2025-01-01", ["A", "B"]
    )
    assert used == 1 and risk.diagnostics()["forecast_share"] == 0.5
    np.testing.assert_allclose(changed, np.diag([2.0, 9.0]))


def test_optimizer_scales_only_risk_and_keeps_alpha_fixed(monkeypatch):
    names = [f"N{i}" for i in range(8)]
    closes = _hadamard_closes(names, 40)
    dates = closes.index[[20]]
    panel = pd.DataFrame([np.arange(-4.0, 4.0)], index=dates, columns=names)
    historical = closes.pct_change().iloc[5:21].var().to_numpy()
    options = dict(
        ic=0.05,
        risk_lookback=16,
        sizing="risk_aversion",
        risk_aversion=100.0,
        cost_aware=False,
    )

    def optimize(**changes):
        return mean_variance_weights(
            panel,
            dates,
            closes,
            _spec(**options, **changes),
            linear_cost=0.0,
            periods_per_year=252.0,
            fill_price="close",
            target_horizon=1,
        )

    baseline, _, _ = optimize()

    def fixture(spec, schedule, ordered, **kw):
        assert list(ordered) == names and kw["horizon"] == 1
        return ForecastRisk(spec, 4 * historical[None, :], {})

    monkeypatch.setattr(
        "standard_quant_tools.modeling.risk_forecast.load_forecast_risk", fixture
    )
    weights, stats, records = optimize(variance_forecast={"model_id": "mdl_example"})
    np.testing.assert_allclose(weights, baseline / 4.0, atol=1e-8)
    assert stats["variance_forecast"]["used"] == 8
    assert records.iloc[0].n_variance_forecasts == 8


def test_verified_oos_panel_never_uses_the_full_sample_refit(patched_multi_factory):
    data = _dataset_spec(target=TargetSpec(type="future_realized_variance", horizon=5))
    model_id = _train_a_model_with_spec(
        data,
        "ds_risk",
        ModelSpec(
            task="regression",
            estimator={"type": "variance_log_link"},
            validation={"train_window": 200, "test_window": 80, "embargo": 5},
        ),
    )
    manifest = load_manifest(model_id)
    path = Path(resolve_model_artifact(model_id, manifest.oos_predictions_uri))
    frame = artifacts.load_artifact(str(path))
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))

    def load(**kw):
        return load_forecast_risk(
            VarianceForecastSpec(model_id=model_id),
            dates,
            data.universe,
            **{**dict(interval="1d", horizon=5, calendar=data.calendar), **kw},
        )

    risk = load()
    assert (
        risk.metadata["oos_predictions_hash"]
        == manifest.content_hashes["oos_predictions"]
    )
    np.testing.assert_allclose(
        risk.values,
        frame.pivot(index="date", columns="entity", values="prediction")[data.universe],
    )
    with pytest.raises(ValidationError, match="must forecast"):
        load(horizon=3)
    with pytest.raises(ValidationError, match="same bar"):
        load(interval="5m")
    with pytest.raises(ValidationError, match="same exchange"):
        load(calendar="XNYS" if data.calendar is None else None)
    # The test fixture owns this temporary package.
    with path.open("ab") as handle:
        handle.write(b"test")
    with pytest.raises(ValidationError):
        load()


def test_every_stack_candidate_is_charged_against_the_fit_budget():
    model = ModelSpec(
        task="regression",
        estimator={
            "type": "stacked",
            "params": {
                "base": [{"type": "ridge"}, {"type": "linear"}],
                "inner_folds": 2,
            },
        },
        validation={"train_window": 200, "test_window": 60},
        search={"param_grid": {"inner_folds": [2, 5]}, "inner_splits": 2},
    )
    assert fits_inside_one(model) == 2 * (5 + 1)
    # Two outer windows and the final refit. Four search fits and one
    # selected fit each. Every fit is itself a nested stack.
    assert fit_count(model, 2) == 3 * 5 * 12
