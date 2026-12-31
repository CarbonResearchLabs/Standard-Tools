"""Use a walk-forward variance forecast to scale covariance in the optimizer.

Expected returns come from the directional model. Only the risk matrix
changes. One-step squared log returns serve as a local approximation for
simple-return variance. No annualization is applied here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from . import artifacts
from .specs import VarianceForecastSpec


def rescale_covariance(
    covariance: np.ndarray, forecast: np.ndarray, *, blend: float = 1.0
) -> np.ndarray:
    """Preserve correlations, replacing each variance by a convex blend.

    A missing forecast leaves its marginal variance unchanged. A zero
    diagonal has no identified correlations, so keep that asset independent.
    The result is PSD for any PSD input, including rank-deficient inputs.
    """
    matrix = np.asarray(covariance, dtype=np.float64)
    values = np.asarray(forecast, dtype=np.float64)
    if (
        values.ndim != 1
        or matrix.shape != (len(values), len(values))
        or not values.size
    ):
        raise ValidationError("Forecast vector and covariance dimensions disagree.")
    if not np.isfinite(matrix).all() or not np.allclose(
        matrix, matrix.T, rtol=1e-9, atol=1e-14
    ):
        raise ValidationError("The historical covariance must be finite and symmetric.")
    diagonal = matrix.diagonal()
    if (diagonal < 0).any() or not (0.0 <= blend <= 1.0):
        raise ValidationError(
            "Use nonnegative historical variances and blend in [0, 1]."
        )
    if np.isinf(values).any() or (values <= 0.0).any():
        raise ValidationError(
            "Expected finite positive variance forecasts or NaN for missing observations."
        )
    if blend == 0 or np.isnan(values).all():
        return matrix.copy()
    target = np.where(
        np.isnan(values), diagonal, (1 - blend) * diagonal + blend * values
    )
    positive = diagonal > 0.0
    scale = np.zeros_like(diagonal)
    scale[positive] = np.sqrt(target[positive]) / np.sqrt(diagonal[positive])
    adjusted = matrix * scale[:, None] * scale[None, :]
    np.fill_diagonal(adjusted, target)
    if not np.isfinite(adjusted).all():
        raise ValidationError(
            "Variance rescaling exceeded the numeric range. Verify the forecast units."
        )
    return adjusted


def aligned_forecasts(
    frame: pd.DataFrame, schedule: pd.DatetimeIndex, names: Sequence[str]
) -> np.ndarray:
    """Match instants and entity keys exactly. No forward or backward fill."""
    if not {"date", "entity", "prediction"} <= set(frame.columns) or frame.empty:
        raise ValidationError(
            "The variance model has no usable out-of-sample prediction panel."
        )
    if (
        not frame.columns.is_unique
        or frame[["date", "entity", "prediction"]].isna().any().any()
    ):
        raise ValidationError(
            "The variance model contains null keys, null forecasts or duplicate columns."
        )
    try:
        dates = pd.DatetimeIndex(frame.date)
        values = frame.prediction.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            "The variance prediction dates and values must be valid."
        ) from exc
    if (dates.tz is None) != (schedule.tz is None):
        raise ValidationError(
            "The variance model and trading calendar must agree on timestamp awareness."
        )
    if dates.tz is not None:
        dates = dates.tz_convert(schedule.tz)
    if dates.hasnans or (values <= 0).any() or not np.isfinite(values).all():
        raise ValidationError(
            "Variance forecasts require valid timestamps and finite, strictly positive values."
        )
    panel = pd.DataFrame(
        {"date": dates, "entity": frame.entity.to_numpy(), "value": values}
    )
    if panel.duplicated(["date", "entity"]).any():
        raise ValidationError(
            "Duplicate variance forecast at a decision timestamp for one entity."
        )
    relevant = panel[panel.date.isin(schedule) & panel.entity.isin(names)]
    if relevant.empty:
        raise ValidationError(
            "The variance model covers no matching decision times and assets."
        )
    wide = relevant.pivot(index="date", columns="entity", values="value")
    return wide.reindex(index=schedule, columns=names).to_numpy(dtype=float)


@dataclass
class ForecastRisk:
    spec: VarianceForecastSpec
    values: np.ndarray
    metadata: dict[str, Any]
    used: int = 0
    missing: int = 0

    def covariance(
        self,
        matrix: np.ndarray,
        row: int,
        present: np.ndarray,
        date: Any,
        names: list[str],
    ) -> tuple[np.ndarray, int]:
        values = self.values[row, present]
        missing = np.isnan(values)
        count = int(missing.sum())
        if count and self.spec.missing == "raise":
            absent = [names[i] for i in np.flatnonzero(missing)[:6]]
            raise ValidationError(
                f"Missing variance forecasts at {date} for {absent}. Set variance_forecast.missing='historical' to retain their trailing variances."
            )
        self.used += len(values) - count
        self.missing += count
        return (
            rescale_covariance(matrix, values, blend=self.spec.blend),
            len(values) - count,
        )

    def diagnostics(self) -> dict[str, Any]:
        total = self.used + self.missing
        return {
            **self.metadata,
            "used": self.used,
            "historical_fallbacks": self.missing,
            "forecast_share": self.used / total if total else None,
        }


def load_forecast_risk(
    spec: VarianceForecastSpec,
    schedule: pd.DatetimeIndex,
    names: Sequence[str],
    *,
    horizon: int,
    interval: str | None,
    calendar: str | None,
) -> ForecastRisk:
    """Read only the verified OOS artifact. A refit score has a different timing contract."""
    from .registry.model_registry import (
        load_dataset_spec,
        load_manifest,
        resolve_model_artifact,
    )

    manifest = load_manifest(spec.model_id)
    expected = f"future_realized_variance:{horizon}"
    if manifest.task != "regression" or manifest.target_id != expected:
        raise ValidationError(
            f"Risk model must forecast {expected!r} in squared log returns per bar. Got {manifest.target_id!r}."
        )
    if manifest.validation_method != "walk_forward":
        raise ValidationError(
            "A variance risk input requires walk_forward predictions. Other validation methods may train on later rows."
        )
    source = load_dataset_spec(spec.model_id)
    if interval is not None and source.get("interval", "1d") != interval:
        raise ValidationError(
            "The variance model and trading signals must use the same bar interval."
        )
    if (interval is not None or calendar is not None) and source.get(
        "calendar"
    ) != calendar:
        raise ValidationError(
            "The variance model and trading signals must use the same exchange calendar."
        )
    digest = manifest.content_hashes.get("oos_predictions")
    if not digest or not manifest.oos_predictions_uri:
        raise ValidationError(
            "Missing verified variance OOS artifact. Register a new model with its prediction panel."
        )
    path = Path(
        resolve_model_artifact(spec.model_id, str(manifest.oos_predictions_uri))
    )
    artifacts.verify_file(path, digest, "oos_predictions")
    frame = artifacts.load_artifact(str(path))
    stored = frame.attrs.get("prediction_contract") or {}
    if (
        stored.get("target_id", expected) != expected
        or stored.get("validation_method", "walk_forward") != "walk_forward"
    ):
        raise ValidationError(
            "The variance prediction metadata contradicts the model manifest."
        )
    grid = aligned_forecasts(frame, schedule, names)
    return ForecastRisk(
        spec,
        grid,
        {
            **spec.model_dump(),
            "forecast_horizon": horizon,
            "oos_predictions_hash": digest,
            "bar_interval": source.get("interval", "1d"),
            "calendar": source.get("calendar"),
            "units": "squared log returns per bar",
            "covariance_use": "marginal variance only, trailing correlations retained",
        },
    )
