"""Forecast losses on mean squared log returns per bar, in decimal units."""

from __future__ import annotations

import numpy as np

from standard_quant_tools.error import ValidationError

# Keep a completely flat training window usable. The reference forecast
# is common across candidates, independent of the fitted model's floor.
BASELINE_FLOOR = 1e-14


def _mean(values: np.ndarray) -> float:
    """Preserve ordinary rounding, rescale if the sum alone overflows."""
    with np.errstate(over="ignore"):
        result = float(np.mean(values))
    if np.isfinite(result):
        return result
    magnitude = float(np.max(np.abs(values)))
    return float(np.mean(values / magnitude) * magnitude)


def qlike(y_true: np.ndarray, forecast: np.ndarray) -> float:
    """Mean log(forecast) + realized / forecast, lower is better.

    Dropping the observation-only terms keeps flat-price windows (zero
    realized variance) well defined. Compare losses in the same units.
    """
    y = np.asarray(y_true, dtype=float)
    h = np.asarray(forecast, dtype=float)
    if y.ndim != 1 or h.shape != y.shape or not y.size:
        raise ValidationError("QLIKE needs two aligned, nonempty vectors.")
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValidationError("QLIKE needs finite nonnegative realized variances.")
    if not np.isfinite(h).all() or (h <= 0).any():
        raise ValidationError("QLIKE needs strictly positive finite forecasts.")
    with np.errstate(over="ignore"):
        loss = np.log(h) + y / h
    if not np.isfinite(loss).all():
        raise ValidationError("QLIKE overflowed. Check the variance units.")
    return _mean(loss)


def variance_metrics(
    y_true: np.ndarray,
    forecast: np.ndarray,
    *,
    train_y: np.ndarray | None = None,
) -> dict[str, float]:
    """Forecast calibration and loss against a training-only constant.

    Calibration is the realized mean divided by the predicted mean. A
    value above one indicates underprediction. Both means use squared
    log returns per bar, with no annualization. The benchmark forecast
    is the training mean floored at 1e-14. Report the loss difference
    because QLIKE itself may be zero or negative. Positive improvement
    favors the fitted model, including when realized variance is zero.
    """
    loss = qlike(y_true, forecast)
    observed = _mean(np.asarray(y_true, dtype=float))
    predicted = _mean(np.asarray(forecast, dtype=float))
    ratio = observed / predicted
    if not np.isfinite(ratio):
        raise ValidationError(
            "Variance calibration overflowed. Check the variance units."
        )
    result = {
        "qlike": loss,
        "mean_predicted_variance": predicted,
        "mean_realized_variance": observed,
        "variance_calibration_ratio": ratio,
    }
    if train_y is not None:
        train = np.asarray(train_y, dtype=float)
        if (
            train.ndim != 1
            or not train.size
            or not np.isfinite(train).all()
            or (train < 0).any()
        ):
            raise ValidationError(
                "The variance benchmark needs finite nonnegative training labels."
            )
        reference = max(_mean(train), BASELINE_FLOOR)
        baseline = qlike(y_true, np.full(len(y_true), reference))
        result["baseline_mean_qlike"] = baseline
        result["qlike_improvement"] = baseline - loss
    return result
