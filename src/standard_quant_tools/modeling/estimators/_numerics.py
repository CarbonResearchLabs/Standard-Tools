"""Array and optimization checks shared by the panel estimators."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning

from standard_quant_tools.error import ValidationError


def matrix(X: Any, width: int | None = None) -> np.ndarray:
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or not values.shape[1] or (width is None and not len(values)):
        raise ValidationError("X must contain rows and feature columns.")
    if width is not None and values.shape[1] != width:
        raise ValidationError(f"X has {values.shape[1]} features, expected {width}.")
    if not np.isfinite(values).all():
        raise ValidationError(
            "X contains NaN or infinity. Impute missing features first."
        )
    return values


def vector(y: Any, n: int, name: str = "y") -> np.ndarray:
    values = np.asarray(y, dtype=float)
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValidationError(f"{name} must contain one finite value per row of X.")
    return values


def weights(sample_weight: Any, n: int) -> np.ndarray:
    """Treat weights as relative mass and preserve zero-weight exclusions."""
    if sample_weight is None:
        return np.ones(n, dtype=float)
    w = vector(sample_weight, n, "sample_weight")
    if (w < 0).any() or not (w > 0).any():
        raise ValidationError("sample_weight must be nonnegative with positive total.")
    return w / w.max()


def standardize(
    X: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted location and scale learned inside a fit, including inner fits."""
    center = np.average(X, axis=0, weights=w)
    centered = X - center
    scale = np.sqrt(np.average(centered**2, axis=0, weights=w))
    scale[np.ptp(X, axis=0) == 0] = 1.0
    scale[scale == 0] = 1.0
    if not np.isfinite(scale).all():
        raise ValidationError(
            "Feature standardization overflowed. Check feature units."
        )
    return centered / scale, center, scale


def optimize(
    objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
    initial: np.ndarray,
    max_iter: int,
    name: str,
) -> np.ndarray:
    solution = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(max_iter), "gtol": 1e-7, "ftol": 1e-12},
    )
    if (
        not np.isfinite(solution.fun)
        or not np.isfinite(solution.x).all()
        or not np.isfinite(solution.jac).all()
        or solution.status not in (0, 1)
    ):
        raise ValidationError(
            f"{name} fit failed: {solution.message}. Check feature scales."
        )
    if not solution.success:
        warnings.warn(
            f"{name} reached its optimization limit ({solution.message}).",
            ConvergenceWarning,
            stacklevel=2,
        )
    return solution.x
