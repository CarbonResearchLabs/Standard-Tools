"""
Split conformal intervals: a prediction plus or minus a residual quantile
learned on rows the estimator did not fit.

WHY NOT THE TRAINING RESIDUALS. An estimator's residuals on the rows it
was fitted to are optimistic in exactly the way that matters here -- a
flexible model fits its training rows closely and would report a narrow
interval that the next fold does not honour. Split conformal reads the
residuals on HELD-OUT rows instead: the training window is cut into
contiguous date blocks, the estimator is refit without each block, and
the absolute residuals on that block are collected. The (1 - alpha)
quantile of those, with the finite-sample correction, is the radius, and
for exchangeable rows an interval of that radius covers a new outcome
with probability at least 1 - alpha.

THE SAME DISCIPLINE AS EVERY OTHER SPLIT HERE. Blocks are contiguous in
time, the rows within `embargo` dates of a block are left out of the
refit, and a training row whose label reaches into the block is purged by
the same `label_overlap_mask` the outer folds and the inner search use.
A residual read on a row whose label the refit had already seen would be
too small, and the interval too narrow, in the direction that flatters.

WHAT IS NOT CLAIMED. Exchangeability is the assumption, and a return panel
is not exchangeable across regimes: coverage is honest on average over the
window and can fail in a regime the calibration window did not contain.
The reported OOS coverage is the check, and it is why the metric is
computed on the test rows rather than taken from the theory.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np

from standard_quant_tools.error import ValidationError

from .walk_forward import date_block_splits

#: Fewer held-out residuals than this cannot place a quantile at any
#: level a caller would ask for.
MIN_CALIBRATION_ROWS = 10

FitPredict = Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]


def calibration_masks(
    row_dates: np.ndarray,
    label_end: Optional[np.ndarray],
    *,
    folds: int,
    embargo: int,
    scheme: str,
):
    """Shared blocked and forward calibration on whole dates after purging."""
    if scheme not in ("blocked", "forward"):
        raise ValidationError(f"Unknown calibration scheme {scheme!r}.")
    if folds < 1 or (scheme == "blocked" and folds < 2) or embargo < 0:
        raise ValidationError("Invalid calibration folds or embargo.")
    count = folds + int(scheme == "forward")
    dates = np.asarray(row_dates)
    if len(np.unique(dates)) < count:
        raise ValidationError(
            f"conformal calibration needs at least {count} distinct dates in "
            f"the training window for {folds} {scheme} folds."
        )
    for train, test in date_block_splits(
        dates, label_end, n_folds=count, embargo=embargo
    ):
        if scheme == "forward":
            train &= dates < dates[test].min()
        if train.any():
            yield train, test


def pool_calibration_scores(blocks: list[np.ndarray]) -> np.ndarray:
    """Check the minimum sample on the pooled observations, once per fit."""
    if not blocks:
        raise ValidationError(
            "conformal calibration held out no rows after the embargo and the purge."
        )
    pooled = np.concatenate(blocks)
    if pooled.size < MIN_CALIBRATION_ROWS:
        raise ValidationError(
            f"conformal calibration has {pooled.size} held-out residual(s), fewer "
            f"than the {MIN_CALIBRATION_ROWS} required. Widen train_window."
        )
    return pooled


def held_out_residuals(
    fit_predict: FitPredict,
    row_dates: np.ndarray,
    label_end: Optional[np.ndarray],
    *,
    n_folds: int,
    embargo: int = 0,
) -> np.ndarray:
    """
    Absolute residuals on rows held out in `n_folds` contiguous date
    blocks, each block predicted by a refit that excluded it, its embargo
    band and every row whose label reaches into it.

    `fit_predict(train_mask, test_mask)` fits on the first rows and returns
    `(y_true, y_pred)` for the second; it is supplied by the engine so the
    refit is the engine's own -- same estimator, same parameters, same
    weights.
    """
    residuals = []
    for train_mask, test_mask in calibration_masks(
        row_dates, label_end, folds=n_folds, embargo=embargo, scheme="blocked"
    ):
        truth, prediction = fit_predict(train_mask, test_mask)
        # A vector and a one-column matrix would broadcast to an n by n
        # array. Each held-out observation contributes exactly one score.
        expected = int(test_mask.sum())
        y = np.asarray(truth, dtype=float)
        pred = np.asarray(prediction, dtype=float)
        allowed = ((expected,), (expected, 1))
        if y.shape not in allowed or pred.shape not in allowed:
            raise ValidationError(
                f"Expected one outcome and prediction per held-out row ({expected})."
            )
        block = np.abs(y.ravel() - pred.ravel())
        residuals.append(block[np.isfinite(block)])
    return pool_calibration_scores(residuals)


def conformal_radius(residuals: np.ndarray, alpha: float) -> float:
    """
    The split-conformal radius: the ceil((n + 1)(1 - alpha))-th smallest
    absolute residual. When that rank exceeds n -- too few residuals for
    the level asked -- the largest residual stands, which is the honest
    (wide) answer rather than a narrower one the sample cannot support.
    """
    if not 0 < alpha < 1:
        raise ValidationError("conformal_radius: alpha must be between zero and one.")
    values = np.asarray(residuals, dtype=float).ravel()
    n = values.size
    if n == 0:
        raise ValidationError("conformal_radius: no residuals")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValidationError("conformal_radius requires finite nonnegative scores.")
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    return float(np.partition(values, rank - 1)[rank - 1])


__all__ = ["MIN_CALIBRATION_ROWS", "conformal_radius", "held_out_residuals"]
