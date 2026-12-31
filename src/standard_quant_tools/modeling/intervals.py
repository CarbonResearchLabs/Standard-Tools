"""Date-purged calibration and the shared OOS/deployment interval calculation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from .validation.conformal import MIN_CALIBRATION_ROWS, conformal_radius
from .validation.distributional import quantile_column
from .validation.walk_forward import date_block_splits


def _raw_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        raise ValidationError(f"Missing raw interval feature {column!r}.")
    values = frame[column].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValidationError(
            f"Interval feature {column!r} must be finite before preprocessing."
        )
    return values


def validate_interval_features(
    spec: Any, feature_ids: Sequence[str], panel: pd.DataFrame
) -> None:
    if spec is None:
        return
    for name in (spec.scale_feature, spec.diagnostic_feature):
        if name is None:
            continue
        if name not in feature_ids:
            raise ValidationError(
                f"Interval input {name!r} must be a declared model feature."
            )
        values = _raw_values(panel, name)
        if name == spec.scale_feature and (values < 0).any():
            raise ValidationError(f"Interval scale {name!r} must be nonnegative.")


def _scale(frame: pd.DataFrame, state: Mapping[str, Any]) -> np.ndarray:
    values = _raw_values(frame, state["scale_feature"])
    if (values < 0).any():
        raise ValidationError("Interval scale must be nonnegative at scoring time.")
    return np.maximum(values, float(state["scale_floor"]))


def _endpoints(
    quantiles: Mapping[str, Any], state: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    try:
        low, high = (
            np.asarray(quantiles[column], dtype=float)
            for column in state["endpoint_columns"]
        )
    except (ValueError, KeyError) as exc:
        raise ValidationError(
            "Missing CQR endpoint columns in the prediction package."
        ) from exc
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValidationError("Non-finite CQR endpoint prediction.")
    if state["crossing"] == "raise" and np.any(low > high):
        raise ValidationError(
            "Crossed CQR endpoints. Set crossing='sort' to reorder interval bounds."
        )
    return np.minimum(low, high), np.maximum(low, high)


def _bins(frame: pd.DataFrame, feature: str, count: int) -> np.ndarray:
    """Rank contemporaneous observables, never outcomes or future dates.

    Use mid-ranks so ties stay together. Without cross-sectional variation
    the row gets a sentinel for the common radius.
    """
    values = pd.Series(_raw_values(frame, feature))
    group = values.groupby(frame["date"].to_numpy(), sort=False)
    ranks = group.rank(method="average").to_numpy()
    size = group.transform("size").to_numpy()
    result = np.floor((ranks - 0.5) * count / size).astype(np.int64)
    result[group.transform("max").to_numpy() == group.transform("min").to_numpy()] = -1
    return result


def interval_bounds(
    predictions: Any,
    quantiles: Mapping[str, Any],
    state: Mapping[str, Any],
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the persisted calibration recipe. Older packages carry just a radius."""
    method = state.get("method", "split")
    radius = float(state["radius"])
    if not np.isfinite(radius) or radius < 0:
        raise ValidationError(
            "The calibrated interval radius must be finite and nonnegative."
        )
    if state.get("calibration_bins", 1) > 1:
        count = int(state["calibration_bins"])
        bins = _bins(frame, state["diagnostic_feature"], count)
        radii = np.asarray(state.get("bin_radii", []), dtype=float)
        if radii.shape != (count,) or not np.isfinite(radii).all() or (radii < 0).any():
            raise ValidationError("Invalid grouped calibration radii.")
        radius = np.where(bins < 0, radius, radii[bins])
    if method == "cqr":
        lo, hi = _endpoints(quantiles, state)
        return lo - radius, hi + radius
    if method not in {"split", "scaled"}:
        raise ValidationError(f"Unknown interval method {method!r}.")
    values = np.asarray(predictions, dtype=float)
    width = radius * _scale(frame, state) if method == "scaled" else radius
    return values - width, values + width


def calibration_splits(index: Any, folds: int, embargo: int, scheme: str):
    """For forward calibration reserve the first block for the initial fit."""
    count = folds + int(scheme == "forward")
    dates = index.dates
    if len(np.unique(dates)) < count:
        raise ValidationError(
            f"conformal calibration needs at least {count} distinct dates in the training window for {folds} {scheme} folds."
        )
    for train, test in date_block_splits(
        dates, index.label_end, n_folds=count, embargo=embargo
    ):
        if scheme == "forward":
            train &= dates < dates[test].min()
        if train.any():
            yield train, test


def fit_interval(
    estimator_cls: Any,
    params: dict[str, Any],
    model_spec: Any,
    arrays: Any,
    *,
    frame: pd.DataFrame,
    feature_ids: list[str],
    n_jobs: int | None = None,
    exact_n_jobs: bool = False,
    horizon: int | None = None,
    notes: list[Any] | None = None,
) -> dict[str, Any]:
    """Learn calibration scores using a separate preprocessing fit in each block.

    CQR uses nonnegative conformity scores. The correction can widen an
    under-covering conditional band, never shrink an already wide band.
    """
    from . import engine as _engine

    spec = model_spec.intervals
    index = arrays.index
    if index is None or len(index.dates) != len(frame):
        raise ValidationError(
            "Conformal calibration needs aligned raw features and the sample index."
        )
    scheme = spec.calibration_scheme
    if scheme == "auto":
        scheme = "blocked" if spec.method == "split" else "forward"
    state = {
        "method": spec.method,
        "alpha": float(spec.alpha),
        "calibration_scheme": scheme,
        "calibration_folds": int(spec.calibration_folds),
    }
    if n_jobs is None:
        n_jobs = model_spec.budget.resolved_max_parallelism()
    fits = [("point", params)]
    if spec.method == "scaled":
        state.update(scale_feature=spec.scale_feature, scale_floor=spec.scale_floor)
    if spec.method == "cqr":
        support = _engine.quantile_support("regression", model_spec.estimator.type)
        if support is None:
            raise ValidationError("CQR requires a quantile estimator.")
        fits = [
            (quantile_column(q), {**params, **support.fixed, support.param: float(q)})
            for q in (spec.alpha / 2, 1 - spec.alpha / 2)
        ]
        state.update(
            endpoint_columns=[column for column, _ in fits], crossing=spec.crossing
        )
    scores = []
    groups = []
    for train, test in calibration_splits(
        index, spec.calibration_folds, model_spec.validation.embargo, scheme
    ):
        training, held = frame.iloc[train], frame.iloc[test]
        a, b = _engine._preprocess(model_spec, training, held, feature_ids)
        _engine._refuse_missing_after_preprocessing(
            a, b, model_spec, "conformal calibration"
        )
        inner = index.take(train)
        weights = _engine._fold_sample_weights(model_spec, inner)
        predictions = {}
        for column, kw in fits:
            model = _engine._instantiate(
                estimator_cls,
                kw,
                model_spec.random_seed,
                n_jobs=n_jobs,
                exact_n_jobs=exact_n_jobs,
            )
            _engine._fit(
                model,
                a.to_numpy(),
                arrays.y[train],
                weights,
                index=inner,
                horizon=horizon,
                notes=notes,
                columns=list(a.columns),
                auxiliary=None if arrays.auxiliary is None else arrays.auxiliary[train],
            )
            predictions[column] = np.asarray(
                model.predict(b.to_numpy()), dtype=float
            ).reshape(-1)
        y = arrays.y[test]
        if spec.method == "cqr":
            lo, hi = _endpoints(predictions, state)
            score = np.maximum(0.0, np.maximum(lo - y, y - hi))
        else:
            score = np.abs(y - predictions["point"])
            if spec.method == "scaled":
                score = score / _scale(held, state)
        if not np.isfinite(score).all():
            raise ValidationError(
                "Non-finite conformity scores in interval calibration."
            )
        scores.append(score)
        if spec.calibration_bins > 1:
            groups.append(_bins(held, spec.diagnostic_feature, spec.calibration_bins))
    if not scores:
        raise ValidationError(
            "conformal calibration held out no rows after the embargo and the purge."
        )
    pooled = np.concatenate(scores)
    if pooled.size < MIN_CALIBRATION_ROWS:
        raise ValidationError(
            f"conformal calibration has {pooled.size} held-out residual(s), fewer than the {MIN_CALIBRATION_ROWS} required. Widen train_window."
        )
    state.update(
        radius=float(conformal_radius(pooled, spec.alpha)),
        n_calibration=int(pooled.size),
        blocks_used=len(scores),
    )
    if groups:
        membership = np.concatenate(groups)
        counts = []
        radii = []
        for group_id in range(spec.calibration_bins):
            subset = pooled[membership == group_id]
            counts.append(int(subset.size))
            radii.append(
                float(conformal_radius(subset, spec.alpha))
                if subset.size >= spec.min_bin_rows
                else state["radius"]
            )
        state.update(
            calibration_bins=spec.calibration_bins,
            diagnostic_feature=spec.diagnostic_feature,
            min_bin_rows=spec.min_bin_rows,
            bin_counts=counts,
            bin_radii=radii,
            unassigned_count=int(np.count_nonzero(membership < 0)),
        )
    return state


def conditional_diagnostics(
    frame: pd.DataFrame,
    feature: str,
    truth: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    """Low/high tails within each decision date, excluding dates with tied tails."""
    values = pd.Series(_raw_values(frame, feature))
    group = values.groupby(frame["date"].to_numpy(), sort=False)
    rank = group.rank(method="average")
    count = group.transform("size")
    position = (rank - 1) / (count - 1).replace(0, np.nan)
    out = {}
    for name, mask in (("low", position <= 0.2), ("high", position >= 0.8)):
        rows = mask.to_numpy()
        out[f"interval_n_{name}"] = float(rows.sum())
        if rows.any():
            out[f"interval_coverage_{name}"] = float(
                np.mean(((truth >= lower) & (truth <= upper))[rows])
            )
            out[f"interval_width_{name}"] = float(np.mean((upper - lower)[rows]))
    return out
