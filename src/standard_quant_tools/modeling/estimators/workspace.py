"""Preflight the largest extra design matrix allowed by a model and search."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from standard_quant_tools.error import ValidationError

from ..limits import MAX_EXPANDED_COLUMNS

MAX_EXPANDED_CELLS = 32_000_000
MAX_SPLINE_WIDTH = 4096
CONV_BATCH = 256


def check_size(model: str, rows: int, width: int) -> None:
    """Limit intermediate designs even when a caller sets no byte budget."""
    cells = rows * width
    if cells > MAX_EXPANDED_CELLS:
        raise ValidationError(
            f"{model} would use {cells:,} expanded cells, exceeding "
            f"{MAX_EXPANDED_CELLS:,}. Reduce the window, features or model width."
        )


def spline_width(columns: int, knots: int, degree: int) -> int:
    width = int(columns * (knots + degree - 2))
    if width > MAX_SPLINE_WIDTH:
        raise ValidationError(
            f"spline expands to {width} columns, above {MAX_SPLINE_WIDTH}. "
            "Use fewer features or knots."
        )
    return width


def lag_layout(names: Sequence[str], kernel: int) -> tuple[np.ndarray, np.ndarray]:
    """Return oldest-to-newest lag columns per channel and current-only columns."""
    from ..dataset.lags import parse_lag_column
    from ..limits import MAX_LAGS_PER_FEATURE

    if len(names) == 0 or len(set(names)) != len(names):
        raise ValidationError("causal_conv needs distinct named features with lags.")
    columns = {name: i for i, name in enumerate(names)}
    by_channel: dict[str, dict[int, int]] = {}
    current = []
    for name, i in columns.items():
        lag = parse_lag_column(name)
        if lag is None:
            current.append(i)
            continue
        base, depth = lag
        if base not in columns or not 1 <= depth <= MAX_LAGS_PER_FEATURE:
            raise ValidationError(
                f"causal_conv needs the current feature and contiguous lags for {name!r}."
            )
        group = by_channel.setdefault(base, {0: columns[base]})
        if depth in group or parse_lag_column(base) is not None:
            raise ValidationError(
                f"causal_conv cannot identify a unique lag for {name!r}."
            )
        group[depth] = i

    steps = max((max(channel) + 1 for channel in by_channel.values()), default=0)
    if steps < kernel or any(len(channel) != steps for channel in by_channel.values()):
        raise ValidationError(
            "causal_conv needs lagged channels with the same contiguous history "
            f"from __lag1 and at least kernel_size={kernel} steps including today. "
            "Current-only features may be supplied alongside them."
        )
    ordered = [
        [by_channel[base][i] for i in reversed(range(steps))]
        for base in sorted(by_channel)
    ]
    static = [i for i in current if names[i] not in by_channel]
    return np.asarray(ordered, dtype=int), np.asarray(static, dtype=int)


def extra_fit_bytes(model_spec: Any, feature_ids: Sequence[str], n_rows: int) -> int:
    """Charge for model-specific expansion in addition to the panel matrix.

    The largest value on each axis bounds every trial, including TPE.
    Matrix storage is an estimate, as in the rest of the fit planner.
    """
    search = model_spec.search
    estimator = model_spec.estimator
    grid = search.param_grid if search else {}
    ranges = search.param_ranges if search else {}

    # Graph propagation appends columns. Include them in the input and
    # every subsequent expansion before charging the model's workspace.
    names = list(feature_ids)
    for step in model_spec.preprocessing.steps or []:
        if step.type != "graph_aggregate":
            continue
        signals = step.params.get("signals") or names
        output = step.params.get("output", "mean")
        if len(signals) > 64 or len(names) + len(signals) > MAX_EXPANDED_COLUMNS:
            raise ValidationError(
                "graph_aggregate allows at most 64 signals per step and "
                f"{MAX_EXPANDED_COLUMNS} total model columns."
            )
        names += [f"{signal}__peer_{output}" for signal in signals]
    columns = len(names)
    graph_bytes = 8 * n_rows * (columns - len(feature_ids))
    if estimator.type == "stacked":
        # Bases fit sequentially. Their intermediate designs can be
        # released before the next base, so charge the largest.
        choices = [estimator.params.get("base") or [], *grid.get("base", [])]
        return graph_bytes + max(
            (
                _model_bytes(
                    entry["type"], entry.get("params") or {}, names, n_rows, {}, {}
                )
                for base in choices
                for entry in base
            ),
            default=0,
        )
    return graph_bytes + _model_bytes(
        estimator.type, estimator.params, names, n_rows, grid, ranges
    )


def _model_bytes(kind, params, names, n_rows, grid, ranges) -> int:
    def largest(key: str, default: int) -> int:
        values = [params.get(key, default), *grid.get(key, [])]
        if key in ranges:
            values.append(ranges[key].high)
        return int(max(values))

    columns = len(names)
    if kind == "spline":
        width = spline_width(columns, largest("n_knots", 5), largest("degree", 3))
        check_size("spline", n_rows, width)
        return 8 * n_rows * width
    if kind == "discrete_hazard":
        bins = largest("n_bins", 12)
        check_size("discrete_hazard", n_rows, bins)
        # The loss uses per-row hazards, risk-set masks and derivatives.
        return 8 * n_rows * (4 * bins + columns)
    if kind == "causal_conv":
        kernel = largest("kernel_size", 2)
        channels, _ = lag_layout(names, kernel)
        check_size("causal_conv", n_rows, columns)
        filters = largest("filters", 8)
        count, steps = channels.shape
        # Upper bound on the unfolded batch and activation gradients.
        batch_width = steps * (count * kernel + 3 * filters)
        return 8 * (n_rows * columns + min(CONV_BATCH, n_rows) * batch_width)
    return 0
