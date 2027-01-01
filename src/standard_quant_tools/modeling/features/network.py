"""
Universe-scope correlation-NETWORK features: where an entity sits in the
graph its universe forms, rather than how much of the dominant factor it
carries.

WHAT IS DELIBERATELY NOT HERE. Eigenvector centrality of the correlation
matrix is, up to normalisation, the leading eigenvector of that matrix --
which is exactly what `factors.pca_loading` already computes and has
computed since this package had features at all. Registering it again under
a graph-theoretic name would be the same number twice with two
explanations, so the two features below are chosen because they are NOT
recoverable from PC1.

  network.avg_correlation -- an entity's mean correlation to the rest of
  the universe. PC1 loading is signed and variance-weighted, so a
  high-volatility name loads heavily whether or not it moves WITH anything;
  mean correlation is scale-free and answers the different question of how
  much company a name keeps. In a one-factor universe the two agree, and
  the gap between them is informative precisely when it is not one-factor.

  network.mst_degree -- the entity's degree in the minimum spanning tree of
  the correlation-distance matrix (Mantegna's construction). This is LOCAL
  topology: a hub is a name that other names route through, which is a
  statement about the graph's shape and not about any global factor. A
  universe can have a flat PC1 and a highly centralised tree, and a
  universe's tree can reorganise while PC1 barely moves.

THE DISTANCE IS NOT THE CORRELATION. Edges are weighted by
d = sqrt(2(1 - rho)), the standard metric for this: it is a true distance
(zero only when rho is 1, and satisfying the triangle inequality), which a
raw correlation or its negation is not. A spanning tree built on a
non-metric weight is a tree over nothing in particular.

REFIT COST. Both follow the rolling-refit design `factors.py` established
for the same reason -- a correlation structure does not move meaningfully
day to day, and recomputing an N-by-N correlation plus a spanning tree on
every bar is work spent on a value that barely changes. They are refit
every `refit_every` bars over a trailing `window` and held fixed between,
so the reported value is always the one most recently ESTIMATED, never
interpolated toward a future one. The refit bars are the grid
`features.schedule` fixes from each bar's date, so a value at a date is
the same whatever window the frame was fetched for (findings D17).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from standard_quant_tools._jit import njit
from standard_quant_tools.error import ValidationError
from standard_quant_tools.portfolio import construction

from .base import FeatureContext, FeatureDefinition, FeatureScope, TemporalSupport
from .registry import register_feature
from .schedule import refit_mask

#: Below this a correlation matrix over the window is too noisy to build a
#: tree from -- the estimate's own error exceeds the differences between
#: edges, so the tree is a sample of noise rather than a structure.
MIN_WINDOW = 20

#: A tree needs at least two nodes to have an edge at all.
MIN_ENTITIES = 2


def _validate(window: int, refit_every: int, feature_id: str) -> None:
    if window < MIN_WINDOW:
        raise ValidationError(
            f"{feature_id}: window must be >= {MIN_WINDOW}, got {window}. A "
            "correlation matrix estimated on fewer observations has an error "
            "larger than the differences between its entries, so the network "
            "built from it describes sampling noise."
        )
    if refit_every < 1:
        raise ValidationError(
            f"{feature_id}: refit_every must be >= 1, got {refit_every}"
        )


def _pairwise_correlation(frame: pd.DataFrame, min_periods: int) -> np.ndarray:
    """
    `frame.corr(min_periods=min_periods).to_numpy()`, bit for bit, NaN
    pattern included.

    `min_periods` sends pandas down its pairwise `nancorr` path, a
    Python-level walk over column pairs. The native kernel that
    `hierarchical_risk_parity` uses runs the same Welford arithmetic per
    pair in row order, with the same `min_periods` rule, so it is used
    wherever it reproduces the installed pandas (the check, and the clip
    pandas 3 applies, live with that kernel); pandas computes it otherwise.
    Welford's updates are centred as they go, so a panel of price levels
    around 1e8 is as exact here as in pandas, and no BLAS product is
    involved whose last bits could follow the machine's thread count.
    """
    if construction.HAS_CPP and construction._native_correlation_mode() != "pandas":
        values = frame.to_numpy(dtype=float, na_value=np.nan, copy=False)
        matrix = np.asarray(
            construction._cpp_core.pearson_correlation(values, min_periods)
        )
        if construction._correlation_mode == "clip":
            np.clip(matrix, -1.0, 1.0, out=matrix)
        return matrix
    # A copy: under pandas 3 the frame's array is a read-only view, and the
    # callers write the diagonal.
    return frame.corr(min_periods=min_periods).to_numpy(copy=True)


def _correlation(window_slice: pd.DataFrame):
    """Correlation over one window and the entities it covers, or None if
    it is not estimable."""
    usable = window_slice.dropna(axis=1, how="all")
    if usable.shape[1] < MIN_ENTITIES:
        return None
    matrix = _pairwise_correlation(usable, MIN_WINDOW)
    if np.isnan(matrix).all():
        return None
    return matrix, usable.columns


def _avg_correlation_at(window_slice: pd.DataFrame):
    """Each entity's mean correlation to the others in this window."""
    estimate = _correlation(window_slice)
    if estimate is None:
        return None
    values, columns = estimate
    # The diagonal is 1 by construction and would drag every entity's mean
    # toward its own self-correlation, which says nothing about anything.
    np.fill_diagonal(values, np.nan)
    # A constant or warming-up name may have no peers. Its mean is NaN.
    # Reuse the private matrix for the same zero-filled sum as nanmean.
    missing = np.isnan(values)
    counts = values.shape[1] - missing.sum(axis=1)
    values[missing] = 0.0
    with np.errstate(invalid="ignore"):
        means = values.sum(axis=1) / counts
    return pd.Series(means, index=columns)


def _prim_degrees(distance: np.ndarray) -> np.ndarray:
    """
    Spanning-tree degree per node, by Prim over a DENSE distance matrix.

    WHY NOT `scipy.sparse.csgraph.minimum_spanning_tree`. It reads a stored
    zero as "no edge", and a perfectly correlated pair has Mantegna distance
    sqrt(2(1-1)) = 0 -- so the single edge the construction most wants is
    the one silently discarded. Two entities that move identically returned
    degrees {0, 0}, and a two-node spanning tree has exactly one edge, so
    the only possible answer was {1, 1}. In a larger universe the edge count
    stayed right and the tree rerouted around the duplicate, corrupting
    precisely the topology this feature exists to measure. Reachable through
    a dual listing, a symbol repeated in a universe, or stale repeated
    prices.

    Prim carries no sparsity convention, so zero is an ordinary weight. It
    is also faster here: the matrix is dense by construction, and building
    a CSR graph to run Kruskal over it is work with nothing to show for it.
    """
    return _prim_degrees_kernel(np.ascontiguousarray(distance, dtype=np.float64))


@njit(cache=True)
def _prim_degrees_kernel(distance):
    """Prim's loop, one pass over the nodes not yet in the tree per step.
    The next node is the first at the smallest distance to the tree, so
    ties go to the lowest index."""
    n = distance.shape[0]
    degrees = np.zeros(n)
    if n < 2:
        return degrees
    in_tree = np.zeros(n, dtype=np.bool_)
    best = np.full(n, np.inf)
    parent = np.full(n, -1, dtype=np.int64)
    best[0] = 0.0
    for _ in range(n):
        node = -1
        nearest = np.inf
        for j in range(n):
            if not in_tree[j] and best[j] < nearest:
                nearest = best[j]
                node = j
        if node < 0:
            break  # a disconnected component; the rest have no edge to add
        in_tree[node] = True
        if parent[node] >= 0:
            degrees[node] += 1.0
            degrees[parent[node]] += 1.0
        for j in range(n):
            if not in_tree[j] and distance[node, j] < best[j]:
                best[j] = distance[node, j]
                parent[j] = node
    return degrees


def _mst_degree_at(window_slice: pd.DataFrame):
    """Each entity's degree in the correlation-distance spanning tree."""
    estimate = _correlation(window_slice)
    if estimate is None:
        return None
    rho, columns = estimate
    # An unestimable pair gets the maximum distance rather than zero: zero
    # is the CLOSEST possible pair, so using it for "never measured" would
    # pull the tree straight through a pair nobody observed.
    rho = np.where(np.isfinite(rho), rho, -1.0)
    distance = np.sqrt(np.clip(2.0 * (1.0 - rho), 0.0, None))
    np.fill_diagonal(distance, 0.0)
    return pd.Series(_prim_degrees(distance), index=columns)


def network_refits(
    returns: pd.DataFrame, window: int, refit_every: int, context: FeatureContext
) -> np.ndarray:
    """Refresh on the global grid and immediately after constituent changes."""
    mask = refit_mask(
        returns.index, window, refit_every, getattr(context, "interval", None)
    )
    periods = getattr(context, "membership_periods", None)
    if periods is not None and len(returns) >= window:
        codes = periods.to_numpy()
        changed = (codes[1:] != codes[:-1]).any(axis=1)
        mask[window - 1 :] |= changed[window - 2 :]
    return np.flatnonzero(mask)


def _rolling_network(
    returns_panel: pd.DataFrame,
    window: int,
    refit_every: int,
    at_window,
    feature_id: str,
    context: FeatureContext,
) -> pd.DataFrame:
    """Refit `at_window` every `refit_every` bars, hold it between refits."""
    _validate(window, refit_every, feature_id)
    n = len(returns_panel)
    out = pd.DataFrame(np.nan, index=returns_panel.index, columns=returns_panel.columns)
    starts = network_refits(returns_panel, window, refit_every, context)
    periods = getattr(context, "membership_periods", None)
    for i, start in enumerate(starts):
        history = returns_panel.iloc[start + 1 - window : start + 1]
        if periods is not None:
            history = history.loc[:, periods.iloc[start] > 0]
        values = at_window(history)
        if values is None:
            continue
        if periods is None:
            out.iloc[start] = values.reindex(out.columns)
        else:
            # Do not carry an estimate for a departed peer across a
            # reconstitution, including an unestimable new graph.
            stop = starts[i + 1] if i + 1 < len(starts) else n
            out.iloc[start:stop] = values.reindex(out.columns).to_numpy()
    return out.ffill() if periods is None else out


def _avg_correlation(
    returns_panel: pd.DataFrame,
    context: FeatureContext,
    window: int = 126,
    refit_every: int = 21,
) -> pd.DataFrame:
    return _rolling_network(
        returns_panel,
        window,
        refit_every,
        _avg_correlation_at,
        "network.avg_correlation",
        context,
    )


def _mst_degree(
    returns_panel: pd.DataFrame,
    context: FeatureContext,
    window: int = 126,
    refit_every: int = 21,
) -> pd.DataFrame:
    return _rolling_network(
        returns_panel,
        window,
        refit_every,
        _mst_degree_at,
        "network.mst_degree",
        context,
    )


register_feature(
    FeatureDefinition(
        id="network.avg_correlation",
        description="Entity's mean correlation to the rest of the universe "
        "over a trailing window, refit every `refit_every` bars on a grid fixed "
        "by the bar's date. Scale-free, "
        "unlike a PC1 loading: it says how much company a name keeps rather "
        "than how much variance it contributes.",
        fn=_avg_correlation,
        accepts_ragged=True,
        default_params={"window": 126, "refit_every": 21},
        temporal_support=TemporalSupport.PIT_SAFE,
        scope=FeatureScope.UNIVERSE,
        requires=["Close"],
        lookback=126,
    )
)
register_feature(
    FeatureDefinition(
        id="network.mst_degree",
        description="Entity's degree in the minimum spanning tree of the "
        "universe's correlation-distance matrix (Mantegna). Local topology, "
        "not a global factor: a hub is a name others route through, which a "
        "PC1 loading cannot express.",
        fn=_mst_degree,
        accepts_ragged=True,
        default_params={"window": 126, "refit_every": 21},
        temporal_support=TemporalSupport.PIT_SAFE,
        scope=FeatureScope.UNIVERSE,
        requires=["Close"],
        lookback=126,
    )
)

__all__ = ["MIN_ENTITIES", "MIN_WINDOW"]
