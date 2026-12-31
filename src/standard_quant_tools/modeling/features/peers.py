"""Cross-sectional and trailing graph features on aligned or dense returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from .base import FeatureContext, FeatureDefinition, FeatureScope, TemporalSupport
from .network import MIN_WINDOW, _pairwise_correlation, _validate, network_refits
from .registry import register_feature


def _broadcast(values: pd.Series, returns: pd.DataFrame) -> pd.DataFrame:
    repeated = np.broadcast_to(values.to_numpy()[:, None], returns.shape)
    return pd.DataFrame(repeated, index=returns.index, columns=returns.columns).where(
        returns.notna()
    )


def advance_fraction(
    returns: pd.DataFrame, context: FeatureContext, min_peers: int = 1
) -> pd.DataFrame:
    count = returns.count(axis=1)
    fraction = returns.gt(0).sum(axis=1) / count.where(count > min_peers)
    return _broadcast(fraction, returns)


def return_dispersion(
    returns: pd.DataFrame, context: FeatureContext, min_peers: int = 1
) -> pd.DataFrame:
    valid = returns.count(axis=1) > min_peers
    return _broadcast(returns.std(axis=1, ddof=1).where(valid), returns)


def _others(returns: pd.DataFrame, min_peers: int) -> pd.DataFrame:
    count = returns.count(axis=1) - 1
    total = returns.sum(axis=1)
    # Subtracting the focal column also makes its result missing when the
    # entity itself has no observed return, regardless of peer coverage.
    return returns.rsub(total, axis=0).div(count.where(count >= min_peers), axis=0)


def excess_return(
    returns: pd.DataFrame, context: FeatureContext, min_peers: int = 1
) -> pd.DataFrame:
    return returns - _others(returns, min_peers)


def momentum(
    returns: pd.DataFrame,
    context: FeatureContext,
    lookback: int = 20,
    min_peers: int = 1,
) -> pd.DataFrame:
    peers = _others(returns, min_peers)
    return np.expm1(np.log1p(peers.where(peers > -1)).rolling(lookback).sum())


def _graph(
    returns: pd.DataFrame,
    context: FeatureContext,
    window: int,
    refit_every: int,
    neighbors: int | None,
) -> pd.DataFrame:
    """Fit through t-1 and apply the same graph until the next refit.

    Masking missing edges and renormalizing observed neighbor weights keeps
    unobserved returns out of both the numerator and denominator.
    """
    _validate(window, refit_every, "network")
    if neighbors is not None and neighbors < 1:
        raise ValidationError("network.neighbor_return requires neighbors >= 1.")
    # Canonical tie-breaking makes the graph invariant to input column order.
    panel = returns.sort_index(axis=1)
    raw = panel.to_numpy(dtype=float, na_value=np.nan)
    n = len(raw)
    out = np.full_like(raw, np.nan)
    starts = network_refits(panel, window + 1, refit_every, context)
    periods = getattr(context, "membership_periods", None)
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else n
        history = panel.iloc[start - window : start]
        if periods is not None:
            active = periods.iloc[start].reindex(panel.columns) > 0
            history = history.loc[:, active]
        if history.shape[1] < 2:
            continue
        positions = panel.columns.get_indexer(history.columns)
        corr = _pairwise_correlation(history, MIN_WINDOW)
        np.fill_diagonal(corr, np.nan)
        finite = np.isfinite(corr)
        if neighbors is None:
            count = finite.sum(axis=1)
            weight = np.where(finite, np.abs(corr), 0).sum(axis=1)
            out[start:end, positions] = weight / np.where(count, count, np.nan)
            continue
        strength = np.where(finite, np.abs(corr), -1.0)
        nearest = np.argsort(-strength, axis=1, kind="stable")[:, :neighbors]
        weights = np.take_along_axis(corr, nearest, axis=1)
        weights = np.where(np.isfinite(weights), weights, 0.0)
        # Bound the temporary time x entity x neighbor arrays even if a
        # caller requests the whole universe and a long refit interval.
        indices = positions[nearest]
        chunk = max(1, 1_000_000 // indices.size)
        for lo in range(start, end, chunk):
            hi = min(lo + chunk, end)
            values = raw[lo:hi, indices]
            seen = np.isfinite(values)
            numerator = (np.where(seen, values, 0.0) * weights).sum(axis=2)
            denominator = (seen * np.abs(weights)).sum(axis=2)
            out[lo:hi, positions] = numerator / np.where(
                denominator > 0, denominator, np.nan
            )
    out[~np.isfinite(raw)] = np.nan
    return pd.DataFrame(out, index=panel.index, columns=panel.columns).reindex(
        columns=returns.columns
    )


def weighted_degree(
    returns: pd.DataFrame,
    context: FeatureContext,
    window: int = 60,
    refit_every: int = 5,
) -> pd.DataFrame:
    return _graph(returns, context, window, refit_every, None)


def neighbor_return(
    returns: pd.DataFrame,
    context: FeatureContext,
    window: int = 60,
    refit_every: int = 5,
    neighbors: int = 5,
) -> pd.DataFrame:
    return _graph(returns, context, window, refit_every, neighbors)


for _id, _fn, _params, _bars, _description in (
    (
        "breadth.advance_fraction",
        advance_fraction,
        {"min_peers": 1},
        1,
        "Fraction of observed returns strictly above zero, including the focal name.",
    ),
    (
        "breadth.return_dispersion",
        return_dispersion,
        {"min_peers": 1},
        1,
        "Sample standard deviation of observed one-bar returns across eligible names.",
    ),
    (
        "peers.excess_return",
        excess_return,
        {"min_peers": 1},
        1,
        "One-bar return minus the equal-weight return of all other observed names.",
    ),
    (
        "peers.momentum",
        momentum,
        {"lookback": 20, "min_peers": 1},
        20,
        "Compounded return of a rebalanced equal-weight basket excluding the focal name.",
    ),
    (
        "network.weighted_degree",
        weighted_degree,
        {"window": 60, "refit_every": 5},
        61,
        "Mean absolute correlation to observable neighbors over a trailing window ending on the previous bar.",
    ),
    (
        "network.neighbor_return",
        neighbor_return,
        {"window": 60, "refit_every": 5, "neighbors": 5},
        61,
        "Return of the strongest absolute-correlation neighbors weighted by signed correlation, normalized by absolute weight. Edges use past bars only.",
    ),
):
    register_feature(
        FeatureDefinition(
            id=_id,
            description=_description,
            fn=_fn,
            default_params=_params,
            temporal_support=TemporalSupport.PIT_SAFE,
            scope=FeatureScope.UNIVERSE,
            accepts_ragged=True,
            requires=["Close"],
            lookback=_bars,
        )
    )
