"""
Universe-scope PCA-derived factor features — wraps analysis.pca.pca_returns,
the same cross-sectional factor tool run_pca_analysis (agent/tools.py)
exposes as a standalone report, reused here as model features instead.
PCA needs the whole universe's return panel at once, not one symbol at a
time, which is why these declare scope=UNIVERSE (see features/base.py's
docstring) rather than fitting the entity-scope fn(ohlcv, ...) contract
every other feature in this package uses.

Both features share one rolling-refit design: refitting PCA on every
single bar would be wasted work for a value (a factor's own composition)
that doesn't move much day to day, so PCA is refit only every
`refit_every` bars over a trailing `window`-bar panel, and the fitted PC1
is held fixed until the next refit. The refit bars sit on the grid
`features.schedule` defines from each bar's own date, not on a count
from the frame's first bar: anchored on the first bar, a frame fetched
from a different start refit on different bars and fed the deployed
estimator a different variable under the same name (findings D17). Each refit calls pca_returns with
method="power_iteration" rather than the default full SVD -- since only
PC1 is ever needed here, power iteration is meaningfully cheaper (it
solves for just the requested component instead of every singular
triplet regardless of how many were asked for), and it agrees with SVD
for a real, factor-structured universe where PC1's eigenvalue is
well-separated from the rest.

That agreement is not automatic, and an earlier revision of this comment
claimed it came at "no accuracy cost" without qualification. Two ways it
can fail are handled inside pca_returns rather than here: a start vector
orthogonal to the dominant eigenvector returns the ZERO-eigenvalue
direction as PC1 (the uniform start hit this on a plain [1,-1] spread
universe -- explained variance 0.0001 against SVD's 0.9999), and
near-degenerate eigenvalues leave the corresponding eigenvectors
numerically underdetermined. pca_returns now uses a non-degenerate fixed
start and falls back to SVD when a residual check says the result did not
converge, so a bad refit degrades to the slower method instead of
silently producing a meaningless loading. See its `method` docstring:

  factors.pca_loading      — each entity's PC1 loading, forward-filled
                              between refits.
  factors.pca_factor_return — that date's realized return projected onto
                              the currently-held PC1 loadings (dot
                              product), so it updates every bar even
                              though the loadings themselves only change
                              at each refit.
"""

import numpy as np
import pandas as pd

from standard_quant_tools.analysis.pca import pca_returns as _pca_returns
from standard_quant_tools.error import ValidationError

from .base import FeatureContext, FeatureDefinition, FeatureScope, TemporalSupport
from .registry import register_feature
from .schedule import refit_mask


def _validate_window_params(window: int, refit_every: int, feature_id: str) -> None:
    """Both loop bounds below use `window`/`refit_every` as a `range()`
    step — an unvalidated refit_every=0 crashes with Python's cryptic
    `ValueError: range() arg 3 must not be zero` deep inside feature
    computation instead of a clear, attributable error; window<2 would
    let a single-observation slice reach pca_returns, which needs at
    least 2 observations to fit."""
    if window < 2:
        raise ValidationError(f"{feature_id}: window must be >= 2, got {window}")
    if refit_every < 1:
        raise ValidationError(
            f"{feature_id}: refit_every must be >= 1, got {refit_every}"
        )


def _pca_refits(
    panel: pd.DataFrame, context: FeatureContext, window: int, refit_every: int
):
    """Yield a loading vector and the exact interval for which it is held."""
    mask = refit_mask(
        panel.index, window, refit_every, getattr(context, "interval", None)
    )
    starts = np.flatnonzero(mask)
    for i, start in enumerate(starts):
        stop = starts[i + 1] if i + 1 < len(starts) else len(panel)
        history = panel.iloc[start + 1 - window : start + 1]
        result = _pca_returns(history, n_components=1, method="power_iteration")
        yield start, stop, result["loadings"]["PC1"].to_numpy()


def _pca_loading(
    returns_panel: pd.DataFrame,
    context: FeatureContext,
    window: int = 252,
    refit_every: int = 21,
) -> pd.DataFrame:
    _validate_window_params(window, refit_every, "factors.pca_loading")
    out = np.full(returns_panel.shape, np.nan)
    for start, _, loadings in _pca_refits(returns_panel, context, window, refit_every):
        out[start] = loadings
    return pd.DataFrame(
        out, index=returns_panel.index, columns=returns_panel.columns, copy=False
    ).ffill()


def _pca_factor_return(
    returns_panel: pd.DataFrame,
    context: FeatureContext,
    window: int = 252,
    refit_every: int = 21,
) -> pd.DataFrame:
    _validate_window_params(window, refit_every, "factors.pca_factor_return")
    panel = returns_panel.to_numpy()
    values = np.full(len(panel), np.nan)
    for start, stop, loadings in _pca_refits(
        returns_panel, context, window, refit_every
    ):
        # One dot per row retains the original reduction order, including
        # when the panel is truncated mid-block. Avoid a Series per bar.
        for i in range(start, stop):
            values[i] = panel[i] @ loadings
    return pd.DataFrame(
        np.broadcast_to(values[:, None], returns_panel.shape),
        index=returns_panel.index,
        columns=returns_panel.columns,
        copy=True,
    )


register_feature(
    FeatureDefinition(
        id="factors.pca_loading",
        description="Entity's loading on PC1 of the universe return panel, "
        "refit every `refit_every` bars on a grid fixed by the bar's date "
        "(so a value does not depend on where the frame starts) and "
        "forward-filled between refits.",
        fn=_pca_loading,
        default_params={"window": 252, "refit_every": 21},
        temporal_support=TemporalSupport.PIT_SAFE,
        scope=FeatureScope.UNIVERSE,
        requires=["Close"],
        lookback=252,
    )
)
register_feature(
    FeatureDefinition(
        id="factors.pca_factor_return",
        description="That date's realized universe return projected onto the "
        "currently-held PC1 loadings — a shared macro factor (same value for "
        "every entity that date).",
        fn=_pca_factor_return,
        default_params={"window": 252, "refit_every": 21},
        temporal_support=TemporalSupport.PIT_SAFE,
        scope=FeatureScope.UNIVERSE,
        requires=["Close"],
        lookback=252,
    )
)
