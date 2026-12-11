"""
Features a fitted model generates: a GARCH volatility forecast and an HMM's
probability of the stressed regime.

Both refit on the grid `features.schedule` fixes by each bar's DATE, over
the trailing `window` bars, and between refits carry their state forward
one bar at a time with the parameters held. So the value at t is a function
of the bars at or before t alone: appending bars after t, or starting the
frame earlier, leaves it bit-identical -- what the point-in-time gate
requires and what their tests pin.

  risk.garch_volatility        analysis.garch's GarchFilter -- the same
                               filter the rolling VaR forecast steps --
                               refitted on the date grid over the window's
                               log returns; the value at t is the annualized
                               volatility forecast for the next `horizon`
                               bars, the one-step variance carried toward the
                               long-run level and averaged.
  risk.hmm_stress_probability  A two-state Gaussian HMM (analysis.hmm) fitted
                               by Baum-Welch on the window's log returns; the
                               value at t is the FILTERED probability that t
                               is in the higher-variance state, given the
                               returns through t -- never the smoothed one,
                               which reads returns after t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from standard_quant_tools.analysis.garch import GarchFilter
from standard_quant_tools.analysis.hmm import MIN_OBS as HMM_MIN_OBS
from standard_quant_tools.analysis.hmm import filter_states, fit_gaussian_hmm
from standard_quant_tools.error import ValidationError

from .base import FeatureContext, FeatureDefinition, FeatureScope, TemporalSupport
from .registry import register_feature
from .risk import _annualization
from .schedule import refit_mask

#: Fewest returns either model is fitted on. GARCH refuses under 100; the
#: HMM's transition matrix needs as many to see a handful of switches.
_MIN_WINDOW = max(100, HMM_MIN_OBS)


def _check(window: int, refit_every: int, feature_id: str) -> None:
    if window < _MIN_WINDOW:
        raise ValidationError(
            f"{feature_id}: window must be at least {_MIN_WINDOW} bars, "
            f"got {window}: neither model can be fitted on fewer."
        )
    if refit_every < 1:
        raise ValidationError(
            f"{feature_id}: refit_every must be >= 1, got {refit_every}"
        )


def _log_returns(ohlcv: pd.DataFrame) -> pd.Series:
    return np.log(ohlcv["Close"].astype(float)).diff()


def _garch_volatility(
    ohlcv: pd.DataFrame,
    context: FeatureContext,
    window: int = 504,
    refit_every: int = 21,
    horizon: int = 1,
) -> pd.Series:
    _check(window, refit_every, "risk.garch_volatility")
    if horizon < 1:
        raise ValidationError(
            f"risk.garch_volatility: horizon must be >= 1, got {horizon}"
        )
    per_year = _annualization(context, "risk.garch_volatility")
    values = _log_returns(ohlcv).to_numpy()
    out = np.full(len(values), np.nan)
    refit = refit_mask(ohlcv.index, window + 1, refit_every)
    garch = GarchFilter()
    for t in range(len(values)):
        # Nothing before the grid's first refit: fitting on the frame's
        # first full window would make the value depend on where it starts.
        if garch.fit is None and not refit[t]:
            continue
        block = values[t + 1 - window : t + 1]
        if not np.all(np.isfinite(block)):
            continue
        _, sigma = garch.step(block, refit=bool(refit[t]))
        # The one-step variance, carried `horizon` steps toward the long-run
        # level at the fit's persistence and averaged.
        fit = garch.fit
        persistence = fit["alpha"] + fit["beta"]
        long_run = fit["omega"] / (1.0 - persistence)
        path = long_run + persistence ** np.arange(horizon) * (sigma**2 - long_run)
        out[t] = float(np.sqrt(path.mean() * per_year))
    return pd.Series(out, index=ohlcv.index)


def _hmm_stress_probability(
    ohlcv: pd.DataFrame,
    context: FeatureContext,
    window: int = 504,
    refit_every: int = 21,
) -> pd.Series:
    _check(window, refit_every, "risk.hmm_stress_probability")
    values = _log_returns(ohlcv).to_numpy()
    out = np.full(len(values), np.nan)
    refit = refit_mask(ohlcv.index, window + 1, refit_every)
    fit = None
    prior = None
    for t in range(len(values)):
        if refit[t]:
            block = values[t + 1 - window : t + 1]
            if np.all(np.isfinite(block)):
                fit = fit_gaussian_hmm(block)
                # Filtered through the window from the stationary start:
                # the state at t as the new parameters read the bars up to
                # it, and nothing after.
                alpha, prior = filter_states(block, fit)
                out[t] = alpha[-1, -1]
                continue
        if fit is None or not np.isfinite(values[t]):
            continue
        alpha, prior = filter_states(values[t : t + 1], fit, prior=prior)
        out[t] = alpha[-1, -1]
    return pd.Series(out, index=ohlcv.index)


register_feature(
    FeatureDefinition(
        id="risk.garch_volatility",
        description="GARCH(1,1) annualized volatility forecast for the next "
        "`horizon` bars, from parameters refit every `refit_every` bars on "
        "the trailing `window` log returns (a date-fixed grid) and the "
        "shocks since.",
        fn=_garch_volatility,
        default_params={"window": 504, "refit_every": 21, "horizon": 1},
        temporal_support=TemporalSupport.PIT_SAFE,
        scope=FeatureScope.ENTITY,
        requires=["Close"],
        lookback=505,
    )
)
register_feature(
    FeatureDefinition(
        id="risk.hmm_stress_probability",
        description="Filtered probability (returns through t only, never "
        "smoothed) that t is in the higher-variance state of a two-state "
        "Gaussian HMM refit every `refit_every` bars on the trailing "
        "`window` log returns (a date-fixed grid).",
        fn=_hmm_stress_probability,
        default_params={"window": 504, "refit_every": 21},
        temporal_support=TemporalSupport.PIT_SAFE,
        scope=FeatureScope.ENTITY,
        requires=["Close"],
        lookback=505,
    )
)
