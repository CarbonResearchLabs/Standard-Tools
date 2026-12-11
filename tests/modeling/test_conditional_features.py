"""
Features a fitted model generates, read only from what was known at t.

Planted answers: a GARCH(1,1) path whose true conditional volatility is
known, which risk.garch_volatility must track; a two-regime series whose
true state is known, which risk.hmm_stress_probability must separate. And
the property both exist under: a value at t is a function of the bars at
or before t, so appending bars after t, or starting the frame earlier,
leaves it bit-identical. A filter that read smoothed probabilities -- the
state at t revised by returns after it -- fails the first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.analysis.hmm import (
    filter_states,
    fit_gaussian_hmm,
    stationary_distribution,
)
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.features import get_feature
from standard_quant_tools.modeling.features.base import FeatureContext

N = 1400
WINDOW, REFIT = 252, 21


def _bars(returns: np.ndarray) -> pd.DataFrame:
    close = 100.0 * np.exp(np.cumsum(returns))
    index = pd.bdate_range("2015-01-01", periods=len(returns))
    return pd.DataFrame({"Close": close}, index=index)


#: The benchmark every frame is measured against: one path, so a frame cut
#: short or started late reads the same benchmark returns as the whole.
MARKET = np.random.default_rng(99).normal(0.0, 0.01, N)
BENCHMARK = pd.Series(
    100.0 * np.exp(np.cumsum(MARKET)), index=pd.bdate_range("2015-01-01", periods=N)
)


def _beta_path(seed=0, n=N):
    """Returns whose beta on MARKET steps from 0.5 to 1.5 halfway."""
    rng = np.random.default_rng(seed)
    beta = np.where(np.arange(n) < n // 2, 0.5, 1.5)
    return beta * MARKET[:n] + rng.normal(0.0, 0.01, n), beta


def _garch_path(seed=0, n=N, omega=2e-6, alpha=0.1, beta=0.85):
    rng = np.random.default_rng(seed)
    returns, sigma = np.zeros(n), np.zeros(n)
    variance = omega / (1 - alpha - beta)
    for t in range(n):
        sigma[t] = np.sqrt(variance)
        returns[t] = rng.normal() * sigma[t]
        variance = omega + alpha * returns[t] ** 2 + beta * variance
    return returns, sigma


def _regime_path(seed=0, n=N):
    rng = np.random.default_rng(seed)
    stay = np.array([0.98, 0.95])
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        state[t] = (
            state[t - 1] if rng.random() < stay[state[t - 1]] else 1 - state[t - 1]
        )
    return rng.normal(0.0, np.array([0.007, 0.025])[state]), state


def _compute(feature_id, frame, **params):
    definition = get_feature(feature_id)
    resolved = {
        **definition.default_params,
        "window": WINDOW,
        "refit_every": REFIT,
        **params,
    }
    context = FeatureContext(interval="1d", benchmark_close=BENCHMARK)
    return definition.fn(frame, context, **resolved)


class TestGarchVolatility:
    def test_it_tracks_the_true_conditional_volatility(self):
        returns, sigma = _garch_path()
        frame = _bars(returns)
        value = _compute("risk.garch_volatility", frame)
        # The forecast at t is for bar t+1, whose true sigma is sigma[t+1].
        truth = pd.Series(sigma * np.sqrt(252), index=frame.index).shift(-1)
        both = pd.concat([value, truth], axis=1).dropna()
        assert len(both) > 500
        assert both.corr().iloc[0, 1] > 0.8

    def test_a_longer_horizon_moves_toward_the_long_run_level(self):
        returns, _ = _garch_path(seed=3)
        frame = _bars(returns)
        one = _compute("risk.garch_volatility", frame, horizon=1).dropna()
        far = _compute("risk.garch_volatility", frame, horizon=63).dropna()
        assert far.std() < one.std()


class TestHmmStressProbability:
    def test_it_separates_the_true_states(self):
        from sklearn.metrics import roc_auc_score

        returns, state = _regime_path()
        frame = _bars(returns)
        value = _compute("risk.hmm_stress_probability", frame)
        known = value.notna().to_numpy()
        assert known.sum() > 500
        assert roc_auc_score(state[known], value.to_numpy()[known]) > 0.9

    def test_it_is_a_probability(self):
        returns, _ = _regime_path(seed=4)
        value = _compute("risk.hmm_stress_probability", _bars(returns)).dropna()
        assert ((value >= 0) & (value <= 1)).all()


class TestKalmanBeta:
    def test_it_settles_on_each_regime_s_beta(self):
        returns, beta = _beta_path()
        value = _compute("risk.kalman_beta", _bars(returns))
        half = N // 2
        assert abs(value.iloc[half - 300 : half].mean() - 0.5) < 0.1
        assert abs(value.iloc[-300:].mean() - 1.5) < 0.1

    def test_it_is_steadier_than_a_rolling_regression(self):
        from standard_quant_tools.analysis.regression import rolling_beta

        returns, _ = _beta_path(seed=2)
        frame = _bars(returns)
        value = _compute("risk.kalman_beta", frame).iloc[-300:]
        rolling = rolling_beta(
            frame["Close"].pct_change().dropna(),
            BENCHMARK.pct_change().dropna(),
            window=60,
        )["Rolling_Beta"].reindex(frame.index)
        assert value.std() < rolling.iloc[-300:].std()

    def test_without_a_benchmark_it_is_refused(self):
        returns, _ = _beta_path()
        definition = get_feature("risk.kalman_beta")
        with pytest.raises(ValidationError, match="benchmark"):
            definition.fn(_bars(returns), FeatureContext(interval="1d"))


@pytest.mark.parametrize(
    "feature_id,path",
    [
        ("risk.garch_volatility", _garch_path),
        ("risk.hmm_stress_probability", _regime_path),
        ("risk.kalman_beta", _beta_path),
    ],
)
class TestOnlyThePastIsRead:
    def test_appending_bars_after_t_changes_nothing_at_or_before_it(
        self, feature_id, path
    ):
        returns, _ = path(seed=7)
        full = _compute(feature_id, _bars(returns))
        cut = 900
        short = _compute(feature_id, _bars(returns).iloc[:cut])
        np.testing.assert_array_equal(full.iloc[:cut].to_numpy(), short.to_numpy())

    def test_starting_the_frame_later_changes_nothing_it_can_compute(
        self, feature_id, path
    ):
        returns, _ = path(seed=8)
        frame = _bars(returns)
        full = _compute(feature_id, frame)
        later = _compute(feature_id, frame.iloc[137:])
        both = later.notna()
        assert both.sum() > 300
        np.testing.assert_array_equal(
            full.loc[later.index][both].to_numpy(), later[both].to_numpy()
        )


class TestTheHmm:
    def test_states_are_ordered_calm_first(self):
        returns, _ = _regime_path(seed=2)
        fit = fit_gaussian_hmm(returns)
        assert fit["variances"][0] < fit["variances"][1]
        np.testing.assert_allclose(np.sqrt(fit["variances"]), [0.007, 0.025], rtol=0.1)

    def test_the_filter_carries_forward_in_batches(self):
        returns, _ = _regime_path(seed=2)
        fit = fit_gaussian_hmm(returns)
        whole, _ = filter_states(returns, fit)
        first, prior = filter_states(returns[:500], fit)
        rest, _ = filter_states(returns[500:], fit, prior=prior)
        np.testing.assert_allclose(np.vstack([first, rest]), whole)

    def test_the_stationary_distribution_is_fixed_by_the_chain(self):
        trans = np.array([[0.9, 0.1], [0.3, 0.7]])
        pi = stationary_distribution(trans)
        np.testing.assert_allclose(pi @ trans, pi)
        np.testing.assert_allclose(pi, [0.75, 0.25])

    def test_too_short_a_series_is_refused(self):
        with pytest.raises(ValidationError, match="at least"):
            fit_gaussian_hmm(np.random.default_rng(0).normal(size=50))

    def test_too_short_a_window_is_refused(self):
        returns, _ = _regime_path()
        with pytest.raises(ValidationError, match="window must be at least"):
            _compute("risk.hmm_stress_probability", _bars(returns), window=60)
