"""
block_bootstrap_ci with sharpe_ratio reduces its resamples in chunks. The
draws, every resampled Sharpe and so the interval must be the per-draw
loop's, bit for bit, from the same seed.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools._resampling import (
    block_indices,
    circular_block_indices,
    circular_block_scale,
)
from standard_quant_tools.backtest import robustness
from standard_quant_tools.backtest.robustness import block_bootstrap_ci
from standard_quant_tools.metrics.risk_metrics import sharpe_ratio


def _per_draw_reference(returns, metric_fn, n_iterations, block_size, seed, circular):
    """The interval as the loop over one Series per draw computes it."""
    n = len(returns)
    rng = np.random.default_rng(seed)
    values = returns.to_numpy(dtype=float)
    draw = circular_block_indices if circular else block_indices
    boot = np.empty(n_iterations)
    for i in range(n_iterations):
        boot[i] = metric_fn(pd.Series(values[draw(n, block_size, rng)]))
    scale = circular_block_scale(n, block_size) if circular else 1.0
    if scale != 1.0:
        centre = float(np.mean(boot))
        boot = centre + scale * (boot - centre)
    alpha = 1.0 - 0.95
    return (
        float(np.percentile(boot, 100.0 * alpha / 2.0)),
        float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0))),
        boot,
    )


@pytest.mark.parametrize(
    "n,block,iterations",
    [(5, 2, 50), (60, 20, 300), (504, 20, 400), (2500, 13, 250), (1500, 1500, 20)],
)
@pytest.mark.parametrize("circular", [True, False])
def test_interval_equals_the_per_draw_loop(n, block, iterations, circular):
    rng = np.random.default_rng(n + block)
    returns = pd.Series(
        rng.normal(0.0005, 0.01, n), index=pd.bdate_range("2012-01-02", periods=n)
    )
    got = block_bootstrap_ci(
        returns,
        sharpe_ratio,
        n_iterations=iterations,
        block_size=block,
        seed=42,
        circular=circular,
    )
    lower, upper, _ = _per_draw_reference(
        returns, sharpe_ratio, iterations, block, 42, circular
    )
    assert got["ci_lower"] == lower
    assert got["ci_upper"] == upper


def test_every_resampled_sharpe_equals_the_series_call(monkeypatch):
    # Chunks of a few draws, so the chunk seams are crossed too.
    monkeypatch.setattr(robustness, "_BOOTSTRAP_CHUNK_VALUES", 700)
    rng = np.random.default_rng(3)
    values = rng.normal(0.0, 0.02, 300)
    _, _, want = _per_draw_reference(pd.Series(values), sharpe_ratio, 37, 7, 9, False)
    got = robustness._bootstrap_sharpes(values, 37, 7, False, np.random.default_rng(9))
    np.testing.assert_array_equal(got, want)


def test_a_flat_resample_is_nan_as_sharpe_ratio_gives_it():
    # Constant but for the first bar, which a moving 20-bar block reaches
    # only from a start at 0: most resamples are flat.
    values = np.full(400, 0.001)
    values[0] = 0.003
    returns = pd.Series(values)
    _, _, want = _per_draw_reference(returns, sharpe_ratio, 200, 20, 5, False)
    got = robustness._bootstrap_sharpes(
        values, 200, 20, False, np.random.default_rng(5)
    )
    assert np.isnan(want).any()
    np.testing.assert_array_equal(got, want)


def test_returns_with_a_gap_take_the_per_draw_loop():
    rng = np.random.default_rng(8)
    values = rng.normal(0.0004, 0.01, 400)
    values[100] = np.nan
    returns = pd.Series(values)
    got = block_bootstrap_ci(returns, sharpe_ratio, n_iterations=80, seed=2)
    lower, upper, _ = _per_draw_reference(returns, sharpe_ratio, 80, 20, 2, True)
    assert (got["ci_lower"], got["ci_upper"]) == (lower, upper)


def test_another_metric_is_called_per_draw():
    calls = []

    def mean_metric(series):
        calls.append(len(series))
        return float(series.mean())

    returns = pd.Series(np.random.default_rng(1).normal(0, 0.01, 100))
    block_bootstrap_ci(returns, mean_metric, n_iterations=30, block_size=10, seed=0)
    assert len(calls) == 31  # the point estimate and every draw


def test_a_fractional_block_size_is_refused_as_before():
    returns = pd.Series(np.random.default_rng(1).normal(0, 0.01, 100))
    with pytest.raises(Exception) as fast:
        block_bootstrap_ci(returns, sharpe_ratio, n_iterations=5, block_size=2.5)
    with pytest.raises(Exception) as loop:
        _per_draw_reference(returns, sharpe_ratio, 5, 2.5, None, True)
    assert type(fast.value) is type(loop.value)
    assert str(fast.value) == str(loop.value)
