"""
The trade reshuffle and the random-sign null score their paths a block of
rows at a time. Each path must keep the draw it had when paths were scored
one by one, and each statistic must equal the one-path arithmetic bit for
bit, at block boundaries too.
"""

import math

import numpy as np
import pytest

from standard_quant_tools.backtesting import trade_analysis as ta
from standard_quant_tools.metrics.risk_metrics import annualized_sharpe


def _reference_paths(trades, n_paths, seed, starting_equity):
    array = np.asarray(trades, dtype=float)
    array = array[np.isfinite(array)]
    rng = np.random.default_rng(seed)

    def stats(order):
        equity = starting_equity * np.concatenate([[1.0], np.cumprod(1.0 + order)])
        peak = np.maximum.accumulate(equity)
        drawdown = equity / peak - 1.0
        return float(drawdown.min()), float(equity[-1]), float((drawdown < 0).mean())

    observed = stats(array)
    rows = np.array([stats(rng.permutation(array)) for _ in range(n_paths)])
    return observed, rows


def _reference_random(trades, n_simulations, seed):
    array = np.asarray(trades, dtype=float)
    array = array[np.isfinite(array)]
    rng = np.random.default_rng(seed)
    magnitudes = np.abs(array)
    win_rate = float((array > 0).mean())
    simulated = np.empty(n_simulations)
    for i in range(n_simulations):
        signs = np.where(rng.random(array.size) < win_rate, 1.0, -1.0)
        simulated[i] = annualized_sharpe(rng.permutation(magnitudes) * signs)
    return simulated[np.isfinite(simulated)]


RNG = np.random.default_rng(5)
TRADES = {
    "normal": RNG.normal(0.002, 0.03, 120),
    "signed_zeros": np.r_[np.full(8, -0.0), RNG.normal(0, 0.01, 25)],
    "with_gaps": np.r_[np.nan, RNG.normal(0, 0.01, 30), np.inf],
    "deep_first_loss": np.r_[-0.4, np.full(24, 0.01)],
    "equal_sizes": np.tile([0.01, -0.01], 15),
}


@pytest.mark.parametrize("name", sorted(TRADES))
@pytest.mark.parametrize("block_values", [1 << 20, 64, 1])
def test_reshuffled_paths_equal_one_path_at_a_time(name, block_values, monkeypatch):
    monkeypatch.setattr(ta, "_BLOCK_VALUES", block_values)
    trades = TRADES[name]
    out = ta.monte_carlo_trade_paths(
        list(trades), n_paths=257, seed=3, starting_equity=2.5
    )
    observed, rows = _reference_paths(trades, 257, 3, 2.5)
    assert out["observed_max_drawdown"] == observed[0]
    assert out["observed_final_equity"] == observed[1]
    drawdowns = rows[:, 0]
    assert out["median_max_drawdown"] == float(np.median(drawdowns))
    assert out["p05_max_drawdown"] == float(np.percentile(drawdowns, 5))
    assert out["worst_max_drawdown"] == float(drawdowns.min())
    assert out["mean_fraction_underwater"] == float(rows[:, 2].mean())
    assert out["final_equity"] == float(rows[0, 1])
    assert out["observed_drawdown_percentile"] == float(
        (drawdowns > observed[0]).mean() * 100.0
    )


@pytest.mark.parametrize("name", ["normal", "signed_zeros", "with_gaps"])
@pytest.mark.parametrize("block_values", [1 << 20, 64, 1])
def test_random_sign_null_equals_one_draw_at_a_time(name, block_values, monkeypatch):
    monkeypatch.setattr(ta, "_BLOCK_VALUES", block_values)
    trades = TRADES[name]
    out = ta.compare_against_random(list(trades), n_simulations=301, seed=9)
    usable = _reference_random(trades, 301, 9)
    assert out["random_median"] == float(np.median(usable))
    assert out["random_p95"] == float(np.percentile(usable, 95))
    observed = annualized_sharpe(np.asarray(trades, dtype=float)[np.isfinite(trades)])
    assert out["p_value"] == float((usable >= observed).mean())


def test_a_flat_draw_scores_nan_as_annualized_sharpe_does():
    # Every trade the same size and every sign positive: each draw is a
    # constant row, which annualized_sharpe calls unmeasurable.
    trades = np.r_[np.full(30, 0.01), -0.01]
    draws = np.vstack([np.full(31, 0.01), np.r_[np.full(30, 0.01), -0.01]])
    bound = 2.0 * float(np.abs(draws).max()) * ta.DISPERSION_RTOL
    got = ta._column_sharpes(draws, bound, periods=1)
    assert math.isnan(got[0]) and math.isnan(annualized_sharpe(draws[0]))
    assert got[1] == annualized_sharpe(draws[1])
    assert ta.compare_against_random(list(trades), n_simulations=100)["n_trades"] == 31
