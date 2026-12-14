"""
run_futures_hedge_backtest reads the book, the future and the betas as
plain floats once instead of through `.iloc` on every bar. The contracts
held and the residual of the hedge held must be what the per-bar `.iloc`
loops gave.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.backtest.futures_hedge_backtest import (
    _rehedge_dates,
    run_futures_hedge_backtest,
)
from standard_quant_tools.delta_one.hedging import futures_hedge


def _reference(pv, fp, multiplier, betas, rehedge, band, allow_fractional):
    """The three per-bar loops, reading each bar through `.iloc`."""
    book = pd.Series(dict(pv), dtype=float).sort_index()
    futures = pd.Series(dict(fp), dtype=float).sort_index()
    index = book.index.intersection(futures.index)
    book, futures = book.loc[index], futures.loc[index]
    exact, residual_fraction = [], []
    for i in range(len(index)):
        sized = futures_hedge(
            portfolio_value=float(book.iloc[i]),
            portfolio_beta=float(betas[i]),
            future_price=float(futures.iloc[i]),
            multiplier=multiplier,
            future_beta=1.0,
        )
        exact.append(float(sized["contracts_exact"]))
        residual_fraction.append(
            float(sized["residual_dollar_beta"]) / float(book.iloc[i])
            if book.iloc[i]
            else 0.0
        )
    if rehedge == "drift":
        flags = np.zeros(len(index), dtype=bool)
        current = 0.0
        for i in range(len(index)):
            value = float(book.iloc[i])
            dollar_beta = value * float(betas[i])
            residual = dollar_beta + current * float(futures.iloc[i]) * multiplier
            fraction = residual / value if value else 0.0
            if i == 0 or abs(fraction) > band:
                flags[i] = True
                current = exact[i] if allow_fractional else float(round(exact[i]))
    else:
        flags = _rehedge_dates(index, rehedge, residual_fraction, band)
    held, current = [], 0.0
    for i in range(len(index)):
        if flags[i]:
            current = exact[i] if allow_fractional else float(round(exact[i]))
        held.append(current)
    held_residual = [
        (
            float(book.iloc[i]) * float(betas[i])
            + held[i] * float(futures.iloc[i]) * multiplier
        )
        / float(book.iloc[i])
        for i in range(len(index))
    ]
    return index, held, held_residual, int(flags.sum())


@pytest.mark.parametrize("rehedge", ["drift", "monthly", "weekly", "daily"])
@pytest.mark.parametrize("allow_fractional", [False, True])
def test_held_contracts_and_residuals_equal_the_iloc_loops(rehedge, allow_fractional):
    rng = np.random.default_rng(17)
    n = 300
    index = pd.bdate_range("2019-01-02", periods=n)
    future = 4000 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, n)))
    book = 3e6 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, n)))
    betas = list(rng.uniform(0.7, 1.4, n))
    pv, fp = dict(zip(index, book)), dict(zip(index, future))
    got = run_futures_hedge_backtest(
        portfolio_values=pv,
        future_prices=fp,
        multiplier=50.0,
        portfolio_beta=betas,
        rehedge=rehedge,
        drift_band=0.03,
        allow_fractional=allow_fractional,
    )
    idx, held, residual, n_rehedges = _reference(
        pv, fp, 50.0, betas, rehedge, 0.03, allow_fractional
    )
    assert got["contracts_held"] == {str(k): v for k, v in zip(idx, held)}
    assert got["n_rehedges"] == n_rehedges
    assert got["held_residual_fraction_max"] == float(np.max(np.abs(residual)))
    assert got["held_residual_fraction_mean"] == float(np.mean(np.abs(residual)))
