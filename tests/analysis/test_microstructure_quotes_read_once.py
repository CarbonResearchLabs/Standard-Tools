"""
Signing, the effective spread, the summary and Kyle's lambda from a tape
read the quotes once, and sort a zone-aware tape by its own stamps.

The answers are pinned against what the separate calls give: the summary's
effective-spread numbers against `effective_spread`, and a zone-aware tape
against the same instants without a zone. Ties keep their arrival order
either way, so a tape that repeats stamps is signed the same whichever way
its stamps are written.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.analysis import microstructure
from standard_quant_tools.analysis.microstructure import (
    effective_spread,
    microstructure_summary,
    sign_trades,
    signs_positional,
)
from standard_quant_tools.analysis.microstructure_estimators import kyle_lambda


def _tape(n=3000, seed=11, tz="UTC"):
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2026-03-02 14:30")
    step = np.where(rng.random(n) < 0.35, 0, rng.integers(1, 2000, n))
    step[0] = 0
    stamps = base + pd.to_timedelta(np.cumsum(step), unit="ms")
    mid = 100.0 + np.cumsum(rng.normal(0.0, 0.005, n))
    side = rng.choice([-1.0, 1.0], n)
    price = np.round(mid + 0.01 * side, 2)
    at_mid = rng.random(n) < 0.1
    price[at_mid] = np.round(mid[at_mid], 2)
    trades = pd.DataFrame(
        {"price": price, "size": rng.integers(1, 30, n) * 100.0},
        index=pd.DatetimeIndex(stamps),
    )
    q_stamps = stamps[::2] - pd.Timedelta(milliseconds=1)
    q_mid = mid[::2]
    quotes = pd.DataFrame(
        {
            "bid_price": np.round(q_mid - 0.01, 2),
            "ask_price": np.round(q_mid + 0.01, 2),
            "bid_size": rng.integers(1, 9, q_mid.size) * 100.0,
            "ask_size": rng.integers(1, 9, q_mid.size) * 100.0,
        },
        index=pd.DatetimeIndex(q_stamps),
    )
    if tz is not None:
        trades = trades.tz_localize(tz)
        quotes = quotes.tz_localize(tz)
    return trades, quotes


def _bits(a):
    return np.asarray(a, dtype=float).tobytes()


@pytest.mark.parametrize("with_quotes", [True, False])
def test_a_zone_aware_tape_is_signed_as_its_naive_instants(with_quotes):
    trades, quotes = _tape()
    naive_trades = trades.tz_convert(None)
    naive_quotes = quotes.tz_convert(None)
    aware = signs_positional(trades, quotes if with_quotes else None)
    naive = signs_positional(naive_trades, naive_quotes if with_quotes else None)
    assert _bits(aware) == _bits(naive)
    # Two pulls concatenated the wrong way round, cut between two stamps so
    # every group of prints sharing one keeps its order.
    stamps = trades.index
    cut = next(
        i for i in range(len(trades) // 2, len(trades)) if stamps[i] != stamps[i - 1]
    )
    order = np.r_[np.arange(cut, len(trades)), np.arange(cut)]
    swapped = signs_positional(trades.iloc[order], quotes if with_quotes else None)
    assert _bits(swapped) == _bits(aware[order])


def test_the_summary_reports_the_effective_spread_call():
    trades, quotes = _tape()
    horizon = pd.Timedelta(seconds=2)
    summary = microstructure_summary(trades, quotes, horizon)
    per_trade = effective_spread(trades, quotes, horizon)
    weights = per_trade["size"].to_numpy()
    assert summary["n_signed"] == len(per_trade)
    assert summary["effective_spread_bps_mean"] == float(
        per_trade["effective_spread_bps"].mean()
    )
    usable = per_trade["realized_spread_bps"].notna().to_numpy() & (weights > 0)
    assert summary["realized_spread_bps_size_weighted"] == float(
        np.average(
            per_trade["realized_spread_bps"].to_numpy()[usable],
            weights=weights[usable],
        )
    )
    signs = sign_trades(trades, quotes)
    assert int((signs != 0).sum()) >= len(per_trade)


@pytest.mark.parametrize(
    "call,expected",
    [
        (lambda t, q: effective_spread(t, q, pd.Timedelta(seconds=2)), 1),
        (lambda t, q: microstructure_summary(t, q, pd.Timedelta(seconds=2)), 1),
        (lambda t, q: signs_positional(t, q), 1),
        (lambda t, q: kyle_lambda(trades=t, quotes=q, freq="1min"), 1),
    ],
    ids=["effective_spread", "summary", "signs", "kyle_lambda"],
)
def test_the_quotes_are_read_once(monkeypatch, call, expected):
    trades, quotes = _tape()
    real = microstructure.quoted_spread
    calls = []

    def counted(frame):
        calls.append(len(frame))
        return real(frame)

    monkeypatch.setattr(microstructure, "quoted_spread", counted)
    call(trades, quotes)
    assert len(calls) == expected
