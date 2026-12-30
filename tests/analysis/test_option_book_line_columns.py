"""
The option book's per-line dollar greeks are computed a column at a time
and its scenario sums from per-shock lists. Both must be the bits of the
per-line arithmetic and the exactly rounded sums of those lines.

The reference below is written line by line, the way the book's numbers
are defined: each line's greek times its spot and size, and each
underlying's scenario P&L the `math.fsum` of its lines' P&L and the
underlying position's.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from standard_quant_tools.analysis.option_book import aggregate_option_book
from standard_quant_tools.analysis.options_batch import black_scholes_greeks_batch


def _book(seed: int, n_lines: int):
    rng = np.random.default_rng(seed)
    spots = {"AAA": 101.25, "BBB": 7.5, "CCC": 2350.0, "DDD": 55.0}
    lines = []
    for _ in range(n_lines):
        u = str(rng.choice(["AAA", "BBB", "CCC"]))
        lines.append(
            dict(
                underlying=u,
                option_type=str(rng.choice(["call", "put"])),
                strike=float(spots[u] * rng.uniform(0.6, 1.5)),
                time_to_expiry=float(rng.uniform(2 / 365, 2.5)),
                volatility=float(rng.uniform(0.05, 0.9)),
                quantity=float(rng.choice([-7, -1, 1, 2.5, 40])),
                multiplier=float(rng.choice([1, 10, 100])),
            )
        )
    return lines, spots


@pytest.mark.parametrize("seed,n_lines", [(1, 1), (2, 37), (3, 400)])
def test_lines_and_scenarios_are_the_per_line_arithmetic(seed, n_lines):
    lines, spots = _book(seed, n_lines)
    rates = {"AAA": 0.04, "BBB": -0.005, "CCC": 0.07}
    units = {"AAA": -300.0, "DDD": 1000.0}
    shocks = [-0.3, -0.05, 0.0, 0.02, 0.25]
    out = aggregate_option_book(
        lines,
        spots,
        rates,
        underlying_units=units,
        dividend_yields={"CCC": 0.015},
        spot_shocks=shocks,
    )
    S = np.array([spots[x["underlying"]] for x in lines])
    K = np.array([x["strike"] for x in lines])
    T = np.array([x["time_to_expiry"] for x in lines])
    V = np.array([x["volatility"] for x in lines])
    R = np.array([rates[x["underlying"]] for x in lines])
    Q = np.array([0.015 if x["underlying"] == "CCC" else 0.0 for x in lines])
    C = np.array([x["option_type"] == "call" for x in lines])
    g = black_scholes_greeks_batch(
        spot=S,
        strike=K,
        time_to_expiry=T,
        volatility=V,
        risk_free_rate=R,
        dividend_yield=Q,
        is_call=C,
        greeks=("price", "delta", "gamma", "vega", "theta", "rho"),
    )
    for i, (x, row) in enumerate(zip(lines, out["lines"])):
        n = x["quantity"] * x["multiplier"]
        want = {
            "price": float(g["price"][i]),
            "delta_units": float(g["delta"][i] * n),
            "dollar_delta": float(g["delta"][i] * S[i] * n),
            "dollar_gamma": float(g["gamma"][i] * S[i] * S[i] / 100.0 * n),
            "dollar_vega": float(g["vega"][i] * n),
            "dollar_theta": float(g["theta"][i] * n),
            "dollar_rho": float(g["rho"][i] * n),
            "market_value": float(g["price"][i] * n),
        }
        for key, value in want.items():
            assert type(row[key]) is float
            assert row[key].hex() == value.hex(), (i, key)
        assert list(row)[: len(x)] == list(x)

    shock = np.array(shocks)
    for entry in out["by_underlying"]:
        u = entry["underlying"]
        idx = [i for i, x in enumerate(lines) if x["underlying"] == u]
        spot = spots[u]
        held = units.get(u, 0.0)
        stock = held * (spot * (1.0 + shock) - spot)
        revalued = black_scholes_greeks_batch(
            spot=S[idx, None] * (1.0 + shock[None, :]),
            strike=K[idx, None],
            time_to_expiry=T[idx, None],
            volatility=V[idx, None],
            risk_free_rate=R[idx, None],
            dividend_yield=Q[idx, None],
            is_call=C[idx, None],
            greeks=("price",),
        )["price"]
        size = np.array([lines[i]["quantity"] * lines[i]["multiplier"] for i in idx])
        full = (revalued - g["price"][idx, None]) * size[:, None]
        for j, scenario in enumerate(entry["scenarios"]):
            want = math.fsum([float(v) for v in full[:, j]] + [float(stock[j])])
            assert scenario["full_pnl"].hex() == want.hex(), (u, j)
    assert [e["underlying"] for e in out["by_underlying"]][-1] == "DDD"
    assert out["by_underlying"][-1]["n_options"] == 0
