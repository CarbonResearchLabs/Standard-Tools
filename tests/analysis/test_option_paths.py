"""Known prices, individual fixing paths and cross-payoff identities."""

import json
import math

import numpy as np
import pytest

from standard_quant_tools.agent.runtimes import resolve
from standard_quant_tools.analysis import black_scholes_price, option_paths
from standard_quant_tools.error import ValidationError


def price(**kwargs):
    args = dict(
        payoff="asian_arithmetic",
        spot=100.0,
        strike=99.0,
        volatility=0.22,
        risk_free_rate=0.04,
        dividend_yield=0.01,
        time_to_expiry=0.75,
        pairs=4000,
        seed=17,
    )
    return option_paths.price_path_dependent_option(**{**args, **kwargs})


@pytest.mark.parametrize("side", ["call", "put"])
def test_one_fixing_control_reproduces_vanilla_price(side):
    answer = price(option_type=side, observations=1)
    expected = black_scholes_price(100, 99, 0.75, 0.04, 0.22, side, 0.01)
    assert answer["price"] == pytest.approx(expected, abs=1e-12)
    assert answer["standard_error"] < 1e-12
    assert answer["raw_standard_error"] > 0


@pytest.mark.parametrize("side", ["call", "put"])
def test_irregular_averages_closed_form_and_control(side):
    times = np.array([0.05, 0.25, 0.4, 0.75])
    params = dict(observations=times.tolist(), option_type=side, pairs=15000)
    geo = price(payoff="asian_geometric", **params)
    arith = price(**params)
    # Independently form the full Brownian covariance matrix of the fixings.
    var = 0.22**2 * np.minimum.outer(times, times).mean()
    forward = 100 * math.exp((0.04 - 0.01 - 0.22**2 / 2) * times.mean() + var / 2)
    expected = math.exp(-0.04 * 0.75) * black_scholes_price(
        forward, 99, 1, 0, math.sqrt(var), side
    )
    assert geo["geometric_price"] == pytest.approx(expected)
    assert abs(geo["price"] - expected) < 5 * geo["standard_error"]
    assert arith["price"] == pytest.approx(arith["raw_price"] - geo["price"] + expected)
    assert arith["standard_error"] < arith["raw_standard_error"] / 4
    assert (arith["price"] - expected) * (1 if side == "call" else -1) > 0


@pytest.mark.parametrize("direction,barrier", [("up", 112.0), ("down", 92.0)])
@pytest.mark.parametrize("side", ["call", "put"])
def test_knock_in_out_pair_reconstructs_terminal_cashflow(direction, barrier, side):
    common = dict(option_type=side, observations=[0.17, 0.34, 0.7, 0.75], pairs=1025)
    knock_in, knock_out = [
        price(payoff=direction + "_" + style, barrier=barrier, **common)
        for style in ("in", "out")
    ]
    z = np.random.default_rng(17).standard_normal((1025, 4))
    terminal = z @ np.sqrt(np.diff(common["observations"], prepend=0.0))
    prices = 100 * np.exp(
        (0.04 - 0.01 - 0.22**2 / 2) * 0.75 + 0.22 * np.r_[terminal, -terminal]
    )
    baseline = np.maximum(
        (prices - 99) * (1 if side == "call" else -1), 0
    ).mean() * math.exp(-0.04 * 0.75)
    assert knock_in["price"] + knock_out["price"] == pytest.approx(baseline)
    assert 0 < knock_in["barrier_hit_fraction"] == knock_out["barrier_hit_fraction"] < 1


@pytest.mark.parametrize("direction", ["up", "down"])
def test_touch_at_inception(direction):
    got = price(payoff=direction + "_out", barrier=100.0)
    assert got["barrier_hit_fraction"] == 1 and got["price"] == 0
    assert any("bump" in w for w in got["warnings"])


@pytest.mark.parametrize("side", ["call", "put"])
def test_lookback_extremes_include_spot_and_pair_uncertainty(side):
    r = price(payoff="lookback", observations=3, option_type=side, pairs=23)
    z = np.random.default_rng(17).standard_normal((23, 3))
    walk = np.cumsum(z, axis=1) * 0.11
    drift = np.arange(1, 4) * 0.25 * (0.03 - 0.22**2 / 2)
    paths = np.exp(drift + np.stack([walk, -walk], axis=1))
    extreme = (
        np.maximum(1, paths.max(axis=2))
        if side == "call"
        else np.minimum(1, paths.min(axis=2))
    )

    def values(s):
        pay = (s * extreme - 99) * (1 if side == "call" else -1)
        return math.exp(-0.04 * 0.75) * np.maximum(pay, 0).mean(axis=1)

    samples = values(100)
    assert r["price"] == pytest.approx(samples.mean())
    assert r["standard_error"] == pytest.approx(samples.std(ddof=1) / math.sqrt(23))
    assert r["delta"] == pytest.approx(
        (values(100.1).mean() - values(99.9).mean()) / 0.2
    )


@pytest.mark.parametrize(
    "payoff,barrier",
    [
        ("asian_arithmetic", None),
        ("asian_geometric", None),
        ("lookback", None),
        ("up_out", 122.0),
    ],
)
def test_blocks_and_native_preserve_seed(monkeypatch, payoff, barrier):
    args = dict(payoff=payoff, barrier=barrier, pairs=117)
    a = price(**args)
    monkeypatch.setattr(option_paths, "_native", lambda name: None)
    monkeypatch.setattr(option_paths, "_BLOCK", 240)
    b = price(**args)
    for key in (
        "price",
        "standard_error",
        "raw_price",
        "delta",
        "delta_standard_error",
        "confidence_95",
    ):
        assert a[key] == pytest.approx(b[key], abs=1e-11)
    assert a["paths"] == 234


@pytest.mark.parametrize(
    "args",
    [
        {"payoff": "other"},
        {"barrier": 100},
        {"payoff": "up_in"},
        {"payoff": "down_in", "barrier": -1},
        {"pairs": 1},
        {"pairs": True},
        {"seed": -1},
        {"seed": True},
        {"observations": 0},
        {"observations": True},
        {"observations": [0.0, 0.75]},
        {"observations": [0.75, 0.75]},
        {"observations": [0.1, 0.8]},
        {"observations": [np.nan, 0.75]},
        {"observations": 4097},
        {"observations": 1024, "pairs": 500000},
        {"spot": np.inf},
        {"strike": 0},
        {"dividend_yield": -1e50},
        {"time_to_expiry": 0},
        {"volatility": 10},
        {"volatility": True},
        {"option_type": "short"},
    ],
)
def test_invalid_input_fails_before_sampling(args):
    with pytest.raises(ValidationError):
        price(**args)


def test_public_runtime_prices_an_asian():
    args = dict(
        payoff="asian_arithmetic",
        spot=100.0,
        strike=105.0,
        time_to_expiry=1.0,
        risk_free_rate=0.03,
        volatility=0.2,
        pairs=700,
    )
    reply = resolve("derivatives").dispatch("price_path_dependent_option", args)
    assert reply == option_paths.price_path_dependent_option(**args)
    json.dumps(reply, allow_nan=False)
