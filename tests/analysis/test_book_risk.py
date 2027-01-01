"""Option scenarios and attribution reconcile to independently priced cash flows."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from standard_quant_tools.analysis import book_risk as risk
from standard_quant_tools.analysis import options_batch
from standard_quant_tools.analysis.derivatives import option_greeks
from standard_quant_tools.analysis.option_book import aggregate_option_book
from standard_quant_tools.analysis.options import black_scholes_price
from standard_quant_tools.error import ValidationError


def _leg(**changes):
    return {
        "underlying": "A",
        "option_type": "call",
        "quantity": 1,
        "multiplier": 100,
        "strike": 100,
        "volatility": 0.2,
        "time_to_expiry": 0.25,
        **changes,
    }


def _portfolio():
    return dict(
        options=[
            _leg(),
            _leg(
                underlying="B",
                quantity=-3,
                option_type="put",
                strike=49,
                multiplier=10,
                volatility=0.25,
            ),
            _leg(quantity=-2, strike=105, multiplier=50, time_to_expiry=0.5),
        ],
        spots={"A": 100.0, "B": 50.0, "C": 20.0},
        rates={"A": 0.05, "B": -0.01},
        dividend_yields={"A": 0.02, "B": 0.0},
        underlying_units={"A": -5.0, "B": 3.0, "C": 100.0},
    )


def _scalar(portfolio, leg, spot_move=0, vol_change=0, days=0):
    name = leg["underlying"]
    return (
        black_scholes_price(
            portfolio["spots"][name] * (1 + spot_move),
            leg["strike"],
            leg["time_to_expiry"] - days / 365.0,
            portfolio["rates"][name],
            leg["volatility"] + vol_change,
            leg["option_type"],
            portfolio["dividend_yields"][name],
        )
        * leg["multiplier"]
        * leg["quantity"]
    )


def test_cartesian_repricing_matches_independent_scalar_portfolio_values():
    portfolio = _portfolio()
    with patch.object(
        options_batch,
        "black_scholes_greeks_batch",
        wraps=options_batch.black_scholes_greeks_batch,
    ) as batch:
        result = risk.stress_option_book(
            **portfolio,
            spot_shocks=[-0.13, 0.0, 0.07],
            volatility_shifts=[-0.04, 0.0, 0.1],
            elapsed_days=[0.0, 2.5, 21],
            cost_per_contract=0.65,
            stock_cost_bps=3.2,
        )
    assert batch.call_count == 2
    assert len(result["scenarios"]) == 27
    assert result["n_underlyings"] == 3
    assert result["n_options"] == 3
    opening = sum(_scalar(portfolio, leg) for leg in portfolio["options"])
    assert result["base_value"] == pytest.approx(opening - 500 + 150 + 2000)
    for row in result["scenarios"]:
        move = row["spot_shock"]
        end = sum(
            _scalar(portfolio, leg, move, row["volatility_shift"], row["elapsed_days"])
            for leg in portfolio["options"]
        )
        stock = (-500 + 150 + 2000) * move
        cost = (1 + 3 + 2) * 0.65 + (500 + 150 + 2000) * (1 + move) * 3.2e-4
        assert row["full_pnl"] == pytest.approx(end - opening + stock)
        assert row["liquidation_cost"] == pytest.approx(cost)
        assert row["net_pnl"] == pytest.approx(end - opening + stock - cost)
    pnl = [r["net_pnl"] for r in result["scenarios"]]
    assert pnl[result["worst_index"]] == min(pnl)
    assert pnl[result["best_index"]] == max(pnl)
    json.dumps(result, allow_nan=False)


def test_spot_only_slice_reconciles_to_the_existing_book_tool():
    portfolio = _portfolio()
    shocks = [-0.2, -0.02, 0.03, 0.2]
    baseline = aggregate_option_book(**portfolio, spot_shocks=shocks)
    out = risk.stress_option_book(
        **portfolio, spot_shocks=shocks, volatility_shifts=[0]
    )
    for prev, row in zip(baseline["scenarios"], out["scenarios"]):
        assert row["full_pnl"] == pytest.approx(prev["full_pnl"])


def test_one_expiry_settles_and_the_other_remains_live():
    legs = [
        _leg(time_to_expiry=None, expiry="2025-04-02"),
        _leg(time_to_expiry=2 / 365, option_type="put"),
    ]
    out = risk.stress_option_book(
        legs,
        {"A": 100},
        valuation_date="2025-04-01",
        spot_shocks=[0.05],
        elapsed_days=[1],
        volatility_shifts=[0.02],
        cost_per_contract=1.25,
    )
    row = out["scenarios"][0]
    put = black_scholes_price(105, 100, 1 / 365, 0, 0.22, "put")
    assert row["option_pnl"] + out["base_value"] == pytest.approx(100 * (5 + put))
    assert row["expired_lines"] == 1
    assert row["liquidation_cost"] == 1.25
    with pytest.raises(ValidationError, match="first expiry"):
        risk.stress_option_book(
            legs, {"A": 100}, valuation_date="2025-04-01", elapsed_days=[1.01]
        )


def test_expiry_attribution_reconciles_to_short_put_intrinsic_value():
    args = dict(
        options=[_leg(option_type="put", quantity=-1, time_to_expiry=1 / 365)],
        spots={"A": 100},
        end_spots={"A": 95},
        end_volatilities=[0.2],
        elapsed_days=1.0,
        start_marks=[0.75],
        end_marks=[5.0],
    )
    out = risk.attribute_option_pnl(**args)
    assert out["net_pnl"] == -425
    assert out["expired_lines"] == 1
    assert out["totals"]["vega_pnl"] == 0
    with pytest.raises(ValidationError, match="intrinsic"):
        risk.attribute_option_pnl(**{**args, "end_marks": [6]})
    with pytest.raises(ValidationError, match="opening volatility"):
        risk.attribute_option_pnl(**{**args, "end_volatilities": [0.3]})


def test_opening_greeks_use_per_day_theta_per_point_vega_and_signed_sizes():
    out = risk.attribute_option_pnl(
        [_leg(quantity=-2)],
        {"A": 100},
        end_spots={"A": 103},
        end_volatilities=[0.225],
        elapsed_days=1.5,
        underlying_units={"A": 20},
    )
    opening = option_greeks(
        spot=100, strike=100, time_to_expiry=0.25, volatility=0.2, risk_free_rate=0
    )
    totals = out["totals"]
    assert totals["delta_pnl"] == pytest.approx(-200 * opening["delta"] * 3 + 60)
    assert totals["gamma_pnl"] == pytest.approx(-200 * 0.5 * opening["gamma"] * 9)
    assert totals["vega_pnl"] == pytest.approx(-200 * opening["vega"] * 2.5)
    assert totals["theta_pnl"] == pytest.approx(-200 * opening["theta"] * 1.5)
    final = black_scholes_price(103, 100, 0.25 - 1.5 / 365, 0, 0.225, "call")
    assert totals["model_pnl"] == pytest.approx(-200 * (final - opening["price"]) + 60)
    assert totals["mark_basis_pnl"] == 0
    assert out["basis"] == "model"


def test_observed_marks_reconcile_by_underlying_and_book_after_costs():
    portfolio = _portfolio()
    out = risk.attribute_option_pnl(
        **portfolio,
        end_spots={"A": 99, "B": 49, "C": 21},
        end_volatilities=[0.21, 0.23, 0.24],
        elapsed_days=12,
        start_marks=[5, 2, 3],
        end_marks=[4, 3, 1.5],
        transaction_costs=6.25,
    )
    assert out["basis"] == "observed_marks"
    # The two A contracts are interleaved with B. C is a stock-only hedge.
    assert list(out["by_underlying"]) == ["A", "B", "C"]
    baseline = aggregate_option_book(**portfolio)
    assert [row["underlying"] for row in baseline["by_underlying"]] == ["A", "B", "C"]
    assert [row["n_options"] for row in baseline["by_underlying"]] == [2, 1, 0]
    assert out["by_underlying"]["A"]["gross_pnl"] == -100 + 150 + 5
    assert out["by_underlying"]["B"]["gross_pnl"] == -30 - 3
    assert out["by_underlying"]["C"]["gross_pnl"] == 100
    assert out["net_pnl"] == -100 + 150 + 5 - 30 - 3 + 100 - 6.25
    for row in [out["totals"], *out["by_underlying"].values()]:
        explained = sum(
            row[name + "_pnl"] for name in ("delta", "gamma", "vega", "theta")
        )
        assert row["model_pnl"] == pytest.approx(explained + row["residual_pnl"])
        assert row["gross_pnl"] == pytest.approx(
            row["model_pnl"] + row["mark_basis_pnl"]
        )
    for field, total in out["totals"].items():
        assert total == pytest.approx(
            sum(row[field] for row in out["by_underlying"].values())
        )


def test_gamma_scan_uses_signed_multipliers_and_reports_both_roots():
    legs = [
        _leg(strike=80),
        _leg(quantity=-4, multiplier=50, option_type="put"),
        _leg(strike=120),
    ]
    out = risk.find_gamma_crossings(legs, {"A": 105}, spot_low=60, spot_high=140)
    assert out["n_crossings"] == 2
    assert out["crossings"][0] < 100 < out["crossings"][1]
    assert out["zero_gamma_spot"] == out["crossings"][1]
    assert len(out["profile"]) == 41
    assert out["profile"][0]["net_gamma"] == out["net_gamma_at_low"]
    assert out["profile"][-1]["net_gamma"] == out["net_gamma_at_high"]
    for point in out["profile"]:
        assert point["dollar_gamma"] == pytest.approx(
            point["net_gamma"] * point["spot"] ** 2 / 100
        )
    assert any("dealer" in w for w in out["warnings"])


def test_gamma_profile_reuses_the_scan_without_repricing():
    with patch.object(
        options_batch, "_greeks_arrays", wraps=options_batch._greeks_arrays
    ) as calls:
        out = risk.find_gamma_crossings(
            [_leg(option_type="put")], {"A": 100}, spot_low=90, spot_high=120, n_grid=5
        )
    assert calls.call_count == 1
    assert not out["crossing_found"]
    assert out["zero_gamma_spot"] is None
    assert out["reason"]
    assert len(out["profile"]) == 5
    assert all(point["net_gamma"] > 0 for point in out["profile"])


def test_exactly_offsetting_book_is_zero_everywhere_without_fake_roots():
    result = risk.find_gamma_crossings(
        [_leg(), _leg(quantity=-1, option_type="put")],
        {"A": 100},
        spot_low=80,
        spot_high=120,
    )
    assert result["crossings"] == []
    assert "cancel" in result["reason"]
    assert all(p["net_gamma"] == 0 for p in result["profile"])
    plain = options_batch.zero_gamma_spot(
        [100], 0.25, 0.2, [100], spot_low=80, spot_high=120
    )
    assert "profile_spots" not in plain and "profile_gamma" not in plain


def test_gamma_scan_refuses_mixing_units_of_different_underlyings():
    with pytest.raises(ValidationError, match="one underlying"):
        risk.find_gamma_crossings(
            [_leg(), _leg(underlying="B")],
            {"A": 100, "B": 50},
            spot_low=45,
            spot_high=155,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"spot_shocks": [-1]},
        {"volatility_shifts": [-0.2]},
        {"elapsed_days": [-1]},
        {"cost_per_contract": -1},
        {"stock_cost_bps": 10001},
        {"spot_shocks": [0, 0]},
        {"spot_shocks": [np.nan]},
        {"volatility_shifts": [True]},
        {"underlying_units": {"B": 1}},
        {"rates": {}},
        {"rates": {"A": float("inf")}},
        {"dividend_yields": {"B": -0.1}},
        {"options": [_leg(quantity=0)]},
        {"options": [_leg(multiplier=None)]},
        {"options": [_leg(quantity=True)]},
        {"options": [_leg(exercise_style="american")]},
        {"options": [_leg(quantity=1e308)]},
        {"spots": {"A": -1}},
        {"spots": {"A": True}},
        {"options": []},
        {
            "elapsed_days": list(range(50)),
            "spot_shocks": [0, 0.1, 0.2],
            "volatility_shifts": [0, 0.05],
        },
    ],
)
def test_unsafe_scenario_or_book_is_refused(changes):
    with pytest.raises(ValidationError):
        risk.stress_option_book(**{"options": [_leg()], "spots": {"A": 100}, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"end_spots": {"A": 105, "B": 100}},
        {"end_spots": {}},
        {"end_volatilities": []},
        {"end_volatilities": [0.2, 0.3]},
        {"end_volatilities": [0.0]},
        {"elapsed_days": 92},
        {"elapsed_days": -1},
        {"start_marks": [1.0]},
        {"end_marks": [2.0]},
        {"start_marks": [-1.0], "end_marks": [1.0]},
        {"transaction_costs": -1},
    ],
)
def test_pnl_refuses_incomplete_or_invalid_mark_changes(changes):
    with pytest.raises(ValidationError):
        risk.attribute_option_pnl(
            **{
                "options": [_leg()],
                "spots": {"A": 100},
                "end_spots": {"A": 101},
                "elapsed_days": 1,
                "end_volatilities": [0.2],
                **changes,
            }
        )


def test_native_and_fallback_agree_on_all_cash_flows(monkeypatch):
    portfolio = _portfolio()

    def run_all():
        return (
            risk.stress_option_book(**portfolio, elapsed_days=[0, 5, 91.25]),
            risk.attribute_option_pnl(
                **portfolio,
                end_spots={"A": 90, "B": 60, "C": 21},
                elapsed_days=3,
                end_volatilities=[0.15, 0.25, 0.3],
            ),
            risk.find_gamma_crossings(
                [_leg(strike=95), _leg(strike=105, quantity=-2)],
                {"A": 100},
                spot_low=70,
                spot_high=130,
            ),
        )

    current = run_all()
    monkeypatch.setattr(options_batch, "HAS_CPP", False)
    assert current == run_all()
