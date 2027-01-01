"""Cash-flow identities and independent curve bumps for a vanilla term swap."""

from __future__ import annotations

import datetime as dt
import json
import math
from copy import deepcopy
from itertools import pairwise

import numpy as np
import pytest

from standard_quant_tools.analysis import rates_derivatives as swaps
from standard_quant_tools.error import ValidationError
from standard_quant_tools.finance.cash_flows import analyze_cash_flows, dated_cash_flows

price = swaps.price_interest_rate_swap
date = dt.date.fromisoformat


def _periods(dates, lag=0):
    return [
        {
            "start_date": a,
            "end_date": b,
            "payment_date": (date(b) + dt.timedelta(days=lag)).isoformat(),
        }
        for a, b in pairwise(dates)
    ]


def _forward(**changes):
    days = ["2027-01-01", "2027-04-01", "2027-07-01", "2027-10-01", "2028-01-01"]
    return {
        "valuation_date": "2026-12-31",
        "direction": "pay_fixed",
        "notional": 10_000_000,
        "fixed_rate": 0.04,
        "fixed_day_count": "30/360",
        "floating_day_count": "ACT/360",
        "fixed_periods": _periods(days[::2]),
        "floating_periods": _periods(days),
        "discount_curve": {"2028-01-01": 0.045},
        **changes,
    }


def _seasoned():
    days = [
        "2025-10-01",
        "2026-01-01",
        "2026-04-01",
        "2026-07-01",
        "2026-10-01",
        "2027-01-01",
        "2027-04-01",
        "2027-07-01",
        "2027-10-01",
    ]
    floating = _periods(days, lag=2)
    floating[2].update(reset_date="2026-03-30", fixing=0.039)
    return _forward(
        valuation_date="2026-04-15",
        fixed_periods=_periods(days[::2], lag=3),
        floating_periods=floating,
        spread_bps=-17.5,
        discount_curve={
            "2027-12-31": 0.037,
            "2026-08-01": 0.031,
            "2027-04-15": 0.035,
        },
        projection_curve={"2026-11-01": 0.041, "2027-10-01": 0.046},
    )


def _discount(rates, valuation, target):
    # Independent direct interpolation of log discount factors in day space.
    days = [0, *((date(d) - valuation).days for d in sorted(rates))]
    logs = [0, *(-rates[d] * t / 365 for d, t in zip(sorted(rates), days[1:]))]
    return math.exp(np.interp((date(target) - valuation).days, days, logs))


@pytest.mark.parametrize("rate", [-0.03, 0.0, 0.045])
def test_single_curve_floating_leg_telescopes_and_par_has_zero_pv(rate):
    terms = _forward(discount_curve={"2028-01-01": rate})
    result = price(**terms)
    size = terms["notional"]
    dfs = [math.exp(-rate * t / 365) for t in (1, 182, 366)]
    annuity = 0.5 * (dfs[1] + dfs[2])
    assert result["floating_leg_pv"] == pytest.approx(
        size * (dfs[0] - dfs[2]), abs=1e-8
    )
    assert result["fixed_leg_pv"] == pytest.approx(-size * 0.04 * annuity)
    assert result["par_rate"] == pytest.approx((dfs[0] - dfs[2]) / annuity)
    assert result["fixed_coupon_pv01"] == pytest.approx(-size * annuity * 1e-4)
    assert result["accrued"] == 0
    assert result["clean_pv"] == result["dirty_pv"]
    repriced = price(**{**terms, "fixed_rate": result["par_rate"]})
    assert repriced["dirty_pv"] == pytest.approx(0, abs=1e-8)
    assert result["curve_mode"] == "single"
    assert result["buckets"][0]["curve"] == "shared"
    json.dumps(result, allow_nan=False)


def test_nonflat_dual_curve_with_delayed_payments_and_a_known_reset():
    terms = _seasoned()
    out = price(**terms)
    today = date(terms["valuation_date"])
    size = terms["notional"]
    assert out["paid_fixed_periods"] == 1
    assert out["paid_floating_periods"] == 2
    assert out["curve_mode"] == "dual"
    assert len(out["cashflows"]) == 9
    assert [r["status"] for r in out["cashflows"]].count("reset") == 1
    days = [r["payment_date"] for r in out["cashflows"]]
    assert days == sorted(days)
    fixed = floating = annuity = 0.0
    for row in out["cashflows"]:
        start, end = row["start_date"], row["end_date"]
        discount = _discount(terms["discount_curve"], today, row["payment_date"])
        assert row["discount_factor"] == pytest.approx(discount)
        if row["leg"] == "fixed":
            amount = -size * 0.5 * 0.04
            fixed += amount * discount
            annuity += 0.5 * discount
        else:
            factor = (date(end) - date(start)).days / 360
            if date(start) < today:
                index = 0.039
                assert row["reset_date"] == "2026-03-30"
            else:
                p0 = _discount(terms["projection_curve"], today, start)
                p1 = _discount(terms["projection_curve"], today, end)
                index = (p0 - p1) / (p1 * factor)
            assert row["index_rate"] == pytest.approx(index)
            amount = size * factor * (index - 0.00175)
            floating += amount * discount
        assert row["amount"] == pytest.approx(amount)
        assert row["pv"] == pytest.approx(amount * discount)
    assert out["fixed_leg_pv"] == pytest.approx(fixed)
    assert out["floating_leg_pv"] == pytest.approx(floating)
    assert out["dirty_pv"] == pytest.approx(floating + fixed)
    assert out["par_rate"] == pytest.approx(floating / size / annuity)
    accrued = size * (0.039 - 0.00175 - 0.04) * 14 / 360
    assert out["accrued"] == pytest.approx(accrued)
    assert out["clean_pv"] == pytest.approx(floating + fixed - accrued)


def test_coupon_schedule_discounts_to_the_existing_flat_cash_flow_valuation():
    terms = _forward()
    out = price(**terms)
    cash = {terms["valuation_date"]: 0.0}
    for row in out["cashflows"]:
        day = row["payment_date"]
        cash[day] = cash.get(day, 0.0) + row["amount"]
    schedule = dated_cash_flows(cash, day_count="ACT/365F", compounding="continuous")
    valuation = analyze_cash_flows(schedule, rate=0.045)
    assert out["dirty_pv"] == pytest.approx(valuation["npv"])
    # Freeze the cash flows as the flat-rate tool does. Projection risk is
    # excluded from a PV sensitivity taken with those coupons already fixed.
    assert out["discount_dv01"] == pytest.approx(valuation["dv01"])


@pytest.mark.parametrize("shared", [True, False])
def test_analytic_node_and_parallel_sensitivities_agree_with_full_repricing(shared):
    terms = _seasoned()
    if shared:
        del terms["projection_curve"]
    out = price(**terms)
    bump = 1e-6

    def shifted(shift, curve=None, node=None):
        scenario = deepcopy(terms)
        for key in ("discount_curve", "projection_curve"):
            if key not in scenario or curve not in (None, "shared", key[:-6]):
                continue
            for d in scenario[key]:
                if node is None or d == node:
                    scenario[key][d] += shift
        return price(**scenario)["dirty_pv"]

    def central(curve=None, node=None):
        return (
            (shifted(-bump, curve, node) - shifted(bump, curve, node))
            * 1e-4
            / (2 * bump)
        )

    assert out["dv01"] == pytest.approx(central(), abs=1e-6)
    assert out["dv01"] == pytest.approx(out["discount_dv01"] + out["projection_dv01"])
    assert out["dv01"] == pytest.approx(sum(x["dv01"] for x in out["buckets"]))
    assert len(out["buckets"]) == (3 if shared else 5)
    for row in out["buckets"]:
        assert row["dv01"] == pytest.approx(
            central(row["curve"], row["date"]), abs=1e-6
        )
    if not shared:
        for leg in ("discount", "projection"):
            assert out[f"{leg}_dv01"] == pytest.approx(central(leg), abs=1e-6)
    raised = price(**{**terms, "fixed_rate": terms["fixed_rate"] + 1e-4})
    assert raised["dirty_pv"] - out["dirty_pv"] == pytest.approx(
        out["fixed_coupon_pv01"]
    )
    assert raised["par_rate"] == out["par_rate"]


def test_opposite_sides_cancel_even_after_a_reset():
    terms = _seasoned()
    payer = price(**terms)
    receiver = price(**{**terms, "direction": "receive_fixed"})
    for key in (
        "fixed_leg_pv",
        "floating_leg_pv",
        "clean_pv",
        "dirty_pv",
        "accrued",
        "dv01",
        "fixed_coupon_pv01",
        "projection_dv01",
        "discount_dv01",
    ):
        assert payer[key] == -receiver[key]
    assert payer["par_rate"] == receiver["par_rate"]
    for a, b in zip(payer["buckets"], receiver["buckets"]):
        assert a["dv01"] == -b["dv01"]


def test_identical_curves_keep_independent_buckets_when_explicitly_supplied():
    terms = _seasoned()
    del terms["projection_curve"]
    single = price(**terms)
    dual = price(**terms, projection_curve=terms["discount_curve"])
    assert dual["cashflows"] == single["cashflows"]
    assert dual["curve_mode"] == "dual"
    for shared in single["buckets"]:
        rows = [r for r in dual["buckets"] if r["date"] == shared["date"]]
        assert [r["curve"] for r in rows] == ["discount", "projection"]
        assert sum(r["dv01"] for r in rows) == pytest.approx(shared["dv01"])


def test_a_recorded_zero_fixing_never_falls_back_to_the_curve():
    terms = _seasoned()
    terms["floating_periods"][2]["fixing"] = 0.0
    out = price(**terms)
    flow = out["cashflows"][0]
    assert flow["status"] == "reset"
    assert flow["index_rate"] == 0.0
    assert flow["rate"] == pytest.approx(-17.5 / 10_000)


def test_a_calendar_day_with_zero_thirty_360_accrual_is_refused():
    schedule = _periods(["2027-01-30", "2027-01-31"])
    terms = _forward(fixed_periods=schedule, floating_periods=schedule)
    with pytest.raises(ValidationError, match="no positive accrual"):
        price(**terms)


def test_fixed_in_advance_does_not_depend_on_projection_nodes():
    terms = _forward(
        floating_periods=[
            {
                "start_date": "2027-01-01",
                "end_date": "2028-01-01",
                "reset_date": "2026-12-30",
                "fixing": -0.002,
            }
        ],
        spread_bps=10,
        projection_curve={"2027-01-31": 0.06},
    )
    out = price(**terms)
    assert out["projection_dv01"] == 0
    assert out["buckets"][-1]["dv01"] == 0
    assert out["floating_leg_pv"] == pytest.approx(
        -0.001 * 365 / 360 * terms["notional"] * math.exp(-0.045 * 366 / 365)
    )
    assert out["accrued"] == 0
    terms["floating_periods"][0].pop("fixing")
    with pytest.raises(ValidationError, match="needs a fixing"):
        price(**terms)


def test_payments_settle_on_the_valuation_date_and_lagged_coupons_stay_accrued():
    terms = _forward(valuation_date="2028-01-01", discount_curve={"2028-01-03": 0.03})
    terms["floating_periods"][-1].update(payment_date="2028-01-03", fixing=0.04)
    out = price(**terms)
    assert out["paid_fixed_periods"] == 2
    assert out["paid_floating_periods"] == 3
    assert out["par_rate"] is None and out["fixed_coupon_pv01"] == 0
    assert out["accrued"] == out["cashflows"][0]["amount"]
    assert out["dirty_pv"] < out["accrued"]
    assert out["projection_dv01"] == 0
    del terms["floating_periods"][-1]["fixing"]
    with pytest.raises(ValidationError, match="needs a fixing"):
        price(**terms)
    terms.update(valuation_date="2028-01-03", discount_curve={"2028-01-04": 0.03})
    settled = price(**terms)
    assert not settled["cashflows"]
    assert settled["par_rate"] is None and settled["warnings"]
    assert settled["clean_pv"] == settled["dirty_pv"] == settled["dv01"] == 0


def test_projecting_a_reset_today_is_disclosed_and_fixing_it_removes_forward_risk():
    terms = _forward(valuation_date="2027-01-01")
    out = price(**terms)
    assert out["cashflows"][0]["status"] == "projected"
    assert any("no fixing" in w for w in out["warnings"])
    terms["floating_periods"][0]["fixing"] = out["cashflows"][0]["index_rate"]
    fixed = price(**terms)
    assert fixed["cashflows"][0]["status"] == "reset"
    assert not fixed["warnings"]
    assert fixed["dirty_pv"] == out["dirty_pv"]
    assert fixed["projection_dv01"] != out["projection_dv01"]


def test_near_zero_simple_forward_does_not_lose_the_small_difference():
    terms = _forward(discount_curve={"2028-01-01": 1e-16})
    out = price(**terms)
    assert out["floating_leg_pv"] == pytest.approx(1e-9, rel=1e-12, abs=1e-24)


def test_unadjusted_stub_and_leap_year_use_separate_day_counts():
    days = ["2027-12-15", "2028-02-29"]
    out = price(
        **_forward(
            fixed_periods=_periods(days),
            floating_periods=_periods(days),
            fixed_day_count="ACT/ACT",
            floating_day_count="ACT/365F",
            discount_curve={"2028-02-29": 0.05},
        )
    )
    fixed, floating = out["cashflows"]
    assert fixed["accrual_factor"] == pytest.approx(17 / 365 + 59 / 366)
    assert floating["accrual_factor"] == pytest.approx(76 / 365)


@pytest.mark.parametrize(
    "key,value",
    [
        ("notional", 0),
        ("notional", True),
        ("notional", 1e16),
        ("direction", "long"),
        ("fixed_rate", 11.0),
        ("fixed_rate", math.inf),
        ("spread_bps", "100"),
        ("spread_bps", math.nan),
        ("valuation_date", "2026-12-31T23:59:59"),
        ("valuation_date", "2026-02-30"),
        ("valuation_date", 20261231),
        ("fixed_day_count", "BUS/252"),
        ("floating_day_count", "30E/360"),
        ("fixed_periods", []),
        ("floating_periods", [{}] * (swaps.MAX_PERIODS + 1)),
        ("fixed_periods", ["invalid"]),
        ("discount_curve", None),
        ("discount_curve", {"2027-12-31": 0.04}),
        ("discount_curve", {"2026-12-31": 0.04}),
        ("discount_curve", {"2028-01-01": True}),
        ("discount_curve", {"2028-01-01": math.inf}),
        ("discount_curve", {"2128-01-01": 8.0}),
        ("projection_curve", {}),
        ("projection_curve", {"2027-12-31": 0.04}),
        ("projection_curve", {"2028-01-01": 0.04, date("2028-01-01"): 0.05}),
    ],
)
def test_invalid_or_uncovered_inputs_name_the_field(key, value):
    with pytest.raises(ValidationError, match=key):
        price(**_forward(**{key: value}))


@pytest.mark.parametrize(
    "leg,changes,reason",
    [
        ("floating", {"fixing": 0.01}, "future fixing"),
        ("floating", {"reset_date": "2027-01-03"}, "reset_date"),
        ("floating", {"reset_date": "2026-12-01", "fixing": False}, "fixing"),
        ("floating", {"end_date": "2027-03-31"}, "contiguous"),
        ("floating", {"end_date": "2027-01-01"}, "end_date"),
        ("fixed", {"payment_date": "2027-06-30"}, "payment_date"),
        ("fixed", {"payment_date": "2028-02-01"}, "nondecreasing"),
        ("fixed", {"start_date": "2026-12-01"}, "share an accrual"),
        ("fixed", {"fixing": 0.04}, "takes only"),
        ("fixed", {"currency": "USD"}, "takes only"),
    ],
)
def test_malformed_leg_cannot_change_the_cash_flow_contract(leg, changes, reason):
    terms = _forward()
    terms[f"{leg}_periods"][0].update(changes)
    with pytest.raises(ValidationError, match=reason):
        price(**terms)


def test_many_bucket_risk_touches_each_coupon_a_constant_number_of_times(monkeypatch):
    # Ten years of monthly resets. A full repricing per node would make
    # over a hundred times as many curve queries for this same schedule.
    dates = [dt.date(2027 + i // 12, i % 12 + 1, 1).isoformat() for i in range(121)]
    terms = _forward(
        fixed_periods=_periods(dates[::6]),
        floating_periods=_periods(dates),
        discount_curve={d: 0.02 for d in dates[1:]},
        projection_curve={d: 0.025 for d in dates[1:]},
    )
    calls = 0
    original = swaps._Curve.at

    def count(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(swaps._Curve, "at", count)
    result = price(**terms)
    assert len(result["buckets"]) == 240
    assert len(result["cashflows"]) == 140
    assert calls <= 20 + 3 * 120
