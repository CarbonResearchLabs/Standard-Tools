"""Check quoted strips against hand-computed spreads and known flat volatility."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import handoff, resolve
from standard_quant_tools.analysis import (
    analyze_implied_distribution,
    analyze_option_financing,
    black_scholes_greeks_batch,
    build_option_chain,
    estimate_implied_variance,
    screen_option_contracts,
)
from standard_quant_tools.error import ValidationError

NOW = pd.Timestamp("2025-06-02T15:00:00Z")


def _chain(days=30, side="otm", rate=0.03, forward=100.0):
    # Undiscounted calls [21, 12, 6, 3, 1] and corresponding puts
    # [1, 2, 6, 13, 21] when the forward equals 100. The deliberately
    # constant mid_iv cannot reproduce those premiums. Pricing from it
    # instead of reading the observed premiums fails these tests.
    strike = np.arange(80, 121, 10, dtype=float)
    call = np.array([21, 12, 6, 3, 1], dtype=float)
    is_call = strike >= 100 if side == "otm" else np.full(len(strike), side == "call")
    mid = np.where(is_call, call, call + strike - 100)
    mid *= (forward / 100) * math.exp(-rate * days / 365)
    strike *= forward / 100
    relative = np.array([0.04, 0.12, 0.01, 0.05, 0.03])
    age = np.arange(5, 0, -1)
    return pd.DataFrame(
        {
            "contract_id": [f"{side}-{days}-{i}" for i in range(5)],
            "underlying": "ABC",
            "as_of": NOW,
            "expiry": NOW + pd.Timedelta(days=days),
            "quote_time": NOW - pd.to_timedelta(age, unit="s"),
            "available_time": NOW,
            "time_to_expiry": days / 365,
            "strike": strike,
            "forward": forward,
            "log_moneyness": np.log(strike / forward),
            "is_call": is_call,
            "status": "ok",
            "mid_iv": 0.20,
            "risk_free_rate": rate,
            "bid": mid * (1 - relative / 2),
            "ask": mid * (1 + relative / 2),
            "mid": mid,
            "multiplier": 100,
            "quote_age_seconds": age,
            "delta": [-0.15, -0.30, 0.52, 0.32, 0.22],
        }
    )


def _combine(*frames):
    return pd.concat(frames, ignore_index=True)


def _pairs(rate=0.03):
    data = _combine(*(_chain(30, side, rate) for side in ("call", "put")))
    return data.assign(exercise_style="european", bid=data.mid, ask=data.mid)


@pytest.mark.parametrize("rate", [-0.025, 0.0, 0.035])
def test_box_rate_and_synthetic_forward_from_known_discount(rate):
    chain = _pairs(rate).sample(frac=1, random_state=31)
    result = analyze_option_financing(chain, strike_steps=2)
    assert result["common_forward"]
    assert result["forward_lower"] == pytest.approx(100)
    assert result["forward_upper"] == pytest.approx(100)
    assert result["model_outside_pairs"] == 0
    assert result["matched_boxes"] == 3
    for box in result["boxes"]:
        assert box["payoff"] == 2000
        assert box["lending_rate"] == pytest.approx(rate, abs=1e-12)
        assert box["borrowing_rate"] == pytest.approx(rate, abs=1e-12)


def test_four_leg_market_sides_fees_and_time_limits():
    chain = _pairs(0)
    chain["bid"] -= 0.01
    chain["ask"] += 0.01
    r = analyze_option_financing(chain, fee_per_contract=0.50, limit=1)
    box = r["boxes"][0]
    assert box["debit"] == pytest.approx(1006)
    assert box["credit"] == pytest.approx(994)
    assert box["lending_rate"] < 0 < box["borrowing_rate"]
    assert r["truncated"]
    assert r["forward_upper"] == pytest.approx(100.03)
    assert r["forward_lower"] == pytest.approx(99.97)
    assert (
        analyze_option_financing(chain, max_quote_age_seconds=3)["paired_strikes"] == 3
    )
    timed = analyze_option_financing(chain, max_leg_skew_seconds=0.5)
    assert timed["matched_boxes"] == 0 and timed["rejected_box_skew"] == 4


def test_financing_uses_normalized_timestamps_for_mixed_iso_precision():
    chain = _pairs()
    expected = analyze_option_financing(chain)
    chain["quote_time"] = [
        t.isoformat(timespec="milliseconds" if i % 2 else "seconds")
        for i, t in enumerate(chain.quote_time)
    ]
    assert analyze_option_financing(chain) == expected


def test_bad_synthetics_do_not_fabricate_a_forward_or_financing_rate():
    chain = _pairs()
    chain.loc[0, ["bid", "mid", "ask"]] += 1
    assert not analyze_option_financing(chain)["common_forward"]
    r = analyze_option_financing(chain, fee_per_contract=1000.0)
    assert r["nonpositive_boxes"] == 4 and r["boxes"] == []


@pytest.mark.parametrize(
    "field, value",
    [
        ("multiplier", 50.0),
        ("quote_age_seconds", -1),
        ("risk_free_rate", 0.09),
        ("exercise_style", "unknown"),
        ("quote_time", NOW + pd.Timedelta(seconds=1)),
    ],
)
def test_boxes_require_compatible_contracts(field, value):
    chain = _pairs()
    chain.loc[0, field] = value
    with pytest.raises(ValidationError):
        analyze_option_financing(chain)


def test_disallow_ambiguous_pairing_and_disclose_unpaired():
    chain = _pairs()
    assert analyze_option_financing(chain.iloc[:-1])["unpaired_quotes"] == 1
    duplicated = _combine(chain, chain.iloc[:1].assign(contract_id="new"))
    with pytest.raises(ValidationError, match="Ambiguous"):
        analyze_option_financing(duplicated)


def _forward(**values):
    return dict(
        {
            "underlying": "ABC",
            "as_of": NOW.isoformat(),
            "expiry": (NOW + pd.Timedelta(days=30)).isoformat(),
            "bid": 99.0,
            "ask": 105.0,
        },
        **values,
    )


def test_forward_spread_can_overlap_every_pair_when_the_midpoint_misses():
    chain = _pairs().assign(forward=102.0)
    chain["log_moneyness"] = np.log(chain.strike / 102.0)
    r = analyze_option_financing(chain, forward_quote=_forward())
    assert r["model_outside_pairs"] == 5
    c = r["forward_comparison"]
    assert c["overlapping_pairs"] == 5 and c["joint_overlap"]
    assert not c["below_bid_pairs"] and not c["above_ask_pairs"]
    assert analyze_option_financing(chain)["forward_comparison"] is None


def test_forward_compares_aligned_pairs_and_keeps_the_box_sample():
    chain = _pairs()
    kwargs = dict(max_leg_skew_seconds=2.0)
    baseline = analyze_option_financing(chain, **kwargs)
    r = analyze_option_financing(chain, forward_quote=_forward(bid=101.0), **kwargs)
    assert r["boxes"] == baseline["boxes"]
    c = r["forward_comparison"]
    assert c["below_bid_pairs"] == 2 and c["rejected_skew"] == 3
    assert c["joint_overlap"] is False
    c = analyze_option_financing(chain, forward_quote=_forward(bid=96.0, ask=99.0))[
        "forward_comparison"
    ]
    assert c["above_ask_pairs"] == 5 and not c["overlapping_pairs"]
    r = analyze_option_financing(
        chain, forward_quote=_forward(), max_leg_skew_seconds=0.0
    )
    assert r["forward_comparison"]["joint_overlap"] is None
    assert r["forward_comparison"]["rejected_skew"] == 5


def test_joint_overlap_requires_one_level_across_all_intervals_including_touches():
    chain = _pairs()
    q = _forward(bid=100.0, ask=100.0)
    assert analyze_option_financing(chain, forward_quote=q)["forward_comparison"][
        "joint_overlap"
    ]
    chain.loc[0, ["bid", "mid", "ask"]] += 1
    c = analyze_option_financing(chain, forward_quote=_forward())["forward_comparison"]
    assert c["overlapping_pairs"] == 5 and c["joint_overlap"] is False


@pytest.mark.parametrize(
    "update",
    [
        {"underlying": "XYZ"},
        {"expiry": NOW.isoformat()},
        {"bid": 110.0},
        {"ask": False},
        {"as_of": "2025-06-02T15:00:00.000000001Z"},
        {"as_of": "2025-06-02T14:59:40Z"},
        {"as_of": "2025-06-02"},
        {"extra": 0.0},
        {"bid": float("nan")},
    ],
)
def test_reject_bad_or_stale_forward_quotes(update):
    with pytest.raises(ValidationError, match="forward_quote"):
        analyze_option_financing(
            _pairs(), forward_quote=_forward(**update), max_quote_age_seconds=10
        )


def test_box_runtime_uses_the_same_chain_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    chain = _pairs()
    ref = handoff.publish(chain, "option_chain", "rates", "chain")
    r = resolve("derivatives").dispatch("analyze_option_financing", dict(chain_ref=ref))
    assert r == analyze_option_financing(chain)
    q = _forward()
    r = resolve("derivatives").dispatch(
        "analyze_option_financing", dict(chain_ref=ref, forward_quote=q)
    )
    assert r == analyze_option_financing(chain, forward_quote=q)
    json.dumps(r, allow_nan=False)


class TestContractScreen:
    def test_intersection_preserves_ids_and_signed_delta(self):
        chain = _combine(_chain(), _chain(90))
        result = screen_option_contracts(
            chain,
            option_type="put",
            min_days=30,
            max_days=30,
            min_abs_delta=0.20,
            max_abs_delta=0.3,
            max_quote_age_seconds=4,
            min_bid=1,
            max_relative_spread=0.13,
        )
        assert result["matched"] == 1
        assert result["contracts"][0]["contract_id"] == "otm-30-1"
        assert result["contracts"][0]["delta"] == -0.30
        assert result["contracts"][0]["relative_spread"] == pytest.approx(0.12)

    @pytest.mark.parametrize(
        "order,expected",
        [
            ("delta", 110),
            ("spread", 100),
            ("freshness", 120),
            ("expiry", 100),
        ],
    )
    def test_sorting_and_truncation_are_deterministic(self, order, expected):
        chain = _chain()
        args = dict(limit=1, rank_by=order, target_abs_delta=0.32)
        left = screen_option_contracts(chain, **args)
        right = screen_option_contracts(chain.iloc[::-1], **args)
        assert left == right
        assert left["truncated"] and left["matched"] == 5
        assert left["contracts"][0]["strike"] == expected

    def test_excluded_status_and_empty_results(self):
        chain = _chain()
        chain.loc[0, "status"] = "stale"
        out = screen_option_contracts(chain, min_bid=20)
        assert out["matched"] == 0
        assert not out["contracts"] and out["excluded_quotes"] == 1
        assert any("No contract" in w for w in out["warnings"])

    @pytest.mark.parametrize(
        "args",
        [
            {"option_type": "long"},
            {"limit": 0},
            {"limit": 51},
            {"rank_by": "unknown"},
            {"min_days": 40, "max_days": 30},
            {"min_abs_delta": 0.8, "max_abs_delta": 0.7},
            {"max_quote_age_seconds": -1},
            {"min_bid": np.nan},
            {"max_relative_spread": np.inf},
        ],
    )
    def test_bad_constraints_do_not_silently_select(self, args):
        with pytest.raises(ValidationError):
            screen_option_contracts(_chain(), **args)


class TestImpliedDistribution:
    @pytest.mark.parametrize("side", ["otm", "put", "call"])
    @pytest.mark.parametrize("rate", [-0.06, 0, 0.07])
    def test_discounting_and_put_parity_cancel(self, side, rate):
        result = analyze_implied_distribution(_chain(side=side, rate=rate))
        assert result["threshold"] == 100
        assert result["probability_above_lower"] == pytest.approx(0.3)
        assert result["probability_above_upper"] == pytest.approx(0.6)
        assert result["unresolved_left"] == pytest.approx(0.1)
        assert result["unresolved_right"] == pytest.approx(0.2)
        assert result["interior_mass"] == pytest.approx(0.7)
        np.testing.assert_allclose(
            [k["linear_mass"] for k in result["knots"]], [0.3, 0.3, 0.1]
        )

    def test_between_knots_only_spreads_fully_to_either_side_bracket_probability(self):
        result = analyze_implied_distribution(_chain(), threshold=95)
        assert result["probability_above_lower"] == pytest.approx(0.3)
        assert result["probability_above_upper"] == pytest.approx(0.9)

    def test_both_quote_sides_and_expiry_ties(self):
        chain = _combine(_chain(60), _chain(20, "put"), _chain(20, "call"))
        result = analyze_implied_distribution(chain, expiry_days=40)
        assert result["expiry_days"] == 20
        assert result["paired_strikes"] == 5
        assert result["interior_mass"] == pytest.approx(0.7)

    def test_threshold_beyond_support_is_refused(self):
        with pytest.raises(ValidationError, match="threshold"):
            analyze_implied_distribution(_chain(), threshold=121)

    def test_flat_volatility_bounds_and_dense_quadrature(self):
        days = 365
        strike = np.exp(np.linspace(-1.15, 1.15, 2001)) * 100
        calls = strike >= 100
        price = black_scholes_greeks_batch(
            100.0, strike, 1.0, 0.25, 0.0, 0.0, calls, greeks=("price",)
        )["price"]
        rows = pd.DataFrame(
            {
                "contract_id": [f"opt_{i}" for i in range(len(strike))],
                "underlying": "ABC",
                "quote_time": NOW,
                "available_time": NOW,
                "expiry_time": NOW + pd.Timedelta(days=days),
                "strike": strike,
                "option_type": np.where(calls, "call", "put"),
                "exercise_style": "european",
                "multiplier": 100,
                "bid": price * 0.999,
                "ask": price * 1.001,
            }
        )
        panel = build_option_chain(
            rows,
            as_of=NOW,
            underlying="ABC",
            spot=100,
            risk_free_rate=0,
            max_quote_age="5s",
        )["panel"]
        result = analyze_implied_distribution(panel)
        theoretical = 0.5 * math.erfc(0.125 / math.sqrt(2))
        assert (
            result["probability_above_lower"]
            < theoretical
            < result["probability_above_upper"]
        )
        assert result["truncated"] and len(result["knots"]) == 50
        variance = estimate_implied_variance(panel, tenor_days=days)
        assert variance["implied_volatility"] == pytest.approx(0.25, abs=1e-5)


class TestImpliedVariance:
    def test_normalization_and_trapezoidal_weights(self):
        result = estimate_implied_variance(_chain())
        integrand = (
            np.array([0.01, 0.02, 0.06, 0.03, 0.01]) / np.arange(0.8, 1.21, 0.1) ** 2
        )
        lower = 0.1 * (integrand[0] + 2 * integrand[1] + integrand[2])
        upper = 0.1 * (integrand[2] + 2 * integrand[3] + integrand[4])
        assert result["expiries"][0]["put_contribution"] == pytest.approx(lower)
        assert result["expiries"][0]["call_contribution"] == pytest.approx(upper)
        assert result["annualized_variance"] == pytest.approx(
            (lower + upper) * 365 / 30
        )
        assert result["far_weight"] == 0.0

    def test_interpolation_intersects_normalized_wings_first(self):
        near = _chain(20)
        far = _chain(60, forward=123).iloc[1:-1]
        result = estimate_implied_variance(_combine(far, near))
        expected = estimate_implied_variance(near.iloc[1:-1], tenor_days=20)
        assert result["lower_strike_ratio"] == pytest.approx(0.9)
        assert result["upper_strike_ratio"] == pytest.approx(1.1)
        assert result["far_weight"] == pytest.approx(0.25)
        assert result["total_variance"] == pytest.approx(expected["total_variance"])

    def test_forward_interpolation_is_explicit(self):
        result = estimate_implied_variance(_chain().drop(index=2))
        assert result["expiries"][0]["forward_interpolated"]

    @pytest.mark.parametrize("tenor", [0, 29.99, 30.01, 800, np.nan])
    def test_no_extrapolation(self, tenor):
        with pytest.raises(ValidationError, match="tenor_days"):
            estimate_implied_variance(_chain(), tenor_days=tenor)


@pytest.mark.parametrize(
    "function", [analyze_implied_distribution, estimate_implied_variance]
)
def test_a_nonconvex_slice_cannot_supply_probabilities_or_variance(function):
    chain = _chain()
    chain.loc[2, ["bid", "mid", "ask"]] *= 2
    with pytest.raises(ValidationError, match="butterfly"):
        function(chain)


@pytest.mark.parametrize(
    "function",
    [analyze_implied_distribution, estimate_implied_variance, screen_option_contracts],
)
def test_unpublished_rows_cannot_enter_any_of_the_tools(function):
    chain = _chain()
    chain.loc[0, "available_time"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValidationError, match="available_time"):
        function(chain)


@pytest.mark.parametrize(
    "tool",
    [
        "analyze_implied_distribution",
        "estimate_implied_variance",
        "screen_option_contracts",
    ],
)
def test_derivatives_dispatch_and_schema(tool, tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    ref = handoff.publish(_chain(), "option_chain", "strike", "quotes")
    runtime = resolve("derivatives")
    assert tool in runtime
    result = runtime.dispatch(tool, {"chain_ref": ref})
    assert result["n_quotes"] == 5
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValidationError, match="option_chain"):
        runtime.dispatch(tool, {"chain_ref": "a"})
