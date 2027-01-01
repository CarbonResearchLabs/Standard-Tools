"""Model-free interpolation checks with known synthetic variance curves."""

import math

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.analysis import analyze_option_surface
from standard_quant_tools.error import ValidationError

CUTOFF = pd.Timestamp("2025-03-10 15:00:00", tz="America/New_York")


def _slice(days, iv, *, x=(-0.05, 0.0, 0.05), forward=100.0):
    grid = np.asarray(x)
    return pd.DataFrame(
        {
            "underlying": "XYZ",
            "as_of": CUTOFF,
            "expiry": CUTOFF + pd.Timedelta(days=days),
            "time_to_expiry": days / 365.0,
            "strike": forward * np.exp(grid),
            "is_call": grid >= 0,
            "forward": forward,
            "log_moneyness": grid,
            "mid_iv": iv,
            "status": "ok",
        }
    )


def _chain(*slices):
    return pd.concat(slices, ignore_index=True)


class TestTheInterpolation:
    def test_time_is_linear_in_total_variance_at_fixed_forward_moneyness(self):
        # The front and back expiries have disjoint absolute strike ranges.
        # A fixed-strike interpolation cannot recover this surface.
        chain = _chain(_slice(10, 0.20, forward=78), _slice(40, 0.32, forward=123))
        saved = chain.copy(deep=True)
        result = analyze_option_surface(chain, tenors_days=[40, 20, 10])
        pd.testing.assert_frame_equal(chain, saved)
        features = result["features"]
        assert features.shape == (1, 23)
        row = features.iloc[0]
        assert row.log_moneyness_step == 0.05
        assert row.as_of == CUTOFF.tz_convert("UTC")
        assert row.underlying == "XYZ"
        assert row.atm_iv_10d == pytest.approx(0.2)
        assert row.atm_iv_40d == pytest.approx(0.32)
        total = (2 * 10 * 0.20**2 + 40 * 0.32**2) / (3 * 365)
        expected = math.sqrt(total * 365 / 20)
        assert row.atm_total_variance_20d == pytest.approx(total)
        assert row.atm_iv_20d == pytest.approx(expected)
        assert row.atm_term_slope_10d_20d == pytest.approx((expected - 0.2) * 36.5)
        assert row.atm_term_slope_20d_40d == pytest.approx((0.32 - expected) * 18.25)
        assert [s["tenor_days"] for s in result["tenors"]] == [10, 20, 40]

    def test_recover_known_first_and_second_differences(self):
        x = np.array([-0.1, 0.0, 0.1])
        iv = 0.25 - 0.3 * x + 1.5 * x**2
        result = analyze_option_surface(
            _slice(30, iv, x=x), tenors_days=[30], log_moneyness_step=0.1
        )
        tenor = result["tenors"][0]
        assert tenor["skew"] == pytest.approx(-0.3)
        assert tenor["curvature"] == pytest.approx(3)
        assert tenor["status"] == "ok"

    def test_interpolation_between_strikes_uses_total_variance(self):
        chain = _slice(30, [0.4, 0.2], x=(-0.2, 0.1))
        row = analyze_option_surface(chain)["features"].iloc[0]
        assert row.atm_iv_30d == pytest.approx(math.sqrt((0.4**2 + 2 * 0.2**2) / 3))
        assert row.left_iv_30d == pytest.approx(math.sqrt((0.4**2 + 0.2**2) / 2))
        assert row.right_iv_30d == pytest.approx(math.sqrt((0.4**2 + 5 * 0.2**2) / 6))

    def test_fractional_day_expiries_are_not_rounded(self):
        chain = _chain(_slice(29.75, 0.2), _slice(30.25, 0.3))
        result = analyze_option_surface(chain, tenors_days=[30])
        expected = math.sqrt((0.2**2 * 29.75 + 0.3**2 * 30.25) / 60)
        assert result["tenors"][0]["atm_iv"] == pytest.approx(expected)

    def test_no_extrapolation_or_bridging_across_missing_wings(self):
        chain = _chain(
            _slice(10, 0.2),
            _slice(30, 0.24, x=(-0.1, 0.0)),
            _slice(60, 0.28),
        )
        result = analyze_option_surface(chain, tenors_days=[5, 10, 20, 30, 45, 60, 61])
        assert [s["status"] for s in result["tenors"]] == [
            "outside_expiries",
            "ok",
            "missing_wing",
            "missing_wing",
            "missing_wing",
            "ok",
            "outside_expiries",
        ]
        row = result["features"].iloc[0]
        assert pd.isna(row.right_iv_20d) and pd.isna(row.curvature_45d)
        assert pd.isna(row.atm_term_slope_5d_10d)
        assert result["tenors"][3]["skew"] is None
        assert result["tenors"][-1]["atm_iv"] is None
        assert result["tenors"][2]["left_iv"] > 0

    def test_a_single_exact_atm_mark_is_not_a_smile(self):
        result = analyze_option_surface(_slice(30, 0.25, x=(0.0,)), tenors_days=[30])
        assert result["tenors"][0]["atm_iv"] == pytest.approx(0.25)
        assert result["tenors"][0]["status"] == "missing_wing"
        assert result["diagnostics"]["quoted"]["butterflies_checked"] == 0
        assert result["diagnostics"]["calendar_pairs"] == 0

    def test_disjoint_expiry_support_cannot_rescue_a_missing_atm(self):
        chain = _chain(_slice(30, 0.25), _slice(90, 0.30, x=(0.1, 0.2)))
        result = analyze_option_surface(chain)
        assert result["diagnostics"]["calendar_pairs_without_overlap"] == 1
        assert result["tenors"][1]["status"] == "missing_atm"
        assert result["tenors"][2]["atm_iv"] is None
        with pytest.raises(ValidationError, match="ATM support"):
            analyze_option_surface(chain, tenors_days=[60])


class TestCurveDiagnostics:
    def test_calendar_violation_off_the_requested_grid_is_reported(self):
        near = _slice(30, 0.2)
        far = _slice(60, [0.2, 0.2, 0.1, 0.2], x=(-0.05, 0.0, 0.025, 0.05))
        result = analyze_option_surface(_chain(near, far))
        diagnostics = result["diagnostics"]
        assert diagnostics["calendar_violations"] == 1
        assert diagnostics["calendar_knots_checked"] == 4
        assert diagnostics["worst_calendar"]["log_moneyness"] == pytest.approx(0.025)
        assert diagnostics["worst_calendar"]["variance_change"] == pytest.approx(
            (60 * 0.1**2 - 30 * 0.2**2) / 365
        )
        assert any("consistency" in line for line in result["warnings"])

    def test_calendar_variance_increasing_while_iv_falls_is_allowed(self):
        result = analyze_option_surface(_chain(_slice(30, 0.23), _slice(60, 0.20)))
        diagnostics = result["diagnostics"]
        assert diagnostics["calendar_violations"] == 0
        assert diagnostics["quoted"]["vertical_violations"] == 0
        assert diagnostics["quoted"]["butterfly_violations"] == 0

    def test_nonconvex_irregular_slice_is_flagged_without_repair(self):
        chain = _slice(30, [0.2, 1.0, 0.2], x=(-0.08, 0.0, 0.09))
        result = analyze_option_surface(chain)
        diag = result["diagnostics"]
        assert diag["quoted"]["butterfly_violations"] == 1
        assert diag["quoted"]["vertical_violations"] == 2
        assert diag["interpolated"]["butterfly_violations"] == 1
        assert result["features"].iloc[0].atm_iv_30d == pytest.approx(1)

    def test_out_of_the_money_side_wins_and_duplicated_sides_get_one_vote(self):
        puts = _slice(30, [0.3, 0.24, 0.7]).assign(is_call=False)
        calls = _slice(30, [0.9, 0.2, 0.21]).assign(is_call=True)
        extra = calls.iloc[[1]].assign(mid_iv=0.24)
        bad = puts.assign(status="crossed", mid_iv=np.nan)
        chain = _chain(calls, bad, extra, puts)
        result = analyze_option_surface(chain, tenors_days=[30])
        assert result["excluded_quotes"] == 3
        assert result["paired_strikes"] == 3
        assert result["duplicate_side_quotes"] == 1
        row = result["features"].iloc[0]
        assert row.left_iv_30d == pytest.approx(0.3)
        assert row.atm_iv_30d == pytest.approx((0.24 + (0.2 + 0.24) / 2) / 2)
        assert row.right_iv_30d == pytest.approx(0.21)
        other = analyze_option_surface(
            chain.sample(frac=1, random_state=73), tenors_days=[30]
        )
        pd.testing.assert_frame_equal(other["features"], result["features"])

    def test_american_approximation_must_be_explicit_and_is_disclosed(self):
        chain = _slice(30, 0.2).assign(exercise_style="american")
        with pytest.raises(ValidationError, match="approximation"):
            analyze_option_surface(chain)
        result = analyze_option_surface(chain.assign(european_approximation=True))
        assert result["american_proxies"] == 3
        assert any("American" in line for line in result["warnings"])


@pytest.mark.parametrize(
    "field,bad",
    [
        ("underlying", "Other"),
        ("as_of", CUTOFF + pd.Timedelta(seconds=1)),
        ("time_to_expiry", 0.5),
        ("mid_iv", np.inf),
        ("strike", -0.1),
        ("log_moneyness", 1.5),
        ("forward", 1.0),
    ],
)
def test_inconsistent_chain_is_not_a_snapshot(field, bad):
    chain = _slice(30, 0.2)
    chain.loc[1, field] = bad
    with pytest.raises(ValidationError):
        analyze_option_surface(chain)


@pytest.mark.parametrize(
    "field", ["available_time", "quote_time", "definition_available_time"]
)
def test_no_future_quotes_or_contract_updates(field):
    chain = _slice(30, 0.2)
    chain[field] = CUTOFF + pd.Timedelta(nanoseconds=1)
    with pytest.raises(ValidationError, match=field):
        analyze_option_surface(chain)


@pytest.mark.parametrize(
    "tenors", [[], [0], [True], [7.25], [30, 30], list(range(1, 26))]
)
def test_only_distinct_bounded_whole_calendar_days(tenors):
    with pytest.raises(ValidationError, match="tenors_days"):
        analyze_option_surface(_slice(30, 0.2), tenors_days=tenors)


@pytest.mark.parametrize("step", [False, 0, -0.05, 1e-8, np.inf, np.nan])
def test_ill_conditioned_or_invalid_wings_refused(step):
    with pytest.raises(ValidationError, match="log_moneyness_step"):
        analyze_option_surface(_slice(30, 0.2), log_moneyness_step=step)
