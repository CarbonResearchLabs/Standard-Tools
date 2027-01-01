"""Known session histories for liquidity screens and their published panels."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import handoff, resolve
from standard_quant_tools.backtest.liquidity import amihud_illiquidity
from standard_quant_tools.equity import _bars, equity_liquidity
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.calendar import calendar_available
from standard_quant_tools.modeling.features.base import FeatureContext
from standard_quant_tools.modeling.features.liquidity import dollar_volume


def _tape(prices, shares):
    return pd.DataFrame(
        {"Close": prices, "Volume": shares},
        index=pd.bdate_range("2025-01-06", periods=len(prices)),
    )


def test_missing_session_breaks_returns_zero_volume_counts_in_adv():
    tape = _tape([10, np.nan, 11, 11, 12], [100, np.nan, 100, 0, 100])
    metrics = equity_liquidity(tape, symbol="A", window=5)
    last = metrics.iloc[-1]
    assert last.observed_sessions == 4
    assert last.return_sessions == 2
    assert last.amihud_sessions == 1
    assert last.adv == pytest.approx((1000 + 1100 + 1200) / 4)
    assert last.amihud == pytest.approx((12 / 11 - 1) / 1200 * 1e6)
    assert last.zero_volume_fraction == 0.25
    assert last.zero_return_fraction == 0.5
    assert last.coverage == 0.8
    assert last.eligible and last.available and last.reasons == ""
    assert not metrics.iloc[3].available
    assert "zero_volume" in metrics.iloc[3].reasons
    assert metrics.iloc[:-1].adv.isna().all()
    assert not metrics.iloc[:-1].eligible.any()


def test_complete_windows_match_the_existing_single_name_features():
    dates = 100
    rng = np.random.default_rng(584)
    tape = _tape(rng.uniform(95, 110, dates), rng.integers(100, 500, dates))
    result = equity_liquidity(tape, symbol="A")
    adv = dollar_volume(tape, FeatureContext())
    amihud = amihud_illiquidity(
        tape.Close.pct_change(fill_method=None), tape.Close * tape.Volume
    )
    np.testing.assert_allclose(result.adv, adv, equal_nan=True)
    # The first window has 19 adjacent returns. This panel exposes the
    # denominator and still estimates a mean over those observations.
    assert result.iloc[19].amihud_sessions == 19
    np.testing.assert_allclose(result.amihud.iloc[20:], amihud.iloc[20:])


def test_screens_are_inclusive_and_multiple_failures_are_visible():
    tape = _tape([50, 50, 53], [1000, 0, 1000])
    last = equity_liquidity(tape, symbol="X", window=3).iloc[-1]
    thresholds = dict(
        min_price=last.close,
        min_coverage=1.0,
        min_adv=last.adv,
        max_zero_return_fraction=last.zero_return_fraction,
        max_zero_volume_fraction=last.zero_volume_fraction,
        max_amihud=last.amihud,
    )
    assert equity_liquidity(tape, symbol="X", window=3, **thresholds).iloc[-1].eligible
    strict = equity_liquidity(
        tape,
        symbol="X",
        window=3,
        min_price=55,
        min_adv=50000,
        max_zero_return_fraction=0,
        max_zero_volume_fraction=0,
        max_amihud=0,
    ).iloc[-1]
    assert strict.available and not strict.eligible
    assert set(strict.reasons.split("|")) == {
        "low_price",
        "low_adv",
        "excess_zero_return",
        "excess_zero_volume",
        "high_amihud",
    }


def test_no_usable_returns_cannot_pass_a_requested_impact_cap():
    tape = _tape([10, np.nan, 11], [100, 100, 200])
    last = equity_liquidity(
        tape,
        symbol="A",
        window=3,
        min_coverage=0.5,
        max_zero_return_fraction=0.8,
        max_amihud=1000,
    ).iloc[-1]
    assert not last.eligible and last.available
    assert np.isnan(last.amihud) and np.isnan(last.zero_return_fraction)
    assert set(last.reasons.split("|")) == {"no_amihud", "no_adjacent_returns"}


def test_previous_liquidity_does_not_make_a_missing_security_available_today():
    dates = pd.bdate_range("2024-06-10", periods=4)
    prices = pd.DataFrame({"A": [5, 6, 7, 8], "B": [30, 31, 32, 33]}, index=dates)
    shares = pd.DataFrame({"B": [10, 10, 10], "A": [11, 12, 13]}, index=dates[:-1])
    out = equity_liquidity(prices, shares, window=4, min_coverage=0.5)
    assert out.iloc[-1].adv == pytest.approx(310.0)
    assert out.iloc[-2].adv == pytest.approx((55 + 72 + 91) / 3)
    assert not out.iloc[-1].eligible
    assert not out.iloc[-1].available
    assert out.iloc[-1].reasons == "missing_volume"


@pytest.mark.skipif(not calendar_available(), reason="optional exchange calendar")
def test_calendar_inserts_market_wide_gaps_and_extends_to_an_absent_cutoff():
    tape = pd.DataFrame(
        {"close": [10, 11, 12], "volume": [100, 200, 300], "entity": ["A"] * 3},
        index=pd.DatetimeIndex(
            ["2024-07-03", "2024-07-05", "2024-07-09"], tz="Asia/Tokyo"
        ),
    )
    panel = equity_liquidity(tape, window=3, as_of="2024-07-10", calendar="XNYS")
    assert panel.date.dt.strftime("%Y-%m-%d").tolist() == [
        "2024-07-03",
        "2024-07-05",
        "2024-07-08",
        "2024-07-09",
        "2024-07-10",
    ]
    assert panel.available.tolist() == [True, True, False, True, False]
    assert panel.iloc[-1].return_sessions == 0
    assert panel.iloc[-1].coverage == pytest.approx(1 / 3)
    assert "low_coverage" in panel.iloc[-1].reasons
    invalid = tape.copy()
    invalid.index = pd.to_datetime(["2024-07-03", "2024-07-04", "2024-07-09"])
    with pytest.raises(ValidationError, match="non-session"):
        equity_liquidity(invalid, calendar="XNYS")


def test_later_listing_and_prints_cannot_change_a_cutoff_or_prior_values():
    tape = _tape([10, 11, 12, 11, 10, 10000], [20, 30, 40, 50, 60, 1e8]).assign(
        entity="A"
    )
    appended = pd.concat([tape, tape.iloc[-1:].assign(entity="B")]).sample(
        frac=1, random_state=1
    )
    alone = equity_liquidity(tape.iloc[:5], window=3)
    limited = equity_liquidity(appended, window=3, as_of="2025-01-10")
    pd.testing.assert_frame_equal(alone, limited, check_exact=True)
    full = equity_liquidity(appended, window=3)
    prefix = full.loc[(full.entity == "A") & (full.date < tape.index[-1])]
    pd.testing.assert_frame_equal(
        alone, prefix.reset_index(drop=True), check_exact=True
    )


def test_dollar_turnover_is_invariant_to_a_matched_split_adjustment():
    bars = _tape([30, 33, 32, 32], [90, 105, 180, 250])
    split = bars.assign(Close=bars.Close / 2, Volume=bars.Volume * 2)
    pre = equity_liquidity(bars, symbol="A", window=3)
    post = equity_liquidity(split, symbol="A", window=3)
    pd.testing.assert_frame_equal(
        pre.drop(columns="close"), post.drop(columns="close"), check_exact=True
    )


def test_sparse_input_cannot_silently_materialize_a_quadratic_grid(monkeypatch):
    bars = _tape([10, 11, 12], [10, 12, 20]).assign(entity=["A", "B", "C"])
    monkeypatch.setattr(_bars, "MAX_PANEL_CELLS", 8)
    with pytest.raises(ValidationError, match="smaller panels"):
        equity_liquidity(bars, window=2)


@pytest.mark.parametrize("date_column", [True, False])
def test_numeric_date_inside_mixed_object_labels_is_not_a_timestamp(date_column):
    tape = _tape([10, 11], [20, 30]).assign(entity="A")
    labels = pd.Index(["2025-03-03", 1741046400000000000], dtype=object)
    if date_column:
        tape["date"] = labels
    else:
        tape.index = labels
    with pytest.raises(ValidationError, match="date index"):
        equity_liquidity(tape, window=2)


def test_variable_session_closes_are_preserved_with_an_explicit_warning():
    tape = _tape([10, 11], [20, 30]).assign(entity="A")
    tape.index = pd.DatetimeIndex(
        ["2024-07-03 13:00", "2024-07-05 16:00"], tz="America/New_York"
    )
    with pytest.warns(UserWarning, match="completed session"):
        panel = equity_liquidity(tape, window=2)
    assert panel.date.tolist() == list(pd.to_datetime(["2024-07-03", "2024-07-05"]))
    assert panel.iloc[-1].adv == pytest.approx(265.0)


@pytest.mark.parametrize(
    "options",
    [
        {"window": 0},
        {"window": True},
        {"window": 2.5},
        {"max_amihud": np.inf},
        {"min_adv": np.nan},
        {"min_price": -1},
        {"max_zero_return_fraction": 1.1},
        {"min_coverage": False},
        {"max_zero_volume_fraction": -0.01},
        {"as_of": "2025-01-06T12:00"},
        {"as_of": "2021-02-28"},
    ],
)
def test_invalid_parameters_refused(options):
    with pytest.raises(ValidationError):
        equity_liquidity(_tape([1, 2], [10, 20]), symbol="A", **options)


@pytest.mark.parametrize(
    "column,bad",
    [
        ("Close", 0.0),
        ("Close", np.inf),
        ("Volume", -1),
        ("Volume", np.inf),
        ("Volume", True),
        ("Close", "bad"),
    ],
)
def test_invalid_measurements_refused(column, bad):
    tape = _tape([1, 2], [10, 20])
    tape[column] = bad
    with pytest.raises(ValidationError):
        equity_liquidity(tape, symbol="A")


def test_invalid_keys_and_intraday_bars_refused():
    tape = _tape([1, 2], [10, 20])
    with pytest.raises(ValidationError, match="symbol"):
        equity_liquidity(tape)
    with pytest.raises(ValidationError, match="missing entity"):
        equity_liquidity(tape.assign(entity=["A", None]))
    with pytest.raises(ValidationError, match="conflicts"):
        equity_liquidity(tape.assign(entity=["A", "B"]), symbol="A")
    with pytest.raises(ValidationError, match="date index"):
        equity_liquidity(tape.reset_index(drop=True), symbol="A")
    with (
        pytest.warns(UserWarning, match="vary"),
        pytest.raises(ValidationError, match="intraday"),
    ):
        equity_liquidity(
            tape.set_axis(pd.date_range("2025-01-06", periods=2, freq="h")), symbol="A"
        )
    with pytest.raises(ValidationError, match="same entities"):
        equity_liquidity(tape[["Close"]], tape[["Volume"]])


def test_dispatch_publishes_mask_and_only_scores_eligible_observations(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    a = _tape([10, 11, 12], [100, 200, 300]).assign(entity="A")
    b = _tape([10, 11, 12], [10, 20, 0]).assign(entity="B")
    raw = handoff.publish(
        pd.concat([a, b]), kind="price_panel", run_id="test", name="prices"
    )
    runtime = resolve("equity")
    args = dict(
        price_panel_ref=raw, run_id="screen", name="names", window=2, min_adv=200
    )
    result = runtime.dispatch("compute_equity_liquidity", args)
    assert result["n_eligible"] == 1 and result["n_available"] == 1
    assert result["rejected_by_reason"] == {"low_adv": 1, "zero_volume": 1}
    assert result["leaders"] == ["A"]
    frame = handoff.resolve(result["metrics_ref"], expect="equity_liquidity")
    assert len(frame) == 6
    scores = handoff.resolve(result["scores_ref"], expect="score_panel")
    assert scores == {"A": {"2025-01-07": 1600.0, "2025-01-08": 2900.0}}
    eligibility = handoff.resolve(result["eligibility_ref"], expect="score_panel")
    assert eligibility["A"] == {"2025-01-06": 0.0, "2025-01-07": 1.0, "2025-01-08": 1.0}
    assert set(eligibility["B"].values()) == {0}
    with pytest.raises(ValidationError, match="already"):
        runtime.dispatch("compute_equity_liquidity", args)
    with pytest.raises(ValidationError, match="price_panel"):
        runtime.dispatch(
            "compute_equity_liquidity",
            {**args, "price_panel_ref": result["metrics_ref"]},
        )


def test_no_qualifiers_preserves_diagnostics_without_an_empty_score_reference(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    bars = _tape([10, 11, 12], [100, 200, 300])
    raw = handoff.publish(bars, kind="price_panel", run_id="bars", name="single")
    response = resolve("equity").dispatch(
        "compute_equity_liquidity",
        dict(price_panel_ref=raw, symbol="X", run_id="test", name="empty"),
    )
    assert response["scores_ref"] is None
    assert response["rejected_by_reason"] == {"insufficient_history": 1}
    assert response["n_eligible"] == 0
    assert len(handoff.resolve(response["metrics_ref"])) == 3


@pytest.mark.parametrize("bad", [True, np.bool_(False), 2 + 3j, np.complex128(1 + 0j)])
def test_mixed_object_prices_cannot_hide_nonreal_values(bad):
    bars = _tape([10, 11, 12], [10, 12, 20])
    column = next(c for c in bars.columns if c.lower() == "close")
    bars[column] = np.array([10.0, bad, 12.0], dtype=object)
    with pytest.raises(ValidationError, match="real numbers"):
        equity_liquidity(bars, window=2, symbol="ABC")


def test_zero_volume_does_not_move_price_impact_to_the_following_day():
    from standard_quant_tools.analysis.microstructure_estimators import (
        amihud_illiquidity as estimate,
    )
    from standard_quant_tools.modeling.features.registry import get_feature

    close = np.full(80, 100.0)
    close[-3:] = 120.0
    close[-1] = 118.0
    volume = np.full(80, 10000.0)
    volume[-3] = 0.0
    tape = _tape(close, volume)
    estimate_result = estimate(tape, window=20)
    panel = equity_liquidity(tape, window=20, symbol="A")
    modeled = get_feature("volume.amihud_illiquidity").fn(
        tape, FeatureContext(), period=20
    )
    moved = abs(118 / 120 - 1) * 1e6 / (118 * 10000.0)
    # Aggregate uses the last 20 valid observations. The two session-based
    # estimates have 19 observations and the backtest needs all 20.
    assert estimate_result["current_illiquidity"] == pytest.approx(moved / 20)
    assert estimate_result["n_observations"] == 78
    assert panel.iloc[-1].amihud == pytest.approx(moved / 19)
    assert modeled.iloc[-1] == pytest.approx(moved / 19)
    assert np.isnan(
        amihud_illiquidity(
            tape.Close.pct_change(fill_method=None), tape.Close * tape.Volume
        ).iloc[-1]
    )


def test_missing_close_never_bridges_sessions_in_the_impact_summary():
    from standard_quant_tools.analysis.microstructure_estimators import (
        amihud_illiquidity as estimate,
    )

    tape = _tape([100.0] * 40 + [np.nan] + [110.0] * 39, [1e5] * 80)
    summary = estimate(tape)
    assert summary["n_observations"] == 77
    assert summary["mean_illiquidity"] == 0.0
