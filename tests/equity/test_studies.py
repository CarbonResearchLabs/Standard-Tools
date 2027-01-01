"""Cross-sectional participation, dated changes in sector leaders and earnings paths."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import handoff, resolve
from standard_quant_tools.equity import (
    analyze_earnings_drift,
    analyze_market_breadth,
    measure_sector_rotation,
)
from standard_quant_tools.error import ValidationError


def _prices():
    return pd.DataFrame(
        {
            "A": [5, 6, 7, 8, 9],
            "B": [7, 6, 5, 4, 3],
            "C": [11, 11, 11, 11, 11],
            "D": [10, 20, np.nan, 21, 22],
        },
        index=pd.bdate_range("2024-01-08", periods=5),
    )


def test_breadth_has_independent_denominators():
    prices = _prices()
    result = analyze_market_breadth(
        prices, trend_window=3, high_window=3, thrust_window=2
    )
    row = result.iloc[-1]
    assert row.return_count == 4
    assert (row.advancers, row.decliners, row.unchanged) == (2, 1, 1)
    assert row.advance_fraction == 0.5
    assert (row.trend_count, row.breakout_count) == (3, 3)
    assert row.above_trend_fraction == pytest.approx(1 / 3)
    assert (row.new_highs, row.new_lows) == (1, 1)
    assert result.iloc[-2].return_count == 3
    assert result.iloc[0].return_count == 0 and np.isnan(
        result.iloc[0].advance_fraction
    )
    assert np.isnan(result.iloc[1].above_trend_fraction)
    assert row.advance_decline_line == 2


def test_breadth_mask_and_cutoff_are_causal():
    prices = _prices()
    mask = pd.DataFrame(
        {"A": [1, 1, 1, 1, 0], "C": [1, 1, 1, 1, 1]}, index=prices.index
    )
    result = analyze_market_breadth(
        prices, eligibility=mask, trend_window=3, high_window=2
    )
    assert result.iloc[-1].return_count == 1
    assert result.iloc[-1].unchanged == 1
    assert result.iloc[-1].advance_fraction == 0
    new = prices.copy()
    new.iloc[-1] = 1e10
    prefix = analyze_market_breadth(
        new, eligibility=mask, trend_window=3, high_window=2, as_of="2024-01-11"
    )
    pd.testing.assert_frame_equal(prefix, result.iloc[:-1], check_freq=False)
    with pytest.raises(ValidationError, match="binary"):
        analyze_market_breadth(prices, eligibility=mask * 0.5)


def test_breadth_thrust_needs_a_real_crossing_after_a_low():
    prices = pd.DataFrame(
        {"A": [4, 3, 2, 3, 4, 4, 5, 6]}, index=pd.bdate_range("2025-02-03", periods=8)
    )
    out = analyze_market_breadth(
        prices, thrust_window=2, thrust_low=0.25, thrust_high=0.6
    )
    assert out.thrust.tolist() == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert out.iloc[3].oscillator == pytest.approx(2 / 3)
    assert np.isnan(out.iloc[5].oscillator)
    assert np.isnan(out.iloc[6].oscillator)
    assert out.iloc[7].oscillator == 1
    with pytest.raises(ValidationError, match="thrust_low"):
        analyze_market_breadth(prices, thrust_low=0.9)


def _returns():
    return pd.DataFrame(
        {"A": [0.10, 0.10, 0, 0, 0], "B": [0.0, 0.0, 0.2, 0.2, 0.2], "MKT": [0.01] * 5},
        index=pd.bdate_range("2024-01-08", periods=5),
    )


def test_rotation_compounds_constituent_returns_and_excludes_benchmark():
    out = measure_sector_rotation(
        _returns(),
        groups={"A": "Tech", "B": "Health", "MKT": "Tech"},
        benchmark="MKT",
        window=2,
        min_members=1,
    )
    last = out.loc["2024-01-09"].set_index("sector")
    assert last.loc["Tech", "members"] == 1
    assert last.loc["Tech", "excess_return"] == pytest.approx(1.1**2 - 1.01**2)
    assert last.loc["Tech", "rank"] == 1 and last.loc["Health", "rank"] == 2
    assert last.loc["Tech", "advance_fraction"] == 1
    assert not last.new_leader.any()
    changed = out.loc[out.new_leader]
    assert list(changed.sector) == ["Health"]
    assert changed.index[0] == pd.Timestamp("2024-01-10")
    assert changed.iloc[0].rank_change == 1


def test_sector_labels_wait_for_effect_and_publication_and_removals():
    def change(entity, sector, effective, available):
        return dict(
            entity=entity,
            sector=sector,
            effective_date=effective,
            available_date=available,
        )

    history = [
        change("A", "Tech", "2024-01-08", "2024-01-05"),
        change("B", "Health", "2024-01-08", "2024-01-05"),
        change("A", "Health", "2024-01-09", "2024-01-10"),
        change("A", "Tech", "2024-01-08", "2024-01-11"),
        change("B", None, "2024-01-12", "2024-01-05"),
    ]
    opts = dict(benchmark="MKT", window=2, min_members=1)
    result = measure_sector_rotation(_returns(), sector_history=history[::-1], **opts)
    health = result[result.sector == "Health"]
    assert health.members.tolist() == [1, 1, 1, 2, 1]
    assert health.daily_return.iloc[3] == pytest.approx(0.1)
    assert not np.isfinite(result[result.sector == "Tech"].daily_return.iloc[-1])
    prefix = measure_sector_rotation(
        _returns(), sector_history=history[:2], as_of="2024-01-10", **opts
    )
    pd.testing.assert_frame_equal(prefix, result.loc[:"2024-01-10"])
    with pytest.raises(ValidationError, match="Duplicate"):
        measure_sector_rotation(
            _returns(), sector_history=history + history[:1], **opts
        )
    with pytest.raises(ValidationError, match="exactly"):
        measure_sector_rotation(_returns(), groups={}, sector_history=history, **opts)


def test_sector_returns_use_previous_close_eligibility_and_require_complete_windows():
    returns = _returns()
    mask = pd.DataFrame({"A": [1, 0, 1, 1, 1], "B": [1] * 5}, index=returns.index)
    result = measure_sector_rotation(
        returns,
        groups={"A": "A", "B": "B"},
        benchmark="MKT",
        window=2,
        min_members=1,
        eligibility=mask,
    )
    a = result[result.sector == "A"]
    assert a.members.tolist() == [0, 1, 0, 1, 1]
    assert a.iloc[1].daily_return == 0.1
    assert a.window_return.notna().tolist() == [False, False, False, False, True]


def test_new_sector_name_is_hidden_until_its_first_effective_session():
    history = [
        dict(
            entity="A",
            sector="Tech",
            effective_date="2024-01-08",
            available_date="2024-01-05",
        ),
        dict(
            entity="A",
            sector="Health",
            effective_date="2024-01-09",
            available_date="2024-01-10",
        ),
    ]
    prices = _returns()
    prices.loc["2024-01-11", "A"] = np.nan
    options = dict(sector_history=history, min_members=1, window=2)
    result = measure_sector_rotation(prices, **options)
    prefix = measure_sector_rotation(prices, as_of="2024-01-10", **options)
    pd.testing.assert_frame_equal(prefix, result.loc[:"2024-01-10"])
    health = result[result.sector == "Health"]
    assert health.index[0] == pd.Timestamp("2024-01-11")
    assert health.members.tolist() == [0, 1]
    assert result[result.sector == "Tech"].members.tolist() == [1, 1, 1, 0, 0]


def _earnings():
    dates = pd.bdate_range("2024-01-01", periods=50)
    returns = pd.DataFrame(0.0, index=dates, columns=["A", "B", "MKT"])
    returns.iloc[25:29, 0] = [0.05, 0.03, -0.01, 0.04]
    returns.iloc[25:29, 1] = [-0.06, -0.01, -0.02, -0.01]
    events = [
        dict(ticker="A", date="2024-02-02", timing="after_close", surprise=0.2),
        dict(ticker="B", date="2024-02-05", timing="before_open", surprise=-0.2),
    ]
    return returns, events


def test_earnings_drift_separates_reaction_from_realized_post_event_returns():
    returns, events = _earnings()
    report = analyze_earnings_drift(returns, events, benchmark="MKT", horizons=[3, 1])
    panel = report["events"]
    assert panel.index.tolist() == [pd.Timestamp("2024-02-05")] * 2
    assert panel.bucket.tolist() == ["positive", "negative"]
    assert panel.reaction.tolist() == pytest.approx([0.05, -0.06])
    assert panel.post_car_1.tolist() == pytest.approx([0.03, -0.01])
    assert panel.post_car_3.tolist() == pytest.approx([0.06, -0.04])
    assert panel.window_end.tolist() == [pd.Timestamp("2024-02-08")] * 2
    assert any("CLUSTERING" in w for w in report["warnings"])


def test_unknown_release_time_is_conservative_and_incomplete_events_are_counted():
    returns, events = _earnings()
    events[0].pop("timing")
    events.append(dict(events[0], date="2024-02-06", timing="before_open"))
    report = analyze_earnings_drift(
        returns,
        events,
        benchmark="MKT",
        horizons=[1, 3],
        as_of="2024-02-08",
        neutral_band=0.2,
    )
    assert report["events"].bucket.tolist() == ["inline", "inline"]
    assert report["events"].index[0] == pd.Timestamp("2024-02-05")
    assert len(report["skipped"]) == 1
    assert report["skipped"][0]["date"] == "2024-02-06"
    assert any("Unknown" in w for w in report["warnings"])


@pytest.mark.parametrize(
    "options",
    [
        {"horizons": []},
        {"horizons": [0]},
        {"horizons": [2, 2]},
        {"neutral_band": -0.01},
        {"as_of": "2024-02-05"},
        {"min_estimation": 251},
        {"model": "invalid"},
    ],
)
def test_drift_refusals(options):
    returns, events = _earnings()
    with pytest.raises(ValidationError):
        analyze_earnings_drift(returns, events, benchmark="MKT", **options)


def test_runtime_publications_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    runtime = resolve("equity")
    prices = handoff.publish(_prices(), kind="price_panel", run_id="eq", name="price")
    returns = handoff.publish(
        _returns(), kind="returns_panel", run_id="eq", name="returns"
    )
    result = runtime.dispatch(
        "analyze_market_breadth",
        dict(
            price_panel_ref=prices,
            run_id="eq",
            name="breadth",
            trend_window=3,
            high_window=3,
        ),
    )
    assert result["return_count"] == 4 and result["oscillator"] is None
    assert handoff.resolve(result["breadth_ref"], expect="analytic_frame").shape[0] == 5
    rotation = runtime.dispatch(
        "measure_sector_rotation",
        dict(
            returns_ref=returns,
            run_id="eq",
            name="sectors",
            window=2,
            min_members=1,
            groups={"A": "Tech", "B": "Health"},
            benchmark="MKT",
        ),
    )
    assert rotation["leadership_changes"] == 1
    scores = handoff.resolve(rotation["scores_ref"], expect="score_panel")
    assert scores["Tech"]["2024-01-09"] == pytest.approx(1.1**2 - 1.01**2)
    assert len(handoff.resolve(rotation["rotation_ref"], expect="analytic_frame")) == 10
    outcomes, events = _earnings()
    ref = handoff.publish(outcomes, kind="returns_panel", run_id="eq", name="earnings")
    drift = runtime.dispatch(
        "analyze_earnings_drift",
        dict(
            returns_ref=ref,
            run_id="eq",
            name="reaction",
            benchmark="MKT",
            events=events,
            horizons=[1, 3],
        ),
    )
    assert drift["buckets"]["positive"]["mean_post_car"]["post_car_3"] == pytest.approx(
        0.06
    )
    assert drift["n_events"] == drift["n_used"] == 2
    assert len(handoff.resolve(drift["events_ref"], expect="analytic_frame")) == 2
