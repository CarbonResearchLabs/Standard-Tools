"""
A daily equity bar is a session, and a model is scored on the feed it was
trained on -- the two things a real Databento panel got wrong.

Measured on Nasdaq's own tape for 2019-2025 (see the CHANGELOG entry of
2026-12-11): AAPL's daily history carried 113 Saturday bars and a bar on
Thanksgiving 2020, each a few thousand shares of the previous evening's
after-hours trading, filed under the next UTC date because the venue
tape's daily bar is a UTC day. Built into a modeling panel they were 5% of
its rows, every one a "session" with a volume surprise near -8.5 standard
deviations, and every five-bar label that spanned one covered four real
sessions.

And which feed answers a daily window depends on where it STARTS: one
opening before the summary feed's first date is served whole by a venue
tape, one opening after it by the consolidated summary -- about three
times the volume and the session's own close. A model trained from 2019
and scored on the last 400 days was fed the other tape.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.data import bar_hygiene
from standard_quant_tools.data.bar_hygiene import (
    OFF_SESSION_KEY,
    US_EQUITY,
    bar_warnings,
    drop_off_session_bars,
)
from standard_quant_tools.data.databento import FIXED_PRICE_SCALE
from standard_quant_tools.data.databento_provider import (
    _PINNED_BAR_FEED,
    pinned_bar_feed,
)
from standard_quant_tools.modeling.calendar import calendar_available

from .test_databento_provider import (
    BASIC,
    CONSOLIDATED,
    DEPTH,
    SINCE_2023,
    WIDE,
    StubClient,
    _provider,
)

SUMMARY = "EQUS.SUMMARY"
SINCE_2024_07 = ("2024-07-01T00:00:00+00:00", "2026-09-02T00:00:00+00:00")
ALL = {SUMMARY: SINCE_2024_07, CONSOLIDATED: SINCE_2023, BASIC: WIDE, DEPTH: WIDE}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Each test reads only the bars it fetched: the disk cache would
    otherwise hand one test's pinned answer to the next."""
    from standard_quant_tools.data import _cache as cache_module

    monkeypatch.setattr(cache_module, "_CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr("standard_quant_tools.data._retry.time.sleep", lambda s: None)
    for name in (
        "DATABENTO_DATASET",
        "DATABENTO_DEPTH_DATASET",
        "DATABENTO_OHLCV_DATASET",
    ):
        monkeypatch.delenv(name, raising=False)


def _daily(days) -> pd.DataFrame:
    index = pd.DatetimeIndex(pd.to_datetime(days))
    close = 100.0 + np.arange(len(index))
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.full(len(index), 1_000_000, dtype="int64"),
        },
        index=index,
    )


# Friday 2020-11-20 .. Monday 2020-11-30, with the tape's two fragments: the
# Saturday after a winter Friday and Thanksgiving (Thursday 2020-11-26).
WEEK = [
    "2020-11-20",
    "2020-11-21",  # Saturday: Friday's 19:00-20:00 New York prints
    "2020-11-23",
    "2020-11-24",
    "2020-11-25",
    "2020-11-26",  # Thanksgiving: Wednesday evening's prints
    "2020-11-27",
    "2020-11-30",
]


#: A holiday is known only to the optional exchange_calendars package; without
#: it a weekend is still caught (the fallback test below) and a holiday is not.
_needs_calendars = pytest.mark.skipif(
    not calendar_available(),
    reason="the optional exchange_calendars package is not installed here",
)


class TestADayWithNoSessionIsNotABar:
    @_needs_calendars
    def test_a_saturday_and_a_holiday_are_dropped_and_named(self):
        out = drop_off_session_bars(_daily(WEEK), "AAPL", US_EQUITY, provider="t")
        assert [d.date().isoformat() for d in out.index] == [
            "2020-11-20",
            "2020-11-23",
            "2020-11-24",
            "2020-11-25",
            "2020-11-27",
            "2020-11-30",
        ]
        assert out.attrs[OFF_SESSION_KEY] == ["2020-11-21", "2020-11-26"]

    def test_the_disclosure_reaches_a_tool_s_warnings(self):
        out = drop_off_session_bars(_daily(WEEK), "AAPL", US_EQUITY, provider="t")
        notes = bar_warnings(out, "AAPL")
        assert any("no session" in n and "2020-11-21" in n for n in notes)

    def test_a_frame_of_sessions_is_returned_untouched(self):
        sessions = _daily(["2020-11-20", "2020-11-23", "2020-11-24"])
        out = drop_off_session_bars(sessions, "AAPL", US_EQUITY, provider="t")
        assert out is sessions
        assert OFF_SESSION_KEY not in out.attrs

    def test_an_earlier_serving_s_disclosure_does_not_survive_a_clean_one(self):
        """The flag belongs to what this serving dropped: a frame that was
        already cleaned and is served again says nothing."""
        once = drop_off_session_bars(_daily(WEEK), "AAPL", US_EQUITY, provider="t")
        again = drop_off_session_bars(once, "AAPL", US_EQUITY, provider="t")
        assert OFF_SESSION_KEY not in again.attrs

    def test_without_a_calendar_a_weekend_is_still_caught(self, monkeypatch):
        """The optional calendar is what knows the holidays. Without it the
        weekday rule still drops the Saturday, and the holiday is kept
        rather than guessed at."""
        monkeypatch.setattr(bar_hygiene, "_exchange_calendar", lambda code: None)
        out = drop_off_session_bars(_daily(WEEK), "AAPL", US_EQUITY, provider="t")
        assert out.attrs[OFF_SESSION_KEY] == ["2020-11-21"]
        assert pd.Timestamp("2020-11-26") in out.index

    def test_a_date_outside_the_calendar_s_range_falls_back_to_the_weekday(self):
        """exchange_calendars builds about twenty years by default; a bar
        older than that is judged by the weekday rather than refused."""
        old = ["1990-01-05", "1990-01-06", "1990-01-08"]
        out = drop_off_session_bars(_daily(old), "AAPL", US_EQUITY, provider="t")
        assert out.attrs[OFF_SESSION_KEY] == ["1990-01-06"]


def _tape_week() -> pd.DataFrame:
    """The venue tape's answer for the week, fixed point, as the vendor
    serves it: a UTC-day bar for every date that carried a print."""
    index = pd.DatetimeIndex(pd.to_datetime(WEEK)).tz_localize("UTC")
    close = 100.0 + np.arange(len(index))
    return pd.DataFrame(
        {
            "open": np.round(close * FIXED_PRICE_SCALE).astype("int64"),
            "high": np.round((close + 1) * FIXED_PRICE_SCALE).astype("int64"),
            "low": np.round((close - 1) * FIXED_PRICE_SCALE).astype("int64"),
            "close": np.round(close * FIXED_PRICE_SCALE).astype("int64"),
            "volume": np.array(
                [
                    9_000_000,
                    3_175,
                    9_000_000,
                    9_000_000,
                    9_000_000,
                    1_339,
                    9_000_000,
                    9_000_000,
                ],
                dtype="uint64",
            ),
        },
        index=index,
    )


class TestTheProviderServesSessions:
    @_needs_calendars
    def test_the_venue_tape_s_fragments_never_reach_the_caller(self):
        client = StubClient(ALL, default=_tape_week())
        frame = _provider(client).get_ohlcv("AAPL", "2020-11-20", "2020-11-30")
        assert frame.attrs["dataset"] not in (SUMMARY,)
        assert pd.Timestamp("2020-11-21") not in frame.index
        assert pd.Timestamp("2020-11-26") not in frame.index
        assert frame.attrs[OFF_SESSION_KEY] == ["2020-11-21", "2020-11-26"]
        # What is left is all sessions, each a real day's volume.
        assert (frame["Volume"] == 9_000_000).all()

    @_needs_calendars
    def test_a_frame_read_back_from_the_cache_is_held_to_the_same_rule(self):
        provider = _provider(StubClient(ALL, default=_tape_week()))
        first = provider.get_ohlcv("AAPL", "2020-11-20", "2020-11-30")
        # A new instance: the session cache is per instance, so this reads
        # the disk cache the first call wrote.
        again = _provider(StubClient(ALL, default=_tape_week())).get_ohlcv(
            "AAPL", "2020-11-20", "2020-11-30"
        )
        pd.testing.assert_frame_equal(first, again)
        assert again.attrs[OFF_SESSION_KEY] == ["2020-11-21", "2020-11-26"]

    def test_the_summary_feed_s_sessions_are_not_judged(self):
        """The consolidated summary's daily bar IS the session, so nothing
        it serves is a fragment and nothing is dropped from it."""
        client = StubClient(ALL)
        frame = _provider(client).get_ohlcv("AAPL", "2025-09-01", "2025-09-12")
        assert frame.attrs["dataset"] == SUMMARY
        assert OFF_SESSION_KEY not in frame.attrs


class TestAPinnedFeedIsTheOnlyFeedAsked:
    def test_a_recent_window_is_served_by_the_pinned_tape(self):
        """Without the pin a window after the summary feed's first date is
        the summary's; under it, the tape the pin names answers, alone."""
        client = StubClient(ALL)
        routed = _provider(client).get_ohlcv("AAPL", "2025-09-01", "2025-09-12")
        assert routed.attrs["dataset"] == SUMMARY

        client = StubClient(ALL)
        with pinned_bar_feed(DEPTH):
            pinned = _provider(client).get_ohlcv("AAPL", "2025-09-01", "2025-09-12")
        assert pinned.attrs["dataset"] == DEPTH
        assert {call["dataset"] for call in client.calls} == {DEPTH}

    def test_a_pinned_feed_that_cannot_answer_is_not_replaced(self):
        """A fallback would answer with exactly the other tape the pin
        exists to keep out, so the request fails instead."""

        def refuse_the_tape(request):
            if request.get("dataset") == DEPTH:
                return RuntimeError("403 Forbidden: not_entitled")
            return None

        client = StubClient(ALL, rules=[refuse_the_tape])
        with pinned_bar_feed(DEPTH), pytest.raises(Exception, match="403|entitle"):
            _provider(client).get_ohlcv("AAPL", "2025-09-01", "2025-09-12")
        assert client.calls and all(call["dataset"] == DEPTH for call in client.calls)

    def test_one_instance_keeps_a_pinned_and_a_routed_answer_apart(self):
        provider = _provider(StubClient(ALL))
        routed = provider.get_ohlcv("AAPL", "2025-09-01", "2025-09-12")
        with pinned_bar_feed(DEPTH):
            pinned = provider.get_ohlcv("AAPL", "2025-09-01", "2025-09-12")
        assert routed.attrs["dataset"] == SUMMARY
        assert pinned.attrs["dataset"] == DEPTH

    def test_the_pin_ends_with_its_block(self):
        assert _PINNED_BAR_FEED.get() is None
        with pinned_bar_feed(DEPTH):
            assert _PINNED_BAR_FEED.get() == DEPTH
            with pinned_bar_feed(None):
                assert _PINNED_BAR_FEED.get() is None
            assert _PINNED_BAR_FEED.get() == DEPTH
        assert _PINNED_BAR_FEED.get() is None

    def test_intraday_bars_are_not_pinned(self):
        """The pin is a daily-bar rule: intraday bars already come from the
        venue tapes only, in the order trades and quotes use."""
        client = StubClient(ALL)
        with pinned_bar_feed(SUMMARY):
            frame = _provider(client).get_ohlcv(
                "AAPL", "2025-09-02", "2025-09-02", "1h"
            )
        assert frame.attrs["dataset"] != SUMMARY
