"""UTC instants for intraday bars and local dates for daily bar labels."""

from datetime import date, datetime, timezone

import pandas as pd
import pytest

from standard_quant_tools.data import _cache as cache
from standard_quant_tools.error import ValidationError


def _bars(index):
    return pd.DataFrame(
        {name: range(1, len(index) + 1) for name in cache.REQUIRED_OHLCV_COLUMNS},
        index=index,
    )


@pytest.mark.parametrize(
    "end",
    [
        "2026-12-31T19:10:00Z",
        "2026-12-31T14:10:00-05:00",
        "2027-01-01T00:40:00+05:30",
        datetime(2026, 12, 31, 19, 10, tzinfo=timezone.utc),
    ],
)
@pytest.mark.parametrize("zone", [None, "UTC", "America/New_York"])
def test_offset_cutoffs_retain_the_same_boundary_bar(end, zone):
    index = pd.date_range("2026-12-31 19:00", periods=12, freq="min", tz="UTC")
    frame = _bars(index.tz_convert(zone))
    got = cache.trim_to_inclusive_end(frame, end, "1m")
    pd.testing.assert_frame_equal(got, frame.iloc[:11])
    assert cache._norm_cache_bound(end, "1m") == "2026-12-31T191000"


@pytest.mark.parametrize(
    "end",
    [
        "2026-11-01 00:00:00",
        "2026-11-01T00:00:00Z",
        datetime(2026, 11, 1),
        pd.Timestamp("2026-11-01"),
        "2026-10-31T20:00:00-04:00",
    ],
)
def test_explicit_midnight_is_exact_even_after_utc_conversion(end):
    frame = _bars(pd.date_range("2026-11-01", periods=2, freq="s"))
    assert len(cache.trim_to_inclusive_end(frame, end, "1s")) == 1
    token = cache._norm_cache_bound(end, "1s")
    assert token == "2026-11-01T000000"
    assert cache._cached_frame_problem(frame, "1s", "2026-11-01", token)


@pytest.mark.parametrize("end", ["2026-11-01", date(2026, 11, 1)])
def test_bare_end_is_the_entire_local_day_including_the_second_fold(end):
    frame = _bars(
        pd.date_range("2026-11-01", periods=26, freq="h", tz="America/New_York")
    )
    assert len(cache.trim_to_inclusive_end(frame, end, "1h")) == 25
    assert cache._norm_cache_bound(end, "1h") == "2026-11-01"
    assert cache._window("1h", "2026-11-01", "2026-11-01")[1] == pd.Timestamp(
        "2026-11-01 23:59:59.999999999"
    )


def test_dst_folds_name_different_instants_and_different_cache_files():
    frame = _bars(
        pd.date_range("2026-11-01 05:30Z", periods=3, freq="h").tz_convert(
            "America/New_York"
        )
    )
    early, late = "2026-11-01T01:30:00-04:00", "2026-11-01T01:30:00-05:00"
    for source in (frame, cache._normalize_ohlcv_index(frame.copy(), "1h")):
        assert len(cache.trim_to_inclusive_end(source, early, "1h")) == 1
        assert len(cache.trim_to_inclusive_end(source, late, "1h")) == 2
    assert cache._norm_cache_bound(early, "1h") != cache._norm_cache_bound(late, "1h")


@pytest.mark.parametrize("end", ["2026-03-08 02:30", "2026-11-01 01:30"])
def test_ambiguous_or_nonexistent_local_cutoff_requires_an_offset(end):
    frame = _bars(pd.date_range(end[:10], periods=5, freq="h", tz="America/New_York"))
    with pytest.raises(ValidationError, match="explicit UTC offset"):
        cache.trim_to_inclusive_end(frame, end, "1h")


@pytest.mark.parametrize("day", ["2026-03-08", "2026-11-01"])
def test_daily_cutoff_ends_on_the_local_date_across_dst(day):
    cutoff = pd.Timestamp(day, tz="America/New_York")
    end = cache.inclusive_end_timestamp(cutoff, "1d")
    assert end.tz_localize(None) == pd.Timestamp(f"{day} 23:59:59.999999999")


@pytest.mark.parametrize("tz", [None, "Asia/Tokyo", "America/New_York"])
@pytest.mark.parametrize(
    "end", ["2026-12-31T23:00:00-08:00", "2026-12-31T00:00:00+09:00"]
)
def test_daily_labels_never_move_to_yesterday_or_tomorrow(tz, end):
    frame = _bars(pd.date_range("2026-12-30", periods=3, tz=tz))
    pd.testing.assert_frame_equal(
        cache.trim_to_inclusive_end(frame, end, "1d"), frame.iloc[:2]
    )
    assert cache._norm_cache_bound(end, "1d") == "2026-12-31"


def test_fractional_bounds_survive_a_settled_parquet_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_CACHE_DIR", str(tmp_path))
    start = cache._norm_cache_bound("2026-12-31T00:00:00.000000001Z", "1s")
    end = cache._norm_cache_bound("2026-12-31T05:30:01.123456789+05:30", "1s")
    assert start == "2026-12-31T000000.000000001"
    assert end == "2026-12-31T000001.123456789"
    exact = pd.Timestamp("2026-12-31T00:00:01.123456789")
    assert cache._bound_timestamp(end) == exact
    assert cache._norm_cache_bound(exact, "1s") == end
    assert cache._norm_cache_bound(exact.floor("s"), "1s") == "2026-12-31T000001"
    frame = _bars(pd.DatetimeIndex([exact, exact + pd.Timedelta(nanoseconds=1)]))
    trimmed = cache.trim_to_inclusive_end(frame, exact, "1s")
    assert len(trimmed) == 1
    path = cache._parquet_path("AAA", start, end, "1s")
    assert not cache._write_cached_ohlcv(path, frame, "1s", start, end)
    assert cache._write_cached_ohlcv(path, trimmed, "1s", start, end, settled=True)
    restored = cache._read_cached_ohlcv(path, "1s", start, end, settled_only=True)
    pd.testing.assert_frame_equal(restored, trimmed)


@pytest.mark.parametrize("suffix", ["..", ".1", ".1234567890", ".123456789/", "\n"])
def test_fractional_token_never_opens_a_path_component(suffix, tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_CACHE_DIR", str(tmp_path))
    with pytest.raises(ValidationError):
        cache._parquet_path("AAA", "2026-12-31T000000" + suffix, "2026-12-31", "1s")


@pytest.mark.parametrize("interval", ["1d", "1m", "1s"])
@pytest.mark.parametrize("invalid", ["2025-02-29", "2026-04-31", "2026-13-12"])
def test_cache_key_rejects_impossible_dates_at_every_resolution(interval, invalid):
    with pytest.raises(ValidationError, match="not a calendar date"):
        cache._norm_cache_bound(invalid, interval)


def test_intraday_bare_bound_still_allows_trimmed_leap_date():
    assert cache._norm_cache_bound(" 2024-02-29 ", "1m") == "2024-02-29"
