"""
detect_missing_bars builds its weekday sessions in numpy and tests them
against the bars in one pass, and detect_volume_anomalies flags bars with
boolean masks. Both must give exactly the per-element answers they gave.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.data import quality
from standard_quant_tools.data.quality import (
    detect_missing_bars,
    detect_volume_anomalies,
)


def _missing_reference(df):
    """The weekday fallback as `pd.bdate_range` and a set lookup gave it."""
    if len(df) < 2:
        return []
    index = pd.DatetimeIndex(df.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    index = index.dropna()
    if len(index) < 2:
        return []
    expected = pd.bdate_range(index.min(), index.max())
    actual = set(index.normalize())
    return [
        {"date": str(d.date()), "weekday": d.strftime("%A"), "basis": "weekday"}
        for d in expected
        if d not in actual
    ]


def _volume_reference(df, window=20, thin_fraction=0.05):
    """The per-bar loop."""
    if "Volume" not in df.columns or len(df) == 0:
        return []
    volume = pd.to_numeric(df["Volume"], errors="coerce")
    trailing = volume.shift(1).rolling(window, min_periods=max(3, window // 2)).median()
    out = []
    for stamp, value, median in zip(df.index, volume, trailing):
        if pd.isna(value):
            continue
        if value == 0:
            kind = "zero"
        elif pd.notna(median) and median > 0 and value < thin_fraction * median:
            kind = "thin"
        else:
            continue
        out.append(
            {
                "date": str(pd.Timestamp(stamp).date()),
                "volume": float(value),
                "trailing_median": float(median) if pd.notna(median) else None,
                "kind": kind,
            }
        )
    return out


def _with_gaps(index, seed, n_gaps=12):
    rng = np.random.default_rng(seed)
    keep = np.ones(len(index), dtype=bool)
    keep[rng.choice(np.arange(1, len(index) - 1), n_gaps, replace=False)] = False
    return index[keep]


@pytest.fixture(autouse=True)
def _weekday_basis(monkeypatch):
    monkeypatch.setattr(quality, "_calendar_sessions", lambda *a, **k: None)


@pytest.mark.parametrize(
    "index",
    [
        _with_gaps(pd.bdate_range("2006-01-03", periods=1500), 1),
        # Starts and ends on a weekend, out of order.
        _with_gaps(pd.date_range("2021-01-02", "2021-06-27", freq="D"), 2)[::-1],
        # Intraday bars: one day's bars normalise to one session.
        _with_gaps(
            pd.date_range("2024-01-05 15:00", periods=400, freq="h"), 3, n_gaps=40
        ),
        # Time zone aware, with a missing label.
        pd.DatetimeIndex(
            list(_with_gaps(pd.bdate_range("2020-03-02", periods=120), 4)) + [pd.NaT]
        ).tz_localize("America/New_York"),
        pd.DatetimeIndex(["2022-01-07", "2022-01-10"]),
        pd.DatetimeIndex(["2022-01-08", "2022-01-09"]),
    ],
)
def test_missing_bars_equal_the_bdate_range_lookup(index):
    df = pd.DataFrame({"Close": 1.0}, index=index)
    got = detect_missing_bars(df)
    assert got == _missing_reference(df)


def _volume_frame(values, n=None):
    n = len(values)
    return pd.DataFrame(
        {"Volume": values},
        index=pd.date_range("2024-01-02 09:30", periods=n, freq="min"),
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_volume_anomalies_equal_the_loop(seed):
    rng = np.random.default_rng(seed)
    volume = rng.integers(1000, 10_000, 3000).astype(float)
    volume[rng.choice(3000, 40, replace=False)] = 0.0
    volume[rng.choice(3000, 40, replace=False)] = 12.0
    volume[rng.choice(3000, 15, replace=False)] = np.nan
    volume[:5] = 0.0  # zero before any median exists
    volume[500:530] = 0.0  # a run that drives the median to zero
    volume[700] = -5.0
    volume[701] = np.inf
    df = _volume_frame(volume)
    assert detect_volume_anomalies(df) == _volume_reference(df)
    assert detect_volume_anomalies(df, window=7, thin_fraction=0.3) == (
        _volume_reference(df, window=7, thin_fraction=0.3)
    )


def test_volume_anomalies_on_nullable_integers_and_text():
    values = pd.array([100, 0, None, 120, 3, 110, 90, 0, 105, 2] * 6, dtype="Int64")
    df = _volume_frame(values)
    assert detect_volume_anomalies(df, window=4) == _volume_reference(df, window=4)
    text = _volume_frame(["100", "0", "x", "120", "3", "110", "90", "0"] * 4)
    assert detect_volume_anomalies(text, window=4) == _volume_reference(text, window=4)


def test_volume_anomalies_without_volume():
    assert detect_volume_anomalies(pd.DataFrame({"Close": [1.0]})) == []
    assert detect_volume_anomalies(pd.DataFrame({"Volume": []})) == []
