"""
`canonical_frame_hash` reads an all-float64 frame as one array and a
nanosecond bar index without a Series, and the fingerprint is the one the
column-by-column path gives.

Every data access inside a decision record hashes the frame it served, so
the hash runs once per symbol per tool call; the shortcuts cover the shapes
nearly every one of those frames has. The literals below were computed by
the column-by-column code before the shortcuts existed. Each case is one
the shortcuts take or one they must leave alone: NaN of either sign and any
payload, signed zeros, infinities, extremes, a NaT label, a named index,
another resolution, a time zone, duplicate and strided columns, float32,
nullable and big-endian floats, no columns, no rows, and a MultiIndex.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.audit import hashing
from standard_quant_tools.audit.hashing import canonical_frame_hash

NEG_NAN = np.array([0xFFF8000000000001], dtype="<u8").view("<f8")[0]
VALUES = [1.5, np.nan, -0.0, 0.0, np.inf, -np.inf, NEG_NAN, 1e-300, -2.25e300]
DATES = pd.DatetimeIndex(
    [
        "2024-01-02",
        "2024-01-03",
        "2024-01-05",
        "NaT",
        "2024-01-09",
        "2024-01-10",
        "2024-01-11",
    ]
).as_unit("ns")


def _bars(index: pd.Index) -> pd.DataFrame:
    columns = ["Open", "High", "Low", "Close", "Volume"]
    return pd.DataFrame(
        {
            name: [VALUES[(i + k) % len(VALUES)] for i in range(len(index))]
            for k, name in enumerate(columns)
        },
        index=index,
    )


CASES = {
    "bars_ns": lambda: _bars(DATES),
    "bars_ns_named": lambda: _bars(DATES.rename("Date")),
    "bars_us": lambda: _bars(DATES.as_unit("us")),
    "bars_tz": lambda: _bars(
        pd.date_range("2024-01-02", periods=7, freq="D", tz="America/New_York")
    ),
    "bars_range": lambda: _bars(pd.RangeIndex(7)),
    "bars_one_row": lambda: _bars(DATES[:1]),
    "bars_empty": lambda: _bars(DATES[:0]),
    "duplicate_columns": lambda: pd.DataFrame(
        [[1.0, np.nan, 2.0], [NEG_NAN, -0.0, 3.0]],
        columns=["a", "a", "b"],
        index=DATES[:2],
    ),
    "float32_mixed": lambda: pd.DataFrame(
        {"x": np.array(VALUES[:4], dtype="float32"), "y": VALUES[:4]},
        index=DATES[:4],
    ),
    "nullable_float": lambda: pd.DataFrame(
        {"x": pd.array([1.0, None, -0.0], dtype="Float64")}, index=DATES[:3]
    ),
    "big_endian": lambda: pd.DataFrame(
        {"x": np.array(VALUES[:5], dtype=">f8")}, index=DATES[:5]
    ),
    "no_columns": lambda: pd.DataFrame(index=DATES),
    "multiindex": lambda: pd.DataFrame(
        {"v": VALUES[:4]},
        index=pd.MultiIndex.from_arrays(
            [DATES[:4], ["a", "b", "a", "b"]], names=["date", "entity"]
        ),
    ),
    "strided": lambda: _bars(DATES).iloc[::2, ::2],
}

EXPECTED = {
    "bars_ns": "1ac10f3550506e93",
    "bars_ns_named": "8857c5982cc30801",
    "bars_us": "1ac10f3550506e93",
    "bars_tz": "37fdcab2de2be0bc",
    "bars_range": "c8c5db9062ccbf3b",
    "bars_one_row": "d063e904dbe0501a",
    "bars_empty": "734f9fc4d3d4b0ab",
    "duplicate_columns": "02bdc0aa08533e24",
    "float32_mixed": "1c0ab36c4e34685b",
    "nullable_float": "ac6de955b6198d04",
    "big_endian": "a5a58c7401822ea5",
    "no_columns": "7fc3e6120150fd8b",
    "multiindex": "978867ad05b484e0",
    "strided": "9461edeae0fc02b7",
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_fingerprint_is_the_column_by_column_one(name):
    assert canonical_frame_hash(CASES[name]()) == EXPECTED[name]


def _column_by_column(df: pd.DataFrame) -> str:
    """The hash with every column and index level through `_canonical_column`,
    as before the shortcuts."""
    import hashlib
    import json

    digests = []
    header = {"layout": hashing.CANONICAL_FRAME_HASH_LAYOUT, "rows": len(df)}
    levels = []
    for position in range(df.index.nlevels):
        kind, chunks = hashing._canonical_column(
            pd.Series(df.index.get_level_values(position))
        )
        name = df.index.names[position]
        levels.append([None if name is None else str(name), kind])
        digests.append(hashing._column_digest(chunks))
    header["index"] = levels
    columns = []
    for position, name in enumerate(df.columns):
        kind, chunks = hashing._canonical_column(df.iloc[:, position])
        columns.append([str(name), kind])
        digests.append(hashing._column_digest(chunks))
    header["columns"] = columns
    encoded = json.dumps(header, sort_keys=True, ensure_ascii=False).encode("utf-8")
    final = hashlib.sha256(len(encoded).to_bytes(8, "little"))
    final.update(encoded)
    for digest in digests:
        final.update(digest)
    return final.hexdigest()[:16]


@pytest.mark.parametrize("seed", range(5))
def test_random_bar_frames_agree_with_the_column_by_column_hash(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 400))
    values = rng.normal(size=(n, 5)) * 10.0 ** rng.integers(-200, 200, (n, 5))
    picks = rng.integers(0, 6, (n, 5))
    values[picks == 0] = np.nan
    values[picks == 1] = -0.0
    values[picks == 2] = NEG_NAN
    index = pd.date_range("2020-01-01", periods=n, freq="B").as_unit("ns")
    frame = pd.DataFrame(values, index=index, columns=list("OHLCV"))
    assert canonical_frame_hash(frame) == _column_by_column(frame)
