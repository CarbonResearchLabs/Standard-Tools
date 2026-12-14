"""
The continuous-futures chain parser reads each date written as text once
for the whole chain. The parsed chain must be what converting every key
where it stands gave, including keys that are equal but are not the same
instant on the wire.
"""

import datetime as dt

import numpy as np
import pandas as pd

from standard_quant_tools.data import continuous


def _reference(contracts):
    return {
        str(item["symbol"]): {
            "prices": {pd.Timestamp(k): float(v) for k, v in item["prices"].items()},
            "volume": {
                pd.Timestamp(k): float(v) for k, v in (item.get("volume") or {}).items()
            },
            "open_interest": {
                pd.Timestamp(k): float(v)
                for k, v in (item.get("open_interest") or {}).items()
            },
        }
        for item in contracts
    }


def _same(got, want):
    for symbol, fields in want.items():
        for field, mapping in fields.items():
            parsed = got[symbol][field]
            assert list(parsed.items()) == list(mapping.items())
            for a, b in zip(parsed, mapping):
                assert a.tz == b.tz and a.value == b.value and a.unit == b.unit


def test_text_dates_shared_across_fields_and_contracts():
    rng = np.random.default_rng(0)
    contracts = []
    for c in range(4):
        dates = pd.bdate_range("2020-01-02", periods=60) + pd.DateOffset(months=c)
        keys = [str(d.date()) for d in dates]
        contracts.append(
            {
                "symbol": f"C{c}",
                "expiry": str(dates[-1].date()),
                "prices": dict(zip(keys, (100 + rng.normal(size=60)).tolist())),
                "volume": dict(zip(keys, rng.integers(1, 9, 60).tolist())),
                "open_interest": dict(zip(keys[::2], rng.integers(1, 9, 30).tolist())),
            }
        )
    _same(continuous._parse(contracts, "volume"), _reference(contracts))


def test_keys_that_are_equal_but_not_the_same_stamp():
    utc = dt.timezone.utc
    est = dt.timezone(dt.timedelta(hours=-5))
    contracts = [
        {
            "symbol": "A",
            "expiry": "2024-03-15",
            # Equal instants in two zones, a naive datetime, a Timestamp, a
            # date and text with a time and an offset.
            "prices": {
                dt.datetime(2024, 1, 2, 5, tzinfo=utc): 1.0,
                "2024-01-03T10:00:00+01:00": 2.0,
                dt.date(2024, 1, 4): 3.0,
            },
            "volume": {
                dt.datetime(2024, 1, 2, 0, tzinfo=est): 4.0,
                "2024-01-03T10:00:00+01:00": 5.0,
            },
        },
        {
            "symbol": "B",
            "expiry": "2024-06-21",
            "prices": {pd.Timestamp("2024-01-02"): 6.0, "2024-01-03": 7.0},
            "volume": {dt.datetime(2024, 1, 2): 8.0, "2024-01-03": 9.0},
        },
    ]
    _same(continuous._parse(contracts, "close"), _reference(contracts))
