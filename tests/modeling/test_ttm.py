"""
Trailing-twelve-month flows and latest stocks from point-in-time filings.

Planted for one entity, calendar fiscal years, net income:

    fiscal 2022   Q1 10   Q2 20   Q3 30   FY 100  -> Q4 = 100 - 60 = 40
    fiscal 2023   Q1 11   Q2 21   Q3 31   FY 110  -> Q4 = 110 - 63 = 47

Each 10-Q filed 35 days after its quarter ends, each 10-K 60 days after
the year ends. So, by hand:

    after the 2022 10-K       Q1..Q4 2022             = 100
    after 2023 Q1             20 + 30 + 40 + 11       = 101
    after 2023 Q2             30 + 40 + 11 + 21       = 102
    after 2023 Q3             40 + 11 + 21 + 31       = 103
    after the 2023 10-K       11 + 21 + 31 + 47       = 110

and before the 2022 10-K the window reaches a 2021 Q4 nobody filed: NaN.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.modeling.features.ttm import (
    combine,
    latest_stock,
    ratio,
    stock_growth_yoy,
    ttm_flow,
)

FIELD = "income_statement.net_income_loss"
ASSETS = "balance_sheet.assets"
QUARTER_ENDS = {"Q1": "03-31", "Q2": "06-30", "Q3": "09-30"}

INCOME = {
    2022: {"Q1": 10.0, "Q2": 20.0, "Q3": 30.0, "FY": 100.0},
    2023: {"Q1": 11.0, "Q2": 21.0, "Q3": 31.0, "FY": 110.0},
}
ASSET_LEVELS = {
    2022: {"Q1": 1000.0, "Q2": 1010.0, "Q3": 1020.0, "FY": 1030.0},
    2023: {"Q1": 1100.0, "Q2": 1111.0, "Q3": 1122.0, "FY": 1133.0},
}


def _row(entity, year, period, values):
    if period == "FY":
        end = pd.Timestamp(f"{year}-12-31")
        filed = end + pd.Timedelta(days=60)
        timeframe = "annual"
    else:
        end = pd.Timestamp(f"{year}-{QUARTER_ENDS[period]}")
        filed = end + pd.Timedelta(days=35)
        timeframe = "quarterly"
    return {
        "entity": entity,
        "event_time": end,
        "available_time": filed,
        "fiscal_year": year,
        "fiscal_period": period,
        "timeframe": timeframe,
        FIELD: INCOME[year][period] if values is None else values[year][period],
        ASSETS: ASSET_LEVELS[year][period],
    }


def _records(skip=()):
    rows = [
        _row("AAA", year, period, None)
        for year in (2022, 2023)
        for period in ("Q1", "Q2", "Q3", "FY")
        if (year, period) not in skip
    ]
    return pd.DataFrame(rows)


def _at(series: pd.DataFrame, when: str, entity: str = "AAA") -> float:
    """The value an as-of reader would see on `when`."""
    known = series[
        (series["entity"] == entity) & (series["available_time"] <= pd.Timestamp(when))
    ].sort_values("available_time", kind="stable")
    assert not known.empty, f"nothing known on {when}"
    return float(known["value"].iloc[-1])


class TestTrailingTwelveMonths:
    def test_planted_records_reproduce_the_hand_summed_ttm(self):
        series = ttm_flow(_records(), FIELD)
        assert _at(series, "2023-03-01") == pytest.approx(100.0)
        assert _at(series, "2023-05-05") == pytest.approx(101.0)
        assert _at(series, "2023-08-04") == pytest.approx(102.0)
        assert _at(series, "2023-11-04") == pytest.approx(103.0)
        assert _at(series, "2024-02-29") == pytest.approx(110.0)

    def test_q4_becomes_available_on_the_10k_filing_date(self):
        series = ttm_flow(_records(), FIELD)
        # The day before the 10-K the TTM is still the window ending Q3,
        # which reaches back to the unfiled 2021 Q4.
        assert np.isnan(_at(series, "2023-02-28"))
        row = series[series["available_time"] == pd.Timestamp("2023-03-01")]
        assert row["event_time"].iloc[0] == pd.Timestamp("2022-12-31")

    def test_the_value_is_anchored_at_the_latest_quarter_end(self):
        series = ttm_flow(_records(), FIELD)
        row = series[series["available_time"] == pd.Timestamp("2023-08-04")]
        assert row["event_time"].iloc[0] == pd.Timestamp("2023-06-30")
        assert (series["available_time"] >= series["event_time"]).all()

    def test_a_missing_quarter_gives_nan_not_a_three_quarter_sum(self):
        series = ttm_flow(_records(skip={(2023, "Q2")}), FIELD)
        assert _at(series, "2023-05-05") == pytest.approx(101.0)
        # Q3 2023 is the latest quarter; its window needs the missing Q2.
        assert np.isnan(_at(series, "2023-11-04"))
        # The 2023 Q4 cannot be derived without Q2 either.
        assert np.isnan(_at(series, "2024-02-29"))

    def test_a_missing_annual_record_leaves_the_windows_through_q4_nan(self):
        series = ttm_flow(_records(skip={(2022, "FY")}), FIELD)
        for when in ("2023-05-05", "2023-08-04", "2023-11-04"):
            assert np.isnan(_at(series, when)), when
        assert _at(series, "2024-02-29") == pytest.approx(110.0)

    def test_a_reported_q4_is_used_as_it_is(self):
        records = _records(skip={(2022, "FY")})
        q4 = _row("AAA", 2022, "Q1", None)
        q4.update(
            {
                "event_time": pd.Timestamp("2022-12-31"),
                "available_time": pd.Timestamp("2023-02-04"),
                "fiscal_period": "Q4",
                FIELD: 40.0,
            }
        )
        records = pd.concat([records, pd.DataFrame([q4])], ignore_index=True)
        series = ttm_flow(records, FIELD)
        assert _at(series, "2023-02-04") == pytest.approx(100.0)

    def test_a_restated_quarter_is_read_from_the_day_it_was_restated(self):
        records = _records()
        amended = records[
            (records["fiscal_year"] == 2023) & (records["fiscal_period"] == "Q1")
        ].copy()
        amended["available_time"] = pd.Timestamp("2023-06-01")
        amended[FIELD] = 15.0
        series = ttm_flow(pd.concat([records, amended], ignore_index=True), FIELD)
        assert _at(series, "2023-05-31") == pytest.approx(101.0)
        assert _at(series, "2023-06-01") == pytest.approx(105.0)
        # And the derived 2023 Q4 uses the amended Q1: 110 is the year.
        assert _at(series, "2024-02-29") == pytest.approx(110.0)

    def test_entities_do_not_share_quarters(self):
        records = _records()
        other = records.copy()
        other["entity"] = "BBB"
        q2 = (other["fiscal_period"] == "Q2") & (other["fiscal_year"] == 2023)
        other.loc[q2, FIELD] = 0.0
        series = ttm_flow(pd.concat([records, other], ignore_index=True), FIELD)
        assert _at(series, "2023-11-04", "AAA") == pytest.approx(103.0)
        assert _at(series, "2023-11-04", "BBB") == pytest.approx(103.0 - 21.0)


class TestNoLookahead:
    """Perturb every record with available_time > t; nothing at or before
    t may change -- for every t at which anything was filed."""

    @staticmethod
    def _perturbed(records, t):
        later = records["available_time"] > t
        out = records.copy()
        out.loc[later, FIELD] = out.loc[later, FIELD] * 7.0 + 3.0
        out.loc[later, ASSETS] = out.loc[later, ASSETS] * 0.5
        # And a restatement of an EARLY quarter that arrives later.
        ghost = out.iloc[[0]].copy()
        ghost["available_time"] = t + pd.Timedelta(days=1)
        ghost[FIELD] = -999.0
        ghost[ASSETS] = 1.0
        return pd.concat([out, ghost], ignore_index=True)

    @pytest.mark.parametrize(
        "transform",
        [
            lambda r: ttm_flow(r, FIELD),
            lambda r: latest_stock(r, ASSETS),
            lambda r: stock_growth_yoy(r, ASSETS),
            lambda r: combine([ttm_flow(r, FIELD), latest_stock(r, ASSETS)], ratio),
        ],
        ids=["ttm_flow", "latest_stock", "stock_growth_yoy", "combine"],
    )
    def test_later_records_change_nothing_at_or_before_t(self, transform):
        records = _records()
        base = transform(records)
        for t in sorted(records["available_time"].unique()):
            t = pd.Timestamp(t)
            changed = transform(self._perturbed(records, t))
            before = base[base["available_time"] <= t].reset_index(drop=True)
            after = changed[changed["available_time"] <= t].reset_index(drop=True)
            pd.testing.assert_frame_equal(before, after, check_dtype=False)


class TestStocks:
    def test_the_annual_balance_sheet_stands_for_q4(self):
        series = latest_stock(_records(), ASSETS)
        assert _at(series, "2023-02-28") == pytest.approx(1020.0)
        assert _at(series, "2023-03-01") == pytest.approx(1030.0)
        assert _at(series, "2023-05-05") == pytest.approx(1100.0)

    def test_a_stock_is_not_summed(self):
        series = latest_stock(_records(), ASSETS)
        assert series["value"].max() == pytest.approx(1133.0)

    def test_growth_compares_the_same_fiscal_period_a_year_earlier(self):
        series = stock_growth_yoy(_records(), ASSETS)
        assert np.isnan(_at(series, "2022-05-05"))
        assert _at(series, "2023-05-05") == pytest.approx(1100.0 / 1000.0 - 1)
        assert _at(series, "2024-02-29") == pytest.approx(1133.0 / 1030.0 - 1)

    def test_an_older_period_restated_later_does_not_replace_the_newest(self):
        records = _records()
        old = records[
            (records["fiscal_year"] == 2022) & (records["fiscal_period"] == "Q1")
        ].copy()
        old["available_time"] = pd.Timestamp("2023-12-01")
        old[ASSETS] = 5.0
        series = latest_stock(pd.concat([records, old], ignore_index=True), ASSETS)
        assert _at(series, "2023-12-01") == pytest.approx(1122.0)


class TestCombine:
    def test_a_ratio_starts_once_every_part_exists(self):
        records = _records()
        series = combine(
            [ttm_flow(records, FIELD), latest_stock(records, ASSETS)], ratio
        )
        assert _at(series, "2023-03-01") == pytest.approx(100.0 / 1030.0)
        assert _at(series, "2024-02-29") == pytest.approx(110.0 / 1133.0)

    def test_ratio_is_nan_without_a_positive_denominator(self):
        assert np.isnan(ratio(1.0, 0.0))
        assert np.isnan(ratio(1.0, -5.0))
        assert np.isnan(ratio(1.0, np.nan))
        assert ratio(1.0, 4.0) == 0.25
