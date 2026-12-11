"""
The trailing-twelve-month and balance-sheet fundamentals, end to end: the
annual records they need are requested, the quarterly features never see
them, every planted value is reproduced by hand, nothing filed after a
row's date reaches it, and a registered `event_panel` serves the same
records through the same gate and join.

Planted per entity (AAA scale 1, BBB scale 2, CCC scale 3), fiscal years
2021..2023 on the calendar, every value multiplied by the scale:

    net income     Q1 10  Q2 20  Q3 30  Q4 40  (FY 100)  plus 1 per year after 2021
    gross profit   twice net income;  revenues  ten times net income
    operating CF   net income + 5;    investing CF  -3 per quarter (-12 a year)
    assets         1000, 1010, 1020, 1030 in 2021, +100 a year after
    liabilities    half of assets;    basic shares 100 in 2021, +5 a year after

Each 10-Q is filed 35 days after its quarter ends and each 10-K 60 days
after its year ends. The quarterly records carry no Q4, as Polygon's don't.
"""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.data.temporal import TemporalContract, price_contract
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.dataset.builder import build_dataset
from standard_quant_tools.modeling.features import FEATURE_REGISTRY
from standard_quant_tools.modeling.features.fundamental import (
    ASSETS,
    BASIC_SHARES,
    COVERAGE_UNMEASURED,
    DILUTED_EPS,
    GROSS_PROFIT,
    INVESTING_CASH_FLOW,
    LIABILITIES,
    NET_INCOME,
    OPERATING_CASH_FLOW,
    REVENUES,
)
from standard_quant_tools.modeling.specs import DatasetSpec, FeatureSpec, TargetSpec

from .conftest import make_ohlcv, make_provider_mock

UNIVERSE = ["AAA", "BBB", "CCC"]
SCALE = {"AAA": 1.0, "BBB": 2.0, "CCC": 3.0}
QUARTER_ENDS = {"Q1": "03-31", "Q2": "06-30", "Q3": "09-30", "Q4": "12-31"}
YEARS = (2021, 2022, 2023)

NEW_FEATURES = [
    "fundamental.roa_ttm",
    "fundamental.gross_margin_ttm",
    "fundamental.accruals",
    "fundamental.fcf_to_assets_ttm",
    "fundamental.leverage",
    "fundamental.asset_growth_yoy",
    "fundamental.net_issuance_yoy",
]


def _income(year: int, q: int) -> float:
    return 10.0 * q + (year - 2021)


def _assets(year: int, q: int) -> float:
    return 1000.0 + 10.0 * (q - 1) + 100.0 * (year - 2021)


def _shares(year: int) -> float:
    return 100.0 + 5.0 * (year - 2021)


def _filing(entity, year, period):
    s = SCALE[entity]
    if period == "FY":
        quarters = (1, 2, 3, 4)
        end = pd.Timestamp(f"{year}-12-31")
        filed = end + pd.Timedelta(days=60)
        timeframe, q_end = "annual", 4
    else:
        q = int(period[1])
        quarters = (q,)
        end = pd.Timestamp(f"{year}-{QUARTER_ENDS[period]}")
        filed = end + pd.Timedelta(days=35)
        timeframe, q_end = "quarterly", q
    income = s * sum(_income(year, q) for q in quarters)
    return {
        "entity": entity,
        "event_time": end,
        "available_time": filed,
        "fiscal_year": year,
        "fiscal_period": period,
        "timeframe": timeframe,
        NET_INCOME: income,
        GROSS_PROFIT: 2 * income,
        REVENUES: 10 * income,
        OPERATING_CASH_FLOW: income + 5 * s * len(quarters),
        INVESTING_CASH_FLOW: -3.0 * s * len(quarters),
        ASSETS: s * _assets(year, q_end),
        LIABILITIES: 0.5 * s * _assets(year, q_end),
        BASIC_SHARES: s * _shares(year),
        # Annual EPS is a year's: a quarterly feature reading it would see
        # a figure no quarter ever reported.
        DILUTED_EPS: 1000.0 if period == "FY" else float(f"{year}.{period[1]}"),
    }


def _records(timeframes=("quarterly",)) -> pd.DataFrame:
    rows = []
    for entity in UNIVERSE:
        for year in YEARS:
            if "quarterly" in timeframes:
                rows += [_filing(entity, year, p) for p in ("Q1", "Q2", "Q3")]
            if "annual" in timeframes:
                rows.append(_filing(entity, year, "FY"))
    return pd.DataFrame(rows)


def _contract(pit_safe=True):
    return TemporalContract(
        source="mock",
        frame_kind="fundamentals",
        has_event_time=True,
        has_available_time=pit_safe,
        revisions="unknown",
    )


def _provider(records_fn=_records, *, pit_safe=True) -> MagicMock:
    provider = make_provider_mock(make_ohlcv)
    fundamentals = _contract(pit_safe)
    provider.get_temporal_contract.side_effect = lambda kind="bars": (
        price_contract("mock") if kind == "bars" else fundamentals
    )

    def records(symbols, kind, fields, start, end, timeframes=("quarterly",)):
        return records_fn(tuple(timeframes))

    provider.get_point_in_time_records.side_effect = records
    return provider


def _spec(*features, **overrides) -> DatasetSpec:
    fields = dict(
        universe=UNIVERSE,
        start="2022-01-01",
        end="2023-12-31",
        features=[FeatureSpec(id="technical.rsi"), *features],
        target=TargetSpec(horizon=5),
        benchmark="SPY",
    )
    fields.update(overrides)
    return DatasetSpec(**fields)


@pytest.fixture
def factory(monkeypatch):
    from standard_quant_tools.data.factory import DataFactory

    holder = {}
    monkeypatch.setattr(DataFactory, "get_provider", lambda *a, **kw: holder["p"])
    return holder


def _value(panel, date, entity, column):
    row = panel[(panel["date"] == pd.Timestamp(date)) & (panel["entity"] == entity)]
    assert len(row) == 1, f"no single row for {entity} on {date}"
    return float(row[column].iloc[0])


# By hand, AAA (scale 1), on 2023-08-15: the latest filing is 2023 Q2
# (filed 4 Aug). The window is 2022 Q3, 2022 Q4 (derived from the 2022
# 10-K, filed 1 Mar 2023), 2023 Q1, 2023 Q2.
NI_TTM = (30 + 1) + (40 + 1) + (10 + 2) + (20 + 2)  # 106
CFO_TTM = NI_TTM + 4 * 5  # 126
CFI_TTM = -12.0
ASSETS_Q2_2023 = 1210.0
HAND = {
    "fundamental.roa_ttm": NI_TTM / ASSETS_Q2_2023,
    "fundamental.gross_margin_ttm": 0.2,
    "fundamental.accruals": (NI_TTM - CFO_TTM) / ASSETS_Q2_2023,
    "fundamental.fcf_to_assets_ttm": (CFO_TTM + CFI_TTM) / ASSETS_Q2_2023,
    "fundamental.leverage": 0.5,
    "fundamental.asset_growth_yoy": 1210.0 / 1110.0 - 1,
    "fundamental.net_issuance_yoy": 110.0 / 105.0 - 1,
}


class TestTheBuild:
    def test_every_new_feature_reproduces_its_hand_computed_value(self, factory):
        factory["p"] = _provider()
        built = build_dataset(_spec(*[FeatureSpec(id=f) for f in NEW_FEATURES]))
        panel = built["panel"]
        for feature_id, expected in HAND.items():
            assert _value(panel, "2023-08-15", "AAA", feature_id) == pytest.approx(
                expected
            ), feature_id
        # Scale cancels out of every ratio but not out of the levels.
        assert _value(panel, "2023-08-15", "CCC", "fundamental.leverage") == 0.5

    def test_annual_records_are_requested_once_with_the_union_of_fields(self, factory):
        factory["p"] = _provider()
        build_dataset(_spec(FeatureSpec(id="fundamental.roa_ttm")))
        call = factory["p"].get_point_in_time_records.call_args
        assert call.kwargs == {"timeframes": ["quarterly", "annual"]}
        assert sorted(call.args[2]) == sorted([NET_INCOME, ASSETS])

    def test_a_quarterly_feature_alone_asks_as_it_always_did(self, factory):
        factory["p"] = _provider()
        build_dataset(_spec(FeatureSpec(id="fundamental.diluted_eps")))
        assert factory["p"].get_point_in_time_records.call_args.kwargs == {}

    def test_a_quarterly_feature_never_reads_an_annual_row(self, factory):
        factory["p"] = _provider()
        built = build_dataset(
            _spec(
                FeatureSpec(id="fundamental.diluted_eps"),
                FeatureSpec(id="fundamental.roa_ttm"),
            )
        )
        panel = built["panel"]
        # 2 March 2023: the 2022 10-K (EPS 1000) was filed on 1 March, the
        # latest QUARTERLY filing is still 2022 Q3.
        assert _value(panel, "2023-03-02", "AAA", "fundamental.diluted_eps") == (2022.3)
        assert (panel["fundamental.diluted_eps"] != 1000.0).all()

    def test_the_ttm_moves_on_the_10k_filing_date(self, factory):
        factory["p"] = _provider()
        built = build_dataset(_spec(FeatureSpec(id="fundamental.roa_ttm")))
        panel = built["panel"]
        # 2022 10-K filed 1 March 2023 -- a filing DATE, so usable from the
        # next session (see the CHANGELOG entry of 2026-12-11): TTM = the
        # 2022 year, by quarters: (10+1)+(20+1)+(30+1)+(40+1) = 104, over the
        # 2022 year-end assets 1130.
        assert _value(panel, "2023-03-02", "AAA", "fundamental.roa_ttm") == (
            pytest.approx(104 / 1130)
        )
        # On the filing date itself, and the day before, the window ending
        # 2022 Q3 reaches 2021 Q4, derived from the 2021 10-K:
        # (40+0)+(10+1)+(20+1)+(30+1) = 103 over 1120.
        for day in ("2023-02-28", "2023-03-01"):
            assert _value(panel, day, "AAA", "fundamental.roa_ttm") == (
                pytest.approx(103 / 1120)
            ), day

    def test_a_provider_that_cannot_be_asked_for_annual_records_is_named(self, factory):
        provider = _provider()

        def quarterly_only(symbols, kind, fields, start, end):
            return _records(("quarterly",))

        provider.get_point_in_time_records = quarterly_only
        factory["p"] = provider
        built = build_dataset(
            _spec(FeatureSpec(id="fundamental.roa_ttm"), missing={"policy": "keep"}),
        )
        assert any(
            "takes no `timeframes`" in w and "fundamental.roa_ttm" in w
            for w in built["warnings"]
        )


class TestNoLookahead:
    """Perturb every record filed after T; no panel row dated at or before
    T may change, for any of the new features."""

    @pytest.mark.parametrize("cutoff", ["2022-11-04", "2023-03-01", "2023-08-04"])
    def test_records_filed_after_a_date_change_nothing_up_to_it(self, factory, cutoff):
        t = pd.Timestamp(cutoff)
        features = [FeatureSpec(id=f) for f in NEW_FEATURES]
        factory["p"] = _provider()
        base = build_dataset(_spec(*features, missing={"policy": "keep"}))["panel"]

        def perturbed(timeframes):
            records = _records(timeframes)
            later = records["available_time"] > t
            values = [c for c in records.columns if "." in c]
            records.loc[later, values] = records.loc[later, values] * -3.0 + 7.0
            return records

        factory["p"] = _provider(perturbed)
        changed = build_dataset(_spec(*features, missing={"policy": "keep"}))["panel"]
        columns = ["date", "entity", *NEW_FEATURES]
        before = base.loc[base["date"] <= t, columns].reset_index(drop=True)
        after = changed.loc[changed["date"] <= t, columns].reset_index(drop=True)
        assert len(before) > 0
        pd.testing.assert_frame_equal(before, after)
        # And the perturbation did reach the rows after it.
        later_b = base.loc[base["date"] > t, NEW_FEATURES]
        later_a = changed.loc[changed["date"] > t, NEW_FEATURES]
        assert not later_b.reset_index(drop=True).equals(later_a.reset_index(drop=True))


class TestTheCatalog:
    @pytest.mark.parametrize("feature_id", NEW_FEATURES)
    def test_each_says_what_it_reads_and_that_coverage_is_unmeasured(self, feature_id):
        definition = FEATURE_REGISTRY[feature_id]
        assert definition.record_timeframes == ["quarterly", "annual"]
        assert definition.frame_kind == "fundamentals"
        assert COVERAGE_UNMEASURED in definition.description
        doc = definition.fn.__doc__
        assert "unmeasured" in doc
        for field in definition.fields:
            assert field in doc, (feature_id, field)

    def test_record_timeframes_are_checked(self):
        from standard_quant_tools.modeling.features.base import (
            FeatureDefinition,
            FeatureScope,
        )

        with pytest.raises(ValueError, match="not filing timeframes"):
            FeatureDefinition(
                id="x.pit",
                description="",
                fn=len,
                temporal_support="pit_safe",
                scope=FeatureScope.POINT_IN_TIME,
                lookback=0,
                frame_kind="fundamentals",
                fields=[ASSETS],
                default_params={"max_staleness_days": 10},
                record_timeframes=["ttm"],
            )
        with pytest.raises(ValueError, match="POINT_IN_TIME only"):
            FeatureDefinition(
                id="x.bars",
                description="",
                fn=len,
                temporal_support="pit_safe",
                lookback=0,
                record_timeframes=["annual"],
            )


# ── A registered event_panel as the point-in-time source ─────────────────


def _register(tmp_path, frame, name="filings"):
    from standard_quant_tools.agent.runtimes import handoff

    path = tmp_path / "vendor" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    ref, _handle = handoff.publish_external(
        str(path), kind="event_panel", run_id="pit_source_test", name=name
    )
    return ref


class TestAnEventPanelAsTheSource:
    def test_it_serves_the_same_values_as_the_provider(self, factory, tmp_path):
        features = [FeatureSpec(id=f) for f in NEW_FEATURES] + [
            FeatureSpec(id="fundamental.diluted_eps")
        ]
        factory["p"] = _provider()
        from_provider = build_dataset(_spec(*features))["panel"]

        ref = _register(tmp_path, _records(("quarterly", "annual")))
        # A bars-only provider: without pit_source it would be refused.
        factory["p"] = _provider(pit_safe=False)
        built = build_dataset(_spec(*features, pit_source=ref))
        columns = ["date", "entity", *NEW_FEATURES, "fundamental.diluted_eps"]
        pd.testing.assert_frame_equal(
            built["panel"][columns].reset_index(drop=True),
            from_provider[columns].reset_index(drop=True),
        )
        assert factory["p"].get_point_in_time_records.call_count == 0
        verdict = built["temporal_bundle"]
        assert "fundamentals" in verdict["kinds"]

    def test_without_it_a_bars_only_provider_is_still_refused(self, factory):
        factory["p"] = _provider(pit_safe=False)
        with pytest.raises(ValidationError, match="point-in-time"):
            build_dataset(_spec(FeatureSpec(id="fundamental.roa_ttm")))

    def test_a_missing_field_is_refused_before_any_bar_is_fetched(
        self, factory, tmp_path
    ):
        ref = _register(
            tmp_path, _records(("quarterly", "annual")).drop(columns=[ASSETS])
        )
        factory["p"] = _provider(pit_safe=False)
        with pytest.raises(ValidationError, match="balance_sheet.assets"):
            build_dataset(_spec(FeatureSpec(id="fundamental.roa_ttm"), pit_source=ref))
        assert factory["p"].get_ohlcv_async.await_count == 0
        assert factory["p"].get_ohlcv.call_count == 0

    def test_a_row_available_before_its_period_ended_is_refused(
        self, factory, tmp_path
    ):
        records = _records(("quarterly", "annual"))
        records.loc[records.index[0], "available_time"] = pd.Timestamp("2020-01-01")
        ref = _register(tmp_path, records, name="swapped")
        factory["p"] = _provider(pit_safe=False)
        with pytest.raises(ValidationError, match="BEFORE the period"):
            build_dataset(_spec(FeatureSpec(id="fundamental.roa_ttm"), pit_source=ref))

    def test_a_file_without_entities_is_refused(self, factory, tmp_path):
        ref = _register(
            tmp_path,
            _records(("quarterly", "annual")).drop(columns=["entity"]),
            name="global",
        )
        factory["p"] = _provider(pit_safe=False)
        with pytest.raises(ValidationError, match="'entity' column"):
            build_dataset(_spec(FeatureSpec(id="fundamental.roa_ttm"), pit_source=ref))

    def test_only_an_event_panel_reference_is_accepted(self):
        with pytest.raises(ValueError, match="sqt://event_panel/"):
            _spec(FeatureSpec(id="fundamental.roa_ttm"), pit_source="/tmp/x.csv")
        with pytest.raises(ValueError, match="sqt://event_panel/"):
            _spec(
                FeatureSpec(id="fundamental.roa_ttm"),
                pit_source="sqt://tick_tape/r/n",
            )

    def test_the_default_leaves_the_spec_hash_unchanged(self):
        from standard_quant_tools.modeling.dataset.builder import dataset_spec_hash

        spec = _spec(FeatureSpec(id="fundamental.roa_ttm"))
        assert "pit_source" not in spec.model_dump_json(exclude_defaults=True)
        assert dataset_spec_hash(spec) == dataset_spec_hash(
            _spec(FeatureSpec(id="fundamental.roa_ttm"), pit_source=None)
        )


# ── Polygon's request, faked: no network ─────────────────────────────────


class TestPolygonTimeframes:
    @pytest.fixture
    def polygon(self, monkeypatch):
        from standard_quant_tools.data import polygon_provider as module

        asked = []

        def pages(path, params, api_key):
            asked.append(dict(params))
            year = 2023
            if params["timeframe"] == "annual":
                yield {
                    "results": [
                        {
                            "filing_date": "2024-02-29",
                            "end_date": f"{year}-12-31",
                            "fiscal_year": str(year),
                            "fiscal_period": "FY",
                            "timeframe": "annual",
                            "financials": {
                                "income_statement": {
                                    "net_income_loss": {"value": 100.0}
                                }
                            },
                        }
                    ]
                }
            else:
                yield {
                    "results": [
                        {
                            "filing_date": "2023-05-05",
                            "end_date": f"{year}-03-31",
                            "fiscal_year": str(year),
                            "fiscal_period": "Q1",
                            "timeframe": "quarterly",
                            "financials": {
                                "income_statement": {"net_income_loss": {"value": 10.0}}
                            },
                        }
                    ]
                }

        monkeypatch.setattr(module, "_polygon_pages", pages)
        return module.PolygonProvider(api_key="not-a-real-key"), asked

    def test_the_default_asks_for_quarterly_records_alone(self, polygon):
        provider, asked = polygon
        out = provider.get_point_in_time_records(
            ["AAA"], "fundamentals", [NET_INCOME], "2023-01-01", "2023-12-31"
        )
        assert [p["timeframe"] for p in asked] == ["quarterly"]
        assert out["timeframe"].tolist() == ["quarterly"]

    def test_annual_records_come_back_labelled_and_dated_by_filing(self, polygon):
        provider, asked = polygon
        out = provider.get_point_in_time_records(
            ["AAA"],
            "fundamentals",
            [NET_INCOME],
            "2023-01-01",
            "2023-12-31",
            timeframes=("quarterly", "annual"),
        )
        assert [p["timeframe"] for p in asked] == ["quarterly", "annual"]
        annual = out[out["timeframe"] == "annual"]
        assert annual["fiscal_period"].tolist() == ["FY"]
        assert annual["available_time"].iloc[0] == pd.Timestamp("2024-02-29")
        assert annual[NET_INCOME].iloc[0] == 100.0

    def test_ttm_is_not_a_timeframe_with_a_filing_date(self, polygon):
        provider, _asked = polygon
        with pytest.raises(ValidationError, match="timeframes"):
            provider.get_point_in_time_records(
                ["AAA"],
                "fundamentals",
                [NET_INCOME],
                "2023-01-01",
                "2023-12-31",
                timeframes=("ttm",),
            )

    def test_the_signature_is_what_the_builder_detects(self, polygon):
        from standard_quant_tools.modeling.dataset.pit_features import (
            _takes_timeframes,
        )

        provider, _asked = polygon
        assert _takes_timeframes(provider)
