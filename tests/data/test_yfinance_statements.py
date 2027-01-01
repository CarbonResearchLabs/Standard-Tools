"""
Financial statements, corporate actions and earnings dates from yfinance.

Statements are mapped onto `data.statements.LINE_ITEMS` through one label
table: every canonical item has a Yahoo label, an outflow Yahoo presents as
negative is stored as a positive amount spent, gross profit and free cash
flow are derived only where Yahoo served no such line, and an item Yahoo
did not serve is absent from the period rather than zero.

The failure taxonomy is the one the ticker-info path follows: a symbol
Yahoo does not know is `DataNotFoundError`, a request that never got an
answer is retried and then `VendorUnavailableError`. yfinance's statement
reader catches its own request errors and returns an empty frame, so the
failure is read from its data layer -- the case `TestTheInstalledYfinance`
holds against the installed version's own code.

Nothing here reaches the network: `yf.Ticker` is replaced, or yfinance's
HTTP layer is.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.data import _cache as cache_module
from standard_quant_tools.data import yfinance_provider
from standard_quant_tools.data.base import DataProvider
from standard_quant_tools.data.statements import (
    LINE_ITEMS,
    POSITIVE_OUTFLOWS,
    FinancialStatements,
)
from standard_quant_tools.data.yfinance_provider import YFinanceProvider
from standard_quant_tools.error import (
    APIError,
    DataNotFoundError,
    InvalidSymbolError,
    ValidationError,
    VendorUnavailableError,
)

ANNUAL = [pd.Timestamp(f"{y}-12-31") for y in (2024, 2023, 2022, 2021)]  # newest first
QUARTERS = [
    pd.Timestamp(d)
    for d in ("2025-06-30", "2025-03-31", "2024-12-31", "2024-09-30", "2024-06-30")
]

INCOME = {
    "Total Revenue": 1000.0,
    "Cost Of Revenue": 600.0,
    "Gross Profit": 400.0,
    "Selling General And Administration": 100.0,
    "Research And Development": 50.0,
    "Operating Income": 250.0,
    "EBIT": 250.0,
    "EBITDA": 290.0,
    "Interest Expense": 10.0,
    "Pretax Income": 240.0,
    "Tax Provision": 50.0,
    "Net Income": 190.0,
    "Net Income Common Stockholders": 185.0,
    "Diluted EPS": 1.9,
    "Diluted Average Shares": 100.0,
    "Total Unusual Items": 0.0,
}
BALANCE = {
    "Total Assets": 2000.0,
    "Current Assets": 800.0,
    "Cash And Cash Equivalents": 300.0,
    "Accounts Receivable": 150.0,
    "Receivables": 170.0,
    "Inventory": 90.0,
    "Net PPE": 700.0,
    "Total Liabilities Net Minority Interest": 1100.0,
    "Current Liabilities": 400.0,
    "Long Term Debt": 500.0,
    "Total Debt": 600.0,
    "Stockholders Equity": 900.0,
    "Retained Earnings": 450.0,
    "Ordinary Shares Number": 98.0,
    "Working Capital": 400.0,
}
CASH_FLOW = {
    "Operating Cash Flow": 260.0,
    "Capital Expenditure": -70.0,
    "Free Cash Flow": 190.0,
    "Depreciation And Amortization": 40.0,
    "Cash Dividends Paid": -60.0,
    "Repurchase Of Capital Stock": -30.0,
    "Issuance Of Capital Stock": 5.0,
    "Changes In Cash": 12.0,
}

#: The canonical value each label above maps to (the period scale is 1).
EXPECTED = {
    "revenue": 1000.0,
    "cost_of_revenue": 600.0,
    "gross_profit": 400.0,
    "sga_expense": 100.0,
    "research_and_development": 50.0,
    "operating_income": 250.0,
    "ebit": 250.0,
    "ebitda": 290.0,
    "interest_expense": 10.0,
    "pretax_income": 240.0,
    "income_tax": 50.0,
    "net_income": 190.0,
    "eps_diluted": 1.9,
    "shares_diluted": 100.0,
    "total_assets": 2000.0,
    "current_assets": 800.0,
    "cash_and_equivalents": 300.0,
    "receivables": 150.0,
    "inventory": 90.0,
    "ppe_net": 700.0,
    "total_liabilities": 1100.0,
    "current_liabilities": 400.0,
    "long_term_debt": 500.0,
    "total_debt": 600.0,
    "total_equity": 900.0,
    "retained_earnings": 450.0,
    "shares_outstanding": 98.0,
    "operating_cash_flow": 260.0,
    "capital_expenditure": 70.0,
    "free_cash_flow": 190.0,
    "depreciation_amortization": 40.0,
    "dividends_paid": 60.0,
    "share_repurchases": 30.0,
    "share_issuance": 5.0,
}


def _frame(rows: Dict[str, float], ends: List[pd.Timestamp]) -> pd.DataFrame:
    """A yfinance statement: rows Yahoo labels, columns period ends newest
    first, each period scaled by its age so periods are told apart."""
    return pd.DataFrame(
        {end: {k: v * (1 + i) for k, v in rows.items()} for i, end in enumerate(ends)},
        dtype=float,
    )


class Ticker:
    """`yf.Ticker`, serving whatever the test sets on it."""

    def __init__(self, symbol: str, **served: Any) -> None:
        self.symbol = symbol
        self.served = served
        self.info = served.get("info", {"financialCurrency": "USD"})

    def __getattr__(self, name: str) -> Any:
        served = self.__dict__.get("served", {})
        if name in served:
            value = served[name]
            if isinstance(value, BaseException):
                raise value
            return value() if callable(value) else value
        if name in (
            "income_stmt",
            "balance_sheet",
            "cashflow",
            "quarterly_income_stmt",
            "quarterly_balance_sheet",
            "quarterly_cashflow",
        ):
            return pd.DataFrame()
        raise AttributeError(name)


def full(**overrides: Any) -> Dict[str, Any]:
    served: Dict[str, Any] = {
        "income_stmt": _frame(INCOME, ANNUAL),
        "balance_sheet": _frame(BALANCE, ANNUAL),
        "cashflow": _frame(CASH_FLOW, ANNUAL),
        "quarterly_income_stmt": _frame(INCOME, QUARTERS),
        "quarterly_balance_sheet": _frame(BALANCE, QUARTERS),
        "quarterly_cashflow": _frame(CASH_FLOW, QUARTERS),
    }
    served.update(overrides)
    return served


@pytest.fixture
def sleeps(monkeypatch) -> List[float]:
    taken: List[float] = []
    monkeypatch.setattr("time.sleep", lambda s: taken.append(s))
    return taken


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch, sleeps):
    monkeypatch.setattr(cache_module, "_CACHE_ROOT", tmp_path / "cache")


@pytest.fixture
def serve(monkeypatch):
    """Serve `Ticker(symbol, **served)` for every `yf.Ticker` call; returns
    the list of symbols asked for."""
    asked: List[str] = []

    def install(**served: Any) -> List[str]:
        def make(symbol, *_a, **_k):
            asked.append(symbol)
            return Ticker(symbol, **served)

        monkeypatch.setattr(yfinance_provider.yf, "Ticker", make)
        return asked

    return install


def _statements(**kwargs) -> FinancialStatements:
    return YFinanceProvider().get_financial_statements("ACME", **kwargs)


# ── the label table ──────────────────────────────────────────────────────


class TestTheLabelTable:
    def test_every_canonical_item_has_a_yahoo_label(self):
        mapped = {
            item
            for table in yfinance_provider._YAHOO_STATEMENT_LABELS.values()
            for item in table
        }
        assert mapped == set(LINE_ITEMS)

    def test_the_flipped_items_are_canonical_outflows(self):
        assert yfinance_provider._YAHOO_PRESENTED_NEGATIVE <= set(POSITIVE_OUTFLOWS)

    def test_every_label_maps_to_its_canonical_value(self, serve):
        serve(**full())
        result = _statements()
        latest = result.periods[-1]
        assert latest.period_end == "2024-12-31"
        assert latest.items == EXPECTED

    def test_raw_camel_case_keys_map_too(self, serve):
        raw = {label.replace(" ", ""): v for label, v in INCOME.items()}
        serve(**full(income_stmt=_frame(raw, ANNUAL)))
        items = _statements().periods[-1].items
        assert items["revenue"] == 1000.0 and items["eps_diluted"] == 1.9

    def test_net_income_is_the_bottom_line_not_the_common_holders(self, serve):
        serve(**full())
        assert _statements().periods[-1].items["net_income"] == 190.0

    def test_a_fallback_fills_only_where_the_preferred_line_is_empty(self, serve):
        income = _frame(INCOME, ANNUAL)
        income.loc["Net Income", ANNUAL[0]] = np.nan
        balance = _frame(BALANCE, ANNUAL).drop(index="Accounts Receivable")
        serve(**full(income_stmt=income, balance_sheet=balance))
        periods = _statements().periods
        assert periods[-1].items["net_income"] == 185.0  # fallback, newest
        assert periods[-2].items["net_income"] == 190.0 * 2  # preferred
        assert periods[-1].items["receivables"] == 170.0

    def test_unmapped_labels_are_listed(self, serve):
        serve(**full())
        unmapped = _statements().unmapped
        assert {"Total Unusual Items", "Working Capital", "Changes In Cash"} <= set(
            unmapped
        )
        assert "Total Revenue" not in unmapped
        # a mapped label that lost to its preferred one is not "unmapped"
        assert "Net Income Common Stockholders" not in unmapped


# ── signs, derivations, absences ────────────────────────────────────────


class TestSignsAndDerivations:
    def test_outflows_are_stored_as_positive_amounts_spent(self, serve):
        serve(**full())
        items = _statements().periods[-1].items
        assert items["capital_expenditure"] == 70.0
        assert items["dividends_paid"] == 60.0
        assert items["share_repurchases"] == 30.0
        assert items["interest_expense"] == 10.0  # Yahoo already positive
        assert items["share_issuance"] == 5.0  # an inflow, untouched
        assert (
            items["free_cash_flow"]
            == items["operating_cash_flow"] - items["capital_expenditure"]
        )

    def test_gross_profit_and_fcf_are_derived_only_when_missing(self, serve):
        income = _frame(INCOME, ANNUAL).drop(index="Gross Profit")
        cash = _frame(CASH_FLOW, ANNUAL).drop(index="Free Cash Flow")
        serve(**full(income_stmt=income, cashflow=cash))
        result = _statements()
        newest = result.periods[-1].items
        assert newest["gross_profit"] == 1000.0 - 600.0
        assert newest["free_cash_flow"] == 260.0 - 70.0
        notes = " ".join(result.warnings)
        assert "gross_profit derived as revenue - cost_of_revenue" in notes
        assert "free_cash_flow derived as operating_cash_flow" in notes

    def test_a_served_line_is_never_replaced_by_a_derivation(self, serve):
        income = _frame(INCOME, ANNUAL)
        income.loc["Gross Profit"] = 123.0  # Yahoo's figure, whatever it is
        serve(**full(income_stmt=income))
        result = _statements()
        assert all(p.items["gross_profit"] == 123.0 for p in result.periods)
        assert not any("derived" in w for w in result.warnings)

    def test_no_derivation_without_both_inputs(self, serve):
        income = _frame(INCOME, ANNUAL).drop(index=["Gross Profit", "Cost Of Revenue"])
        serve(**full(income_stmt=income))
        items = _statements().periods[-1].items
        assert "gross_profit" not in items and "cost_of_revenue" not in items

    def test_an_absent_item_is_absent_never_zero(self, serve):
        balance = _frame(BALANCE, ANNUAL).drop(index="Inventory")
        balance.loc["Long Term Debt", ANNUAL[0]] = np.nan
        serve(**full(balance_sheet=balance))
        result = _statements()
        assert all("inventory" not in p.items for p in result.periods)
        assert "long_term_debt" not in result.periods[-1].items
        assert result.periods[-2].items["long_term_debt"] == 1000.0
        assert np.isnan(result.to_frame()["inventory"]).all()

    def test_a_reported_zero_is_kept(self, serve):
        income = _frame(INCOME, ANNUAL)
        income.loc["Research And Development"] = 0.0
        serve(**full(income_stmt=income))
        assert _statements().periods[-1].items["research_and_development"] == 0.0


# ── periods and the set's own facts ─────────────────────────────────────


class TestPeriods:
    def test_latest_bounds(self, serve):
        serve(**full())
        result = _statements()
        assert result.latest() == [result.periods[-1]]
        assert result.latest(2) == result.periods[-2:]
        assert result.latest(0) == []
        assert result.latest(100) == result.periods
        with pytest.raises(ValueError, match="non-negative"):
            result.latest(-1)

    def test_annual_periods_oldest_first(self, serve):
        serve(**full())
        result = _statements()
        assert [p.period_end for p in result.periods] == [
            "2021-12-31",
            "2022-12-31",
            "2023-12-31",
            "2024-12-31",
        ]
        assert result.frequency == "annual"
        assert result.periods[0].items["revenue"] == 4000.0  # the oldest column

    def test_quarterly_reads_the_quarterly_statements(self, serve):
        serve(**full())
        result = _statements(frequency="quarterly")
        assert result.frequency == "quarterly"
        assert [p.period_end for p in result.periods] == [
            "2024-06-30",
            "2024-09-30",
            "2024-12-31",
            "2025-03-31",
            "2025-06-30",
        ]

    def test_statements_are_merged_by_period_end(self, serve):
        # the balance sheet holds one period the others do not
        balance = _frame(BALANCE, ANNUAL + [pd.Timestamp("2020-12-31")])
        serve(**full(balance_sheet=balance))
        result = _statements()
        first = result.periods[0]
        assert first.period_end == "2020-12-31"
        assert "total_assets" in first.items and "revenue" not in first.items
        assert set(EXPECTED) == set(result.periods[-1].items)

    def test_an_all_nan_period_is_dropped(self, serve):
        frames = {
            name: _frame(rows, ANNUAL)
            for name, rows in (
                ("income_stmt", INCOME),
                ("balance_sheet", BALANCE),
                ("cashflow", CASH_FLOW),
            )
        }
        for frame in frames.values():
            frame[ANNUAL[-1]] = np.nan
        serve(**full(**frames))
        assert len(_statements().periods) == 3

    def test_not_point_in_time_and_said_so(self, serve):
        serve(**full())
        result = _statements()
        assert result.point_in_time is False
        assert result.source == "yfinance"
        assert all(p.filed is None for p in result.periods)
        assert any("restated" in w and "filing date" in w for w in result.warnings)

    def test_currency_from_info(self, serve):
        serve(**full(info={"financialCurrency": "EUR"}))
        assert _statements().currency == "EUR"

    def test_currency_unknown_is_said(self, serve):
        serve(**full(info=RuntimeError("info down")))
        result = _statements()
        assert result.currency is None
        assert any("currency unknown" in w.lower() for w in result.warnings)

    def test_a_missing_statement_is_named(self, serve):
        serve(**full(cashflow=pd.DataFrame()))
        result = _statements()
        assert "operating_cash_flow" not in result.periods[-1].items
        assert any("cash_flow" in w for w in result.warnings)

    def test_an_unknown_frequency_is_refused(self, serve):
        serve(**full())
        with pytest.raises(ValidationError):
            _statements(frequency="monthly")

    def test_an_empty_symbol_is_refused(self):
        with pytest.raises(InvalidSymbolError):
            YFinanceProvider().get_financial_statements("")


# ── the failure taxonomy ────────────────────────────────────────────────


def _swallowed(status: int, text: str):
    """A statement read that met an HTTP error yfinance caught: recorded in
    the data layer as yfinance's request methods would, then an empty
    frame -- what yfinance's fundamentals reader returns."""

    def read():
        record = yfinance_provider._YF_REQUESTS.get()
        assert record is not None, "read outside a provider read"
        record.add("cache_get", RuntimeError(f"HTTP Error {status}: {text}"))
        return pd.DataFrame()

    return read


class TestFailures:
    def test_an_unknown_symbol_is_not_found(self, serve, sleeps):
        serve()  # every statement empty, as Yahoo answers an unknown symbol
        with pytest.raises(DataNotFoundError, match="ZZZZ"):
            YFinanceProvider().get_financial_statements("ZZZZ")
        assert sleeps == []  # an answer, not retried

    def test_frames_with_no_mapped_line_are_not_found(self, serve):
        only = pd.DataFrame({ANNUAL[0]: {"Something Else": 1.0}})
        serve(income_stmt=only, balance_sheet=only, cashflow=only)
        with pytest.raises(DataNotFoundError):
            _statements()

    def test_a_swallowed_5xx_is_the_vendors_after_retries(self, serve, sleeps):
        serve(**full(cashflow=_swallowed(503, "Service Unavailable")))
        with pytest.raises(VendorUnavailableError, match="503") as caught:
            _statements()
        assert caught.value.status == 503
        assert len(sleeps) == yfinance_provider._ATTEMPTS - 1

    def test_a_raised_transport_error_is_the_vendors(self, serve, sleeps):
        serve(**full(income_stmt=ConnectionError("Failed to connect")))
        with pytest.raises(VendorUnavailableError):
            _statements()
        assert len(sleeps) == yfinance_provider._ATTEMPTS - 1

    def test_a_404_is_not_found(self, serve):
        serve(income_stmt=RuntimeError("HTTP Error 404: Not Found"))
        with pytest.raises(DataNotFoundError):
            _statements()

    def test_an_unrecognised_error_is_an_api_error(self, serve):
        serve(**full(income_stmt=KeyError("timeseries")))
        with pytest.raises(APIError, match="annual financial statements"):
            _statements()


# ── corporate actions ───────────────────────────────────────────────────

NY = "America/New_York"


def _actions() -> pd.DataFrame:
    index = pd.DatetimeIndex(
        ["2020-08-07", "2020-08-31", "2021-02-05", "2024-06-10"]
    ).tz_localize(NY)
    return pd.DataFrame(
        {"Dividends": [0.82, 0.0, 0.205, 0.25], "Stock Splits": [0.0, 4.0, 0.0, 0.0]},
        index=index,
    )


class TestCorporateActions:
    def test_shape_and_order(self, serve):
        serve(actions=_actions())
        result = YFinanceProvider().get_corporate_actions("ACME")
        assert set(result) == {"dividends", "splits", "warnings"}
        assert result["dividends"] == [
            {"date": "2020-08-07", "amount": 0.82},
            {"date": "2021-02-05", "amount": 0.205},
            {"date": "2024-06-10", "amount": 0.25},
        ]
        assert result["splits"] == [{"date": "2020-08-31", "ratio": 4.0}]
        assert any("ex-date" in w for w in result["warnings"])

    def test_the_window_is_inclusive(self, serve):
        serve(actions=_actions())
        result = YFinanceProvider().get_corporate_actions(
            "ACME", start="2020-08-31", end="2021-02-05"
        )
        assert [d["date"] for d in result["dividends"]] == ["2021-02-05"]
        assert result["splits"] == [{"date": "2020-08-31", "ratio": 4.0}]

    def test_falls_back_to_dividends_and_splits(self, serve):
        frame = _actions()
        serve(
            actions=pd.DataFrame(),
            dividends=frame["Dividends"][frame["Dividends"] > 0],
            splits=frame["Stock Splits"][frame["Stock Splits"] > 0],
        )
        result = YFinanceProvider().get_corporate_actions("ACME")
        assert len(result["dividends"]) == 3 and len(result["splits"]) == 1

    def test_none_is_an_answer_and_said(self, serve):
        empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([], tz=NY))
        serve(actions=pd.DataFrame(), dividends=empty, splits=empty)
        result = YFinanceProvider().get_corporate_actions("ACME")
        assert result["dividends"] == [] and result["splits"] == []
        assert any("no dividends or splits" in w for w in result["warnings"])

    def test_bad_dates_are_refused(self, serve):
        serve(actions=_actions())
        with pytest.raises(ValidationError):
            YFinanceProvider().get_corporate_actions("ACME", start="not a date")
        with pytest.raises(ValidationError):
            YFinanceProvider().get_corporate_actions(
                "ACME", start="2024-01-01", end="2023-01-01"
            )

    def test_a_swallowed_5xx_is_the_vendors(self, serve):
        empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([], tz=NY))
        serve(actions=_swallowed(502, "Bad Gateway"), dividends=empty, splits=empty)
        with pytest.raises(VendorUnavailableError, match="502"):
            YFinanceProvider().get_corporate_actions("ACME")


# ── earnings dates ──────────────────────────────────────────────────────


def _earnings(limit: int = 12) -> pd.DataFrame:
    stamps = pd.DatetimeIndex(
        ["2025-10-30 16:30", "2025-07-31 16:30", "2025-05-01 16:30", "2025-04-02 10:00"]
    ).tz_localize(NY)
    frame = pd.DataFrame(
        {
            "EPS Estimate": [1.75, 1.43, 1.62, np.nan],
            "Reported EPS": [np.nan, 1.57, 1.65, np.nan],
            "Surprise(%)": [np.nan, 9.79, 1.85, np.nan],
            "Event Type": ["Earnings", "Earnings", "Earnings", "Meeting"],
        },
        index=pd.DatetimeIndex(stamps, name="Earnings Date"),
    )
    return frame.iloc[:limit]


class TestEarningsDates:
    def test_shape_and_order(self, serve):
        asked: Dict[str, Any] = {}

        def get_earnings_dates(limit=12):
            asked["limit"] = limit
            return _earnings(limit)

        serve(get_earnings_dates=lambda: get_earnings_dates)
        result = YFinanceProvider().get_earnings_dates("ACME", limit=8)
        assert asked["limit"] == 8
        events = result["events"]
        assert [e["date"][:10] for e in events] == [
            "2025-05-01",
            "2025-07-31",
            "2025-10-30",
        ]
        assert events[1] == {
            "date": "2025-07-31T16:30:00-04:00",
            "eps_estimate": 1.43,
            "eps_reported": 1.57,
            "surprise_pct": 9.79,
        }
        assert events[-1]["eps_reported"] is None  # scheduled
        notes = " ".join(result["warnings"])
        assert "not the point-in-time consensus" in notes
        assert "not normalized" in notes
        assert "1 non-earnings event" in notes

    def test_falls_back_to_the_property(self, serve):
        serve(earnings_dates=_earnings())
        assert len(YFinanceProvider().get_earnings_dates("ACME")["events"]) == 3

    def test_none_is_not_found(self, serve):
        serve(get_earnings_dates=lambda: (lambda limit=12: None))
        with pytest.raises(DataNotFoundError):
            YFinanceProvider().get_earnings_dates("ZZZZ")

    @pytest.mark.parametrize("limit", [0, 101, 2.5, True, "12"])
    def test_a_bad_limit_is_refused(self, serve, limit):
        serve(earnings_dates=_earnings())
        with pytest.raises(ValidationError):
            YFinanceProvider().get_earnings_dates("ACME", limit=limit)

    def test_a_rate_limit_is_the_vendors(self, serve):
        from yfinance.exceptions import YFRateLimitError

        def get_earnings_dates(limit=12):
            raise YFRateLimitError()

        serve(get_earnings_dates=lambda: get_earnings_dates)
        with pytest.raises(VendorUnavailableError) as caught:
            YFinanceProvider().get_earnings_dates("ACME")
        assert caught.value.status == 429


# ── a provider without the capability ───────────────────────────────────


class _BarsOnly(DataProvider):
    def get_ohlcv(self, *a, **k):  # pragma: no cover - not called
        raise AssertionError

    async def get_ohlcv_async(self, *a, **k):  # pragma: no cover
        raise AssertionError

    def get_ticker_info(self, symbol):  # pragma: no cover
        raise AssertionError

    def get_financial_ratios(self, symbol):  # pragma: no cover
        raise AssertionError

    def get_metadata(self, symbol, interval="1d"):  # pragma: no cover
        raise AssertionError


class TestTheBaseClassRefuses:
    @pytest.mark.parametrize(
        "call,what",
        [
            (lambda p: p.get_financial_statements("ACME"), "financial statements"),
            (lambda p: p.get_corporate_actions("ACME"), "corporate actions"),
            (lambda p: p.get_earnings_dates("ACME"), "earnings dates"),
        ],
    )
    def test_by_name_with_where_to_go(self, call, what):
        with pytest.raises(NotImplementedError) as caught:
            call(_BarsOnly())
        message = str(caught.value)
        assert "_BarsOnly" in message and what in message
        assert "YFinanceProvider" in message


# ── the installed yfinance, its HTTP layer stubbed ──────────────────────


class _Response:
    def __init__(self, status: int, body: Any, url: str) -> None:
        self.status_code = status
        self.reason = {200: "OK", 503: "Service Unavailable"}.get(status, "")
        self.text = body if isinstance(body, str) else json.dumps(body)
        self.content = self.text.encode()
        self.url = url
        self.ok = status < 400

    def json(self, **_kw):
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if not self.ok:
            try:
                from yfinance._http import HTTPError  # yfinance 1.x
            except ImportError:
                from curl_cffi.requests.exceptions import HTTPError
            raise HTTPError(f"HTTP Error {self.status_code}: {self.reason}", 0, self)


def _series(symbol: str, keys: Optional[List[str]] = None) -> dict:
    result = [{"meta": {"symbol": [symbol], "type": ["annualTotalRevenue"]}}]
    if keys:
        result = [
            {
                "meta": {"symbol": [symbol], "type": [key]},
                "timestamp": [1735603200],
                key: [{"asOfDate": "2024-12-31", "reportedValue": {"raw": 1000.0}}],
            }
            for key in keys
        ]
    return {"timeseries": {"result": result, "error": None}}


class TestTheInstalledYfinance:
    @pytest.fixture
    def yahoo(self, monkeypatch):
        from yfinance.data import YfData

        if not callable(getattr(YfData, "_make_request", None)) or not hasattr(
            getattr(YfData, "cache_get", None), "cache_clear"
        ):
            pytest.skip("this yfinance has no request layer of the shape stubbed here")

        def install(answer):
            def request(self, url, *_a, **_k):
                if "fundamentals-timeseries" in url:
                    step = answer(url) if callable(answer) else answer
                    return _Response(*step, url)
                if "quoteSummary" in url or "v7/finance/quote" in url:
                    return _Response(200, {"quoteSummary": {"result": []}}, url)
                raise AssertionError(f"unexpected request: {url}")

            monkeypatch.setattr(YfData, "_make_request", request)
            YfData.cache_get.cache_clear()

        yield install
        YfData.cache_get.cache_clear()

    def test_a_5xx_yfinance_swallows_is_the_vendors(self, yahoo, sleeps):
        yahoo((503, "<html>Service Unavailable</html>"))
        with pytest.raises(VendorUnavailableError, match="503"):
            YFinanceProvider().get_financial_statements("AAPL")
        assert len(sleeps) == yfinance_provider._ATTEMPTS - 1

    def test_yahoos_empty_answer_is_not_found(self, yahoo, sleeps):
        yahoo((200, _series("ZZZZ")))
        with pytest.raises(DataNotFoundError, match="ZZZZ"):
            YFinanceProvider().get_financial_statements("ZZZZ")
        assert sleeps == []

    def test_an_answer_maps(self, yahoo):
        def answer(url):
            if "annualTotalRevenue" in url:
                return (200, _series("AAPL", ["annualTotalRevenue"]))
            return (200, _series("AAPL", ["annualTotalAssets"]))

        yahoo(answer)
        result = YFinanceProvider().get_financial_statements("AAPL")
        assert result.periods[-1].period_end == "2024-12-31"
        assert result.periods[-1].items["revenue"] == 1000.0


class TestEarningsCalendar:
    @pytest.mark.parametrize("dates", [[], [None], ["bad"], [pd.NaT], [1, 2]])
    def test_retain_history_failure_when_calendar_is_ambiguous(
        self, monkeypatch, dates
    ):
        provider = YFinanceProvider()
        issue = VendorUnavailableError("no response")

        def query(symbol, what, fn):
            if what == "earnings dates":
                raise issue
            return {"Earnings Date": dates}, []

        monkeypatch.setattr(provider, "_ticker_read", query)
        with pytest.raises(VendorUnavailableError) as err:
            provider.get_earnings_dates("XYZ")
        assert err.value is issue

    def test_single_scheduled_date_never_claims_a_release_or_estimate(
        self, monkeypatch
    ):
        provider = YFinanceProvider()

        def query(symbol, what, fn):
            if what == "earnings dates":
                raise VendorUnavailableError("history failed")
            return {"Earnings Date": [pd.Timestamp("2026-11-02").date()]}, []

        monkeypatch.setattr(provider, "_ticker_read", query)
        out = provider.get_earnings_dates("XYZ")
        assert out["events"] == [
            dict(
                date="2026-11-02",
                eps_reported=None,
                eps_estimate=None,
                surprise_pct=None,
            )
        ]
        assert "scheduled" in out["warnings"][0]
