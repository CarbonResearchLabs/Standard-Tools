"""The equity runtime's fundamentals tools, called through dispatch against a
stub provider whose statements, market value and prices are planted, so each
figure the tool returns can be checked by hand."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import resolve
from standard_quant_tools.data.statements import FinancialStatements, StatementPeriod
from standard_quant_tools.error import QuantError


def _year(revenue, net_income, assets=1000.0, equity=500.0, debt=200.0, cash=50.0):
    return {
        "revenue": revenue,
        "cost_of_revenue": revenue * 0.6,
        "gross_profit": revenue * 0.4,
        "operating_income": revenue * 0.15,
        "ebit": revenue * 0.15,
        "ebitda": revenue * 0.2,
        "interest_expense": 10.0,
        "pretax_income": net_income / 0.8,
        "income_tax": net_income / 0.8 - net_income,
        "net_income": net_income,
        "eps_diluted": net_income / 100.0,
        "shares_diluted": 100.0,
        "total_assets": assets,
        "current_assets": 400.0,
        "cash_and_equivalents": cash,
        "receivables": 100.0,
        "inventory": 80.0,
        "ppe_net": 300.0,
        "total_liabilities": assets - equity,
        "current_liabilities": 200.0,
        "long_term_debt": debt,
        "total_debt": debt,
        "total_equity": equity,
        "retained_earnings": 250.0,
        "shares_outstanding": 100.0,
        "operating_cash_flow": net_income * 1.2,
        "capital_expenditure": 30.0,
        "free_cash_flow": net_income * 1.2 - 30.0,
        "depreciation_amortization": revenue * 0.05,
        "dividends_paid": 20.0,
        "sga_expense": revenue * 0.2,
    }


#: Each name's planted latest-year figures, and its market value.
COMPANIES = {
    "AAA": ([_year(1000.0, 80.0), _year(1100.0, 100.0)], 2000.0),
    "BBB": ([_year(1000.0, 50.0), _year(1000.0, 50.0)], 1000.0),
    "CCC": ([_year(900.0, 40.0), _year(950.0, 60.0)], 1500.0),
    "DDD": ([_year(1200.0, 90.0), _year(1300.0, 120.0)], 3000.0),
    "EEE": ([_year(800.0, -20.0), _year(800.0, -10.0)], 500.0),
}


class StubProvider:
    def get_financial_statements(self, symbol, frequency="annual"):
        if symbol not in COMPANIES:
            raise QuantError(f"unknown symbol {symbol}")
        years, _ = COMPANIES[symbol]
        return FinancialStatements(
            symbol,
            "annual",
            "stub",
            False,
            [
                StatementPeriod(end, dict(items))
                for end, items in zip(["2023-12-31", "2024-12-31"], years)
            ],
        )

    def get_financial_ratios(self, symbol):
        return SimpleNamespace(market_cap=COMPANIES[symbol][1])

    def get_ticker_info(self, symbol):
        sector = "Energy" if symbol == "EEE" else "Technology"
        return SimpleNamespace(name=f"{symbol} Inc.", sector=sector, industry="Widgets")

    def get_corporate_actions(self, symbol, start=None, end=None):
        return {
            "dividends": [{"date": "2024-03-01", "amount": 0.25}],
            "splits": [{"date": "2022-06-10", "ratio": 4.0}],
            "warnings": [],
        }

    def get_earnings_dates(self, symbol, limit=12):
        return {
            "events": [
                {
                    "date": "2024-10-30",
                    "eps_estimate": 1.0,
                    "eps_reported": 1.1,
                    "surprise_pct": 10.0,
                },
                {
                    "date": "2099-01-30",
                    "eps_estimate": 1.2,
                    "eps_reported": None,
                    "surprise_pct": None,
                },
            ][:limit],
            "warnings": [],
        }

    def get_ohlcv(self, symbol, start_date, end_date, interval="1d"):
        dates = pd.bdate_range(end=end_date, periods=320)
        rng = np.random.default_rng(1 if symbol == "SPY" else 2)
        market = np.random.default_rng(1).normal(0.0004, 0.01, len(dates))
        own = (
            market * 1.5 + rng.normal(0.0, 0.005, len(dates))
            if symbol != "SPY"
            else market
        )
        return pd.DataFrame({"Close": 100.0 * np.cumprod(1.0 + own)}, index=dates)


@pytest.fixture(autouse=True)
def stub(monkeypatch):
    from standard_quant_tools.data.factory import DataFactory

    monkeypatch.setattr(
        DataFactory, "get_provider", staticmethod(lambda *a, **k: StubProvider())
    )


def _call(tool, **arguments):
    return resolve("equity").dispatch(tool, arguments)


class TestAnalyzeFundamentals:
    def test_planted_ratios_come_back(self):
        out = _call("analyze_fundamentals", symbol="AAA")
        ratios = out["ratios"]
        assert ratios["pe"] == pytest.approx(2000.0 / 100.0)
        assert ratios["gross_margin"] == pytest.approx(0.4)
        assert ratios["revenue_growth"] == pytest.approx(1100.0 / 1000.0 - 1.0)
        # EV = market cap + debt - cash.
        assert out["enterprise_value"] == pytest.approx(2000.0 + 200.0 - 50.0)
        assert ratios["ev_ebitda"] == pytest.approx(2150.0 / 220.0)
        assert any("restated" in w or "point" in w for w in out["warnings"])

    def test_negative_earnings_give_a_null_pe_with_its_reason(self):
        out = _call("analyze_fundamentals", symbol="EEE")
        assert out["ratios"]["pe"] is None
        assert any("negative earnings" in w for w in out["warnings"])


class TestAccountingQuality:
    def test_every_score_reports_with_its_components(self):
        out = _call("score_accounting_quality", symbol="AAA")
        assert out["piotroski"]["max_possible"] >= 1
        assert 0 <= out["piotroski"]["score"] <= out["piotroski"]["max_possible"]
        assert out["altman"]["variant"] == "public_manufacturer"
        assert out["altman"]["score"] is not None
        assert out["altman"]["zone"] in ("safe", "grey", "distress")
        # Sloan accruals: (NI - CFO) / average assets = (100 - 120) / 1000.
        assert out["sloan_accruals"] == pytest.approx(-0.02)

    def test_one_refused_score_does_not_sink_the_others(self):
        # The private variant needs no market value; Beneish needs SG&A and
        # more, which the stub serves; nothing should be refused here, and a
        # refusal elsewhere would arrive as a warning, not an exception.
        out = _call("score_accounting_quality", symbol="BBB", altman_variant="private")
        assert out["altman"]["variant"] == "private"
        assert out["piotroski"]["score"] is not None


class TestPeers:
    def test_the_target_is_ranked_against_its_named_peers(self):
        out = _call(
            "compare_peer_fundamentals",
            symbol="DDD",
            peers=["AAA", "BBB", "CCC", "EEE"],
            metrics=["gross_margin", "revenue_growth", "pe"],
        )
        growth = out["metrics"]["revenue_growth"]
        # DDD grew 1300/1200 - 1 = 8.3%; peers 10%, 0%, 5.6%, 0%: median 2.8%.
        assert growth["target"] == pytest.approx(1300.0 / 1200.0 - 1.0)
        assert growth["peer_median"] == pytest.approx(
            np.median([0.1, 0.0, 950.0 / 900.0 - 1.0, 0.0])
        )
        assert growth["favorable"] is True
        assert set(out["peers_used"]) == {"AAA", "BBB", "CCC", "EEE"}

    def test_a_peer_that_cannot_be_scored_is_named_not_dropped(self):
        out = _call("compare_peer_fundamentals", symbol="AAA", peers=["BBB", "ZZZ"])
        assert "ZZZ" in out["failed"]

    def test_same_sector_only_keeps_the_targets_sector(self):
        out = _call(
            "compare_peer_fundamentals",
            symbol="AAA",
            peers=["BBB", "CCC", "EEE"],
            same_sector_only=True,
        )
        assert "EEE" in out["failed"] and "EEE" not in out["peers_used"]


class TestEventsAndTearsheet:
    def test_corporate_actions_and_earnings_dates(self):
        actions = _call("get_corporate_actions", symbol="AAA")
        assert actions["splits"][0]["ratio"] == 4.0
        earnings = _call("get_earnings_dates", symbol="AAA", limit=2)
        assert earnings["events"][0]["surprise_pct"] == 10.0
        assert earnings["events"][1]["eps_reported"] is None

    def test_the_tearsheet_recovers_a_planted_beta(self):
        out = _call("build_stock_tearsheet", symbol="AAA", end_date="2024-12-31")
        assert out["name"] == "AAA Inc."
        assert out["price"]["beta_1y"] == pytest.approx(1.5, abs=0.1)
        assert out["valuation"]["pe"] == pytest.approx(20.0)
        assert out["next_earnings_date"] == "2099-01-30"
        assert not math.isnan(out["price"]["volatility_1y"])

    def test_statements_come_back_in_the_canonical_vocabulary(self):
        out = _call("get_financial_statements", symbol="AAA", periods=1)
        assert len(out["periods"]) == 1
        assert out["periods"][0]["items"]["revenue"] == 1100.0
        assert out["point_in_time"] is False
