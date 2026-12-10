"""Fundamental ratios on hand-built statements: every ratio checked against
its hand value, TTM sums and refusals, missing items reported not zeroed."""

import pytest

from standard_quant_tools.data.statements import FinancialStatements, StatementPeriod
from standard_quant_tools.equity.fundamentals import (
    RATIO_DEFINITIONS,
    fundamental_ratios,
)
from standard_quant_tools.error import ValidationError

LATEST = {
    "revenue": 1000.0,
    "cost_of_revenue": 600.0,
    "gross_profit": 400.0,
    "operating_income": 200.0,
    "ebit": 200.0,
    "ebitda": 250.0,
    "interest_expense": 20.0,
    "pretax_income": 180.0,
    "income_tax": 45.0,
    "net_income": 135.0,
    "eps_diluted": 1.35,
    "shares_diluted": 100.0,
    "total_assets": 2000.0,
    "current_assets": 600.0,
    "cash_and_equivalents": 100.0,
    "current_liabilities": 300.0,
    "total_debt": 500.0,
    "total_equity": 1000.0,
    "shares_outstanding": 100.0,
    "operating_cash_flow": 180.0,
    "capital_expenditure": 60.0,
    "free_cash_flow": 120.0,
    "dividends_paid": 40.0,
}
PRIOR = {
    "revenue": 800.0,
    "net_income": 100.0,
    "eps_diluted": 1.0,
    "total_assets": 1800.0,
    "total_equity": 900.0,
}


def _annual(latest=None, prior=None, pit=True):
    return FinancialStatements(
        symbol="TEST",
        frequency="annual",
        source="hand",
        point_in_time=pit,
        periods=[
            StatementPeriod("2023-12-31", dict(PRIOR if prior is None else prior)),
            StatementPeriod("2024-12-31", dict(LATEST if latest is None else latest)),
        ],
    )


def _quarters(revenues, ends=None, extra=None):
    ends = (
        ends
        or [
            "2023-03-31",
            "2023-06-30",
            "2023-09-30",
            "2023-12-31",
            "2024-03-31",
            "2024-06-30",
            "2024-09-30",
            "2024-12-31",
        ][-len(revenues) :]
    )
    periods = []
    for end, rev in zip(ends, revenues):
        items = {
            "revenue": rev,
            "net_income": rev / 10.0,
            "eps_diluted": rev / 1000.0,
            "total_assets": 5000.0,
            "total_equity": 2000.0,
            "total_debt": 100.0,
            "cash_and_equivalents": 50.0,
        }
        items.update(extra or {})
        periods.append(StatementPeriod(end, items))
    return FinancialStatements("Q", "quarterly", "hand", True, periods)


def test_every_annual_ratio_equals_its_hand_value():
    out = fundamental_ratios(_annual(), price=20.0)
    r = out["ratios"]
    assert out["basis"] == "annual"
    assert out["as_of_period"] == "2024-12-31"
    assert out["market_cap"] == 2000.0
    assert out["enterprise_value"] == 2400.0  # 2000 + 500 - 100
    expected = {
        "pe": 2000 / 135,
        "pb": 2.0,
        "ps": 2.0,
        "ev_ebitda": 2400 / 250,
        "ev_sales": 2.4,
        "p_fcf": 2000 / 120,
        "fcf_yield": 120 / 2000,
        "earnings_yield": 135 / 2000,
        "dividend_yield": 40 / 2000,
        "gross_margin": 0.4,
        "operating_margin": 0.2,
        "net_margin": 0.135,
        "roa": 135 / 1900,  # average of 2000 and 1800
        "roe": 135 / 950,  # average of 1000 and 900
        "roic": 200 * (1 - 0.25) / (500 + 1000 - 100),
        "current_ratio": 2.0,
        "debt_to_equity": 0.5,
        "net_debt_to_ebitda": 400 / 250,
        "interest_coverage": 10.0,
        "asset_turnover": 1000 / 1900,
        "revenue_growth": 0.25,
        "eps_growth": 0.35,
        "fcf_margin": 0.12,
        "capex_to_revenue": 0.06,
        "accruals_ratio": (135 - 180) / 1900,
    }
    assert set(r) == set(expected) == set(RATIO_DEFINITIONS)
    for name, value in expected.items():
        assert r[name] == pytest.approx(value, rel=1e-12), name
    assert set(out["definitions"]) == set(r)
    assert out["inputs_used"]["effective_tax_rate"] == 0.25
    assert out["inputs_used"]["average_total_assets"] == 1900.0
    assert out["inputs_used"]["shares_source"].startswith("balance-sheet")
    assert out["warnings"] == [
        "market cap uses shares from balance-sheet shares_outstanding (2024-12-31)."
    ]


def test_market_cap_argument_wins_and_not_point_in_time_is_warned():
    out = fundamental_ratios(_annual(pit=False), market_cap=4000.0, price=1.0)
    assert out["market_cap"] == 4000.0
    assert out["ratios"]["pb"] == 4.0
    assert any("not point in time" in w for w in out["warnings"])


def test_ttm_is_the_hand_sum_of_four_quarters():
    out = fundamental_ratios(_quarters([100.0, 200.0, 300.0, 400.0]), market_cap=500.0)
    assert out["basis"] == "ttm"
    flows = out["inputs_used"]["flows"]
    assert flows["revenue"] == 1000.0
    assert flows["net_income"] == 100.0
    assert out["ratios"]["pe"] == 5.0
    assert out["ratios"]["ps"] == 0.5
    # no opening balance a quarter before the window: latest only, said so
    assert any("average total_assets uses the latest" in w for w in out["warnings"])
    assert out["ratios"]["roa"] == 100.0 / 5000.0
    assert out["ratios"]["revenue_growth"] is None


def test_ttm_refuses_three_quarters_and_says_why():
    out = fundamental_ratios(_quarters([100.0, 200.0, 300.0]), market_cap=500.0)
    assert out["inputs_used"]["flows"]["revenue"] is None
    assert out["ratios"]["pe"] is None
    assert out["ratios"]["ps"] is None
    assert any("4 consecutive" in w for w in out["warnings"])
    # stocks still work
    assert out["ratios"]["pb"] == 0.25


def test_ttm_refuses_a_gap_among_the_last_four_quarters():
    ends = ["2023-12-31", "2024-03-31", "2024-09-30", "2024-12-31"]
    out = fundamental_ratios(_quarters([1.0, 2.0, 3.0, 4.0], ends=ends), market_cap=5.0)
    assert out["ratios"]["ps"] is None


def test_ttm_growth_compares_the_prior_four_quarters():
    revs = [100.0, 100.0, 100.0, 100.0, 120.0, 130.0, 140.0, 110.0]
    out = fundamental_ratios(_quarters(revs), market_cap=1000.0)
    assert out["ratios"]["revenue_growth"] == pytest.approx(500 / 400 - 1, rel=1e-12)
    assert out["ratios"]["eps_growth"] == pytest.approx(0.5 / 0.4 - 1, rel=1e-12)
    assert out["inputs_used"]["opening_balance_period"] == "2023-12-31"


def test_latest_quarter_basis_is_not_annualised():
    out = fundamental_ratios(
        _quarters([100.0, 200.0, 300.0, 400.0]), market_cap=500.0, ttm=False
    )
    assert out["basis"] == "latest_quarter"
    assert out["ratios"]["ps"] == 500.0 / 400.0
    assert any("NOT annualised" in w for w in out["warnings"])


def test_negative_earnings_give_no_pe_with_the_reason():
    latest = dict(LATEST, net_income=-50.0)
    out = fundamental_ratios(_annual(latest=latest), price=20.0)
    assert out["ratios"]["pe"] is None
    assert any(w.startswith("pe is None: negative earnings") for w in out["warnings"])
    assert out["ratios"]["earnings_yield"] == -50.0 / 2000.0


def test_absent_debt_gives_no_enterprise_value():
    latest = {k: v for k, v in LATEST.items() if k != "total_debt"}
    out = fundamental_ratios(_annual(latest=latest), price=20.0)
    assert out["enterprise_value"] is None
    assert out["ratios"]["ev_ebitda"] is None
    assert out["ratios"]["debt_to_equity"] is None
    assert out["ratios"]["roic"] is None
    assert any(
        "enterprise value is None" in w and "total_debt" in w for w in out["warnings"]
    )


def test_missing_items_are_none_and_named_never_zero():
    latest = {
        k: v
        for k, v in LATEST.items()
        if k not in ("dividends_paid", "interest_expense")
    }
    out = fundamental_ratios(_annual(latest=latest), price=20.0)
    assert out["ratios"]["dividend_yield"] is None
    assert any("dividend_yield" in w and "dividends_paid" in w for w in out["warnings"])
    assert out["ratios"]["interest_coverage"] is None
    assert any("no interest expense" in w for w in out["warnings"])


def test_negative_equity_gives_no_debt_to_equity():
    latest = dict(LATEST, total_equity=-100.0)
    out = fundamental_ratios(_annual(latest=latest), price=20.0)
    assert out["ratios"]["debt_to_equity"] is None
    assert out["ratios"]["pb"] is None
    assert any("debt_to_equity is None: negative" in w for w in out["warnings"])


def test_derived_items_are_said():
    latest = {
        k: v for k, v in LATEST.items() if k not in ("free_cash_flow", "gross_profit")
    }
    out = fundamental_ratios(_annual(latest=latest), price=20.0)
    assert out["ratios"]["p_fcf"] == pytest.approx(2000 / 120, rel=1e-12)
    assert out["ratios"]["gross_margin"] == pytest.approx(0.4, rel=1e-12)
    assert any("free_cash_flow not reported; derived" in w for w in out["warnings"])


def test_shares_fall_back_to_diluted_and_say_so():
    latest = {k: v for k, v in LATEST.items() if k != "shares_outstanding"}
    out = fundamental_ratios(_annual(latest=latest), price=20.0)
    assert out["market_cap"] == 2000.0
    assert "shares_diluted" in out["inputs_used"]["shares_source"]


def test_no_price_means_no_valuation_ratios():
    out = fundamental_ratios(_annual())
    assert out["market_cap"] is None
    assert out["ratios"]["pe"] is None
    assert out["ratios"]["roe"] == pytest.approx(135 / 950, rel=1e-12)


def test_refusals():
    with pytest.raises(ValidationError, match="price"):
        fundamental_ratios(_annual(), price=-1.0)
    with pytest.raises(ValidationError, match="market_cap"):
        fundamental_ratios(_annual(), market_cap=float("nan"))
    with pytest.raises(ValidationError, match="FinancialStatements"):
        fundamental_ratios({"revenue": 1.0})
    with pytest.raises(ValidationError, match="no periods"):
        fundamental_ratios(FinancialStatements("X", "annual", "hand", True, []))
    dup = _annual()
    dup.periods[0].period_end = "2024-12-31"
    with pytest.raises(ValidationError, match="twice"):
        fundamental_ratios(dup)
