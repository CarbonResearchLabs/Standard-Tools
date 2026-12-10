"""Piotroski, Altman, Beneish and Sloan on hand-built annual statements,
checked against hand-computed textbook values."""

import pytest

from standard_quant_tools.data.statements import FinancialStatements, StatementPeriod
from standard_quant_tools.equity.accounting_quality import (
    _altman_zone,
    altman_z_score,
    beneish_m_score,
    piotroski_f_score,
    sloan_accruals,
)
from standard_quant_tools.error import ValidationError


def _fs(*years, frequency="annual", pit=True):
    ends = ["2022-12-31", "2023-12-31", "2024-12-31"][-len(years) :]
    return FinancialStatements(
        "TEST",
        frequency,
        "hand",
        pit,
        [StatementPeriod(e, dict(y)) for e, y in zip(ends, years)],
    )


BASE = {
    "net_income": 50.0,
    "total_assets": 1000.0,
    "operating_cash_flow": 60.0,
    "long_term_debt": 300.0,
    "current_assets": 400.0,
    "current_liabilities": 200.0,
    "shares_outstanding": 100.0,
    "gross_profit": 300.0,
    "revenue": 1000.0,
}
BETTER = {
    "net_income": 100.0,
    "total_assets": 1000.0,
    "operating_cash_flow": 150.0,
    "long_term_debt": 200.0,
    "current_assets": 500.0,
    "current_liabilities": 200.0,
    "shares_outstanding": 100.0,
    "gross_profit": 450.0,
    "revenue": 1200.0,
}
WORSE = {
    "net_income": -10.0,
    "total_assets": 1000.0,
    "operating_cash_flow": -20.0,
    "long_term_debt": 400.0,
    "current_assets": 300.0,
    "current_liabilities": 200.0,
    "shares_outstanding": 120.0,
    "gross_profit": 200.0,
    "revenue": 900.0,
}


# ---------------------------------------------------------------- Piotroski


def test_piotroski_improving_on_all_nine_scores_nine():
    out = piotroski_f_score(_fs(BASE, BETTER))
    assert out["score"] == 9
    assert out["max_possible"] == 9
    assert all(s["value"] == 1 for s in out["signals"].values())
    assert out["assets_scale"] == "year-end total assets"


def test_piotroski_deteriorating_on_all_nine_scores_zero():
    out = piotroski_f_score(_fs(BASE, WORSE))
    assert out["score"] == 0
    assert out["max_possible"] == 9


def test_piotroski_missing_data_lowers_max_possible_not_score():
    better = {
        k: v for k, v in BETTER.items() if k not in ("current_assets", "long_term_debt")
    }
    out = piotroski_f_score(_fs(BASE, better))
    assert out["score"] == 7
    assert out["max_possible"] == 7
    assert out["signals"]["current_ratio_rose"]["value"] is None
    assert out["signals"]["leverage_fell"]["value"] is None
    assert any("current_assets_t" in w for w in out["warnings"])
    assert any("7 of 9" in w for w in out["warnings"])


def test_piotroski_uses_beginning_assets_with_three_years():
    first = dict(BASE, total_assets=2000.0)
    out = piotroski_f_score(_fs(first, BASE, BETTER))
    assert out["assets_scale"] == "beginning-of-year total assets"
    # ROA_t = 100/1000 against ROA_{t-1} = 50/2000
    assert out["signals"]["roa_improved"]["inputs"]["assets_scale_t1"] == 2000.0
    # leverage over AVERAGE assets: 200/1000 = 0.2 against 300/1500 = 0.2,
    # not lower, so the signal is 0 where year-end assets gave 1
    assert out["signals"]["leverage_fell"]["inputs"]["average_assets_t1"] == 1500.0
    assert out["signals"]["leverage_fell"]["value"] == 0
    assert out["score"] == 8 and out["max_possible"] == 9


def test_piotroski_refuses_quarterly_and_one_year():
    with pytest.raises(ValidationError, match="annual"):
        piotroski_f_score(_fs(BASE, BETTER, frequency="quarterly"))
    with pytest.raises(ValidationError, match="at least 2"):
        piotroski_f_score(_fs(BETTER))


# ---------------------------------------------------------------- Altman

ALTMAN_YEAR = {
    "total_assets": 1000.0,
    "current_assets": 400.0,
    "current_liabilities": 250.0,
    "retained_earnings": 300.0,
    "ebit": 120.0,
    "total_liabilities": 600.0,
    "total_equity": 400.0,
    "revenue": 1500.0,
}


def test_altman_public_worked_example():
    out = altman_z_score(_fs(ALTMAN_YEAR), market_cap=900.0)
    # A = 150/1000, B = 300/1000, C = 120/1000, D = 900/600, E = 1500/1000
    hand = 1.2 * 0.15 + 1.4 * 0.3 + 3.3 * 0.12 + 0.6 * 1.5 + 1.0 * 1.5
    assert out["score"] == pytest.approx(hand, abs=1e-9)
    assert out["score"] == pytest.approx(3.396, abs=1e-9)
    assert out["zone"] == "safe"
    assert out["components"]["D"] == pytest.approx(1.5, abs=1e-12)
    assert any("1946-1965" in w for w in out["warnings"])
    assert any("financial" in w for w in out["warnings"])


def test_altman_private_and_non_manufacturer_use_book_equity():
    d = 400.0 / 600.0
    private = altman_z_score(_fs(ALTMAN_YEAR), None, variant="private")
    hand = 0.717 * 0.15 + 0.847 * 0.3 + 3.107 * 0.12 + 0.420 * d + 0.998 * 1.5
    assert private["score"] == pytest.approx(hand, abs=1e-9)
    nonman = altman_z_score(_fs(ALTMAN_YEAR), None, variant="non_manufacturer")
    hand2 = 6.56 * 0.15 + 3.26 * 0.3 + 6.72 * 0.12 + 1.05 * d
    assert nonman["score"] == pytest.approx(hand2, abs=1e-9)
    assert "E" not in nonman["components"]
    assert nonman["zone"] == "safe"  # 2.7713... > 2.6


def test_altman_zone_boundaries():
    assert _altman_zone(1.8099, "public_manufacturer") == "distress"
    assert _altman_zone(1.81, "public_manufacturer") == "grey"
    assert _altman_zone(2.99, "public_manufacturer") == "grey"
    assert _altman_zone(2.9901, "public_manufacturer") == "safe"
    assert _altman_zone(1.0999, "non_manufacturer") == "distress"
    assert _altman_zone(1.1, "non_manufacturer") == "grey"
    assert _altman_zone(2.6, "non_manufacturer") == "grey"
    assert _altman_zone(2.61, "non_manufacturer") == "safe"
    assert _altman_zone(1.22, "private") == "distress"
    assert _altman_zone(2.91, "private") == "safe"


def test_altman_distress_firm():
    weak = dict(
        ALTMAN_YEAR,
        current_assets=200.0,
        retained_earnings=-200.0,
        ebit=-50.0,
        revenue=500.0,
    )
    out = altman_z_score(_fs(weak), market_cap=100.0)
    hand = 1.2 * -0.05 + 1.4 * -0.2 + 3.3 * -0.05 + 0.6 * (100 / 600) + 0.5
    assert out["score"] == pytest.approx(hand, abs=1e-9)
    assert out["zone"] == "distress"


def test_altman_missing_component_gives_no_score():
    year = {k: v for k, v in ALTMAN_YEAR.items() if k != "retained_earnings"}
    out = altman_z_score(_fs(year), market_cap=900.0)
    assert out["score"] is None and out["zone"] is None
    assert out["components"]["B"] is None
    assert any("retained_earnings" in w for w in out["warnings"])


def test_altman_refusals():
    with pytest.raises(ValidationError, match="market_cap"):
        altman_z_score(_fs(ALTMAN_YEAR), None)
    with pytest.raises(ValidationError, match="market_cap"):
        altman_z_score(_fs(ALTMAN_YEAR), -5.0)
    with pytest.raises(ValidationError, match="variant"):
        altman_z_score(_fs(ALTMAN_YEAR), 900.0, variant="bank")
    with pytest.raises(ValidationError, match="annual"):
        altman_z_score(_fs(ALTMAN_YEAR, frequency="quarterly"), 900.0)


# ---------------------------------------------------------------- Beneish

B_PRIOR = {
    "receivables": 100.0,
    "revenue": 1000.0,
    "gross_profit": 400.0,
    "current_assets": 300.0,
    "ppe_net": 400.0,
    "total_assets": 1000.0,
    "depreciation_amortization": 50.0,
    "sga_expense": 100.0,
    "current_liabilities": 150.0,
    "long_term_debt": 250.0,
    "net_income": 80.0,
    "operating_cash_flow": 80.0,
}
B_LATEST = {
    "receivables": 180.0,
    "revenue": 1200.0,
    "gross_profit": 420.0,
    "current_assets": 400.0,
    "ppe_net": 450.0,
    "total_assets": 1200.0,
    "depreciation_amortization": 50.0,
    "sga_expense": 132.0,
    "current_liabilities": 200.0,
    "long_term_debt": 300.0,
    "net_income": 100.0,
    "operating_cash_flow": 40.0,
}


def test_beneish_hand_computed_indices_and_score():
    out = beneish_m_score(_fs(B_PRIOR, B_LATEST))
    hand = {
        "DSRI": (180 / 1200) / (100 / 1000),  # 1.5
        "GMI": (400 / 1000) / (420 / 1200),  # 8/7
        "AQI": (1 - 850 / 1200) / (1 - 700 / 1000),  # 35/36
        "SGI": 1.2,
        "DEPI": (50 / 450) / (50 / 500),  # 10/9
        "SGAI": (132 / 1200) / (100 / 1000),  # 1.1
        "LVGI": (500 / 1200) / (400 / 1000),  # 25/24
        "TATA": (100 - 40) / 1200,  # 0.05
    }
    for k, v in hand.items():
        assert out["indices"][k] == pytest.approx(v, abs=1e-12), k
    m = (
        -4.84
        + 0.920 * 1.5
        + 0.528 * 8 / 7
        + 0.404 * 35 / 36
        + 0.892 * 1.2
        + 0.115 * 10 / 9
        - 0.172 * 1.1
        + 4.679 * 0.05
        - 0.327 * 25 / 24
    )
    assert out["score"] == pytest.approx(m, abs=1e-9)
    assert out["flag"] is True  # about -1.56 > -1.78
    assert out["missing_indices"] == []


def test_beneish_flat_firm_has_unit_indices_and_m_of_minus_2_48():
    out = beneish_m_score(_fs(B_PRIOR, B_PRIOR))
    for k in ("DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI"):
        assert out["indices"][k] == pytest.approx(1.0, abs=1e-12)
    assert out["indices"]["TATA"] == 0.0
    assert out["score"] == pytest.approx(-2.48, abs=1e-9)
    assert out["flag"] is False
    assert out["flag_at_minus_2_22"] is False


def test_beneish_missing_index_gives_no_score():
    latest = {k: v for k, v in B_LATEST.items() if k != "sga_expense"}
    out = beneish_m_score(_fs(B_PRIOR, latest))
    assert out["score"] is None and out["flag"] is None
    assert out["missing_indices"] == ["SGAI"]
    assert any(
        "SGAI not computable" in w and "sga_expense" in w for w in out["warnings"]
    )


def test_beneish_refuses_quarterly():
    with pytest.raises(ValidationError, match="annual"):
        beneish_m_score(_fs(B_PRIOR, B_LATEST, frequency="quarterly"))


# ---------------------------------------------------------------- Sloan


def test_sloan_accruals_over_average_assets():
    out = sloan_accruals(_fs(B_PRIOR, B_LATEST, pit=False))
    assert out["value"] == pytest.approx(60 / 1100, abs=1e-12)
    assert out["average_total_assets"] == 1100.0
    assert any("not point in time" in w for w in out["warnings"])


def test_sloan_missing_cash_flow_is_none():
    latest = {k: v for k, v in B_LATEST.items() if k != "operating_cash_flow"}
    out = sloan_accruals(_fs(B_PRIOR, latest))
    assert out["value"] is None
    assert any("operating_cash_flow" in w for w in out["warnings"])
