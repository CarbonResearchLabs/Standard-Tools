"""
Accounting-quality scores from annual statements: Piotroski's F-score,
Altman's Z-scores, Beneish's M-score and Sloan's accruals.

WHY ANNUAL ONLY. Each score was estimated on fiscal-year figures and
compares the latest year t with the year before, t-1. Quarterly statements
are refused rather than silently annualised: a quarter's sales over
year-end assets is a quarter of the turnover the coefficients expect, and
a seasonal business changes its working capital every quarter. Fetch the
annual statements.

PIOTROSKI (2000), nine binary signals, 1 = good news:

    profitability  ROA > 0, CFO > 0, ROA_t > ROA_{t-1}, CFO > NI (accruals)
    leverage and   long_term_debt / average assets fell; current ratio
    liquidity      rose; no new shares (shares_outstanding, else
                   shares_diluted, not up)
    efficiency     gross margin rose; asset turnover (sales / assets) rose

ROA, CFO and turnover are scaled by beginning-of-year assets, as in the
paper, when three years are present; with two, by year-end assets for both
years (said in `warnings`). A signal whose inputs are missing is None, NOT
0: `score` sums the computable signals and `max_possible` counts them, so
6 of 7 is not passed off as 6 of 9.

ALTMAN, with A = working capital / TA, B = retained earnings / TA,
C = EBIT / TA, E = sales / TA:

    public_manufacturer (1968)  Z   = 1.2A + 1.4B + 3.3C + 0.6D + 1.0E,
                                D = market cap / total liabilities;
                                distress < 1.81 <= grey <= 2.99 < safe
    private (Z', 1983)          Z'  = 0.717A + 0.847B + 3.107C + 0.420D
                                + 0.998E, D = book equity / TL;
                                distress < 1.23 <= grey <= 2.90 < safe
    non_manufacturer (Z'')      Z'' = 6.56A + 3.26B + 6.72C + 1.05D,
                                D = book equity / TL, no sales term;
                                distress < 1.1 <= grey <= 2.6 < safe

The original was estimated on 66 US manufacturers from 1946-1965, and
none of the variants suits banks, insurers or other financials, whose
liabilities are their raw material; every result says so.

BENEISH (1999), eight indices of year t against t-1:

    DSRI = (REC/Sales)_t / (REC/Sales)_{t-1}
    GMI  = GM_{t-1} / GM_t,  GM = (Sales - COGS) / Sales
    AQI  = [1 - (CA + PPE)/TA]_t / [1 - (CA + PPE)/TA]_{t-1}
    SGI  = Sales_t / Sales_{t-1}
    DEPI = [D/(D + PPE)]_{t-1} / [D/(D + PPE)]_t
    SGAI = (SGA/Sales)_t / (SGA/Sales)_{t-1}
    LVGI = [(CL + LTD)/TA]_t / [(CL + LTD)/TA]_{t-1}
    TATA = (NI_t - CFO_t) / TA_t
    M = -4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI
        - 0.172 SGAI + 4.679 TATA - 0.327 LVGI

M > -1.78 flags a likely manipulator (Beneish 1999's cutoff); the -2.22
cutoff that circulates trades more false alarms for fewer misses and is
reported too. A firm with every index at 1 and no accruals scores -2.48.
D is depreciation_amortization (the canonical set has no separate
depreciation line), and income from continuing operations is net income.
If any index cannot be computed the score is None and the missing indices
are named: the eight coefficients were fitted jointly, so a score without
one of them is not a smaller M-score but a different model.

SLOAN (1996) accruals here are the cash-flow measure, (NI - CFO) / average
total assets (Hribar and Collins 2002 showed the balance-sheet measure
Sloan used is contaminated by acquisitions); high accruals have predicted
lower future returns.

Every result has `warnings`, and says when the statements are not point
in time. Refused, naming the value: non-annual statements, too few years,
and for the public Z-score a missing or non-positive market cap.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from standard_quant_tools.data.statements import FinancialStatements, StatementPeriod
from standard_quant_tools.equity.fundamentals import (
    _absent,
    _point_in_time_warning,
    _validated_periods,
    _value,
)
from standard_quant_tools.error import ValidationError

__all__ = [
    "altman_z_score",
    "beneish_m_score",
    "piotroski_f_score",
    "sloan_accruals",
]

_FINANCIALS_WARNING = (
    "accounting-quality models were not estimated on financial firms (banks, "
    "insurers, brokers); their scores are not meaningful there."
)


def _annual(statements: Any, need: int, fn: str) -> List[StatementPeriod]:
    periods = _validated_periods(statements)
    if statements.frequency != "annual":
        raise ValidationError(
            f"statements.frequency={statements.frequency!r}: {fn} compares fiscal "
            "years and its coefficients were estimated on annual figures; a "
            "quarter's flows over year-end balances are not what it expects. "
            "Pass annual statements."
        )
    if len(periods) < need:
        raise ValidationError(
            f"statements for {statements.symbol!r} have {len(periods)} annual "
            f"period(s); {fn} needs at least {need} (the latest year and the "
            "one before)."
        )
    return periods


def _div(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den == 0.0:
        return None
    return num / den


# ---------------------------------------------------------------- Piotroski


def piotroski_f_score(statements: FinancialStatements) -> Dict[str, Any]:
    """
    Piotroski's nine binary signals on the latest two fiscal years.

    Returns ``{"score", "max_possible", "signals": {name: {"value",
    "inputs"}}, "as_of_period", "warnings"}``; `score` sums the computable
    signals (None when none is) and `max_possible` counts them.
    """
    periods = _annual(statements, 2, "piotroski_f_score")
    warnings: List[str] = []
    notes: List[str] = []
    _point_in_time_warning(statements, warnings)
    t, t1 = periods[-1], periods[-2]
    t2 = periods[-3] if len(periods) >= 3 else None

    def v(p: Optional[StatementPeriod], name: str) -> Optional[float]:
        return None if p is None else _value(p, name, notes)

    ta_t2 = v(t2, "total_assets")
    if v(t1, "total_assets") is not None and ta_t2 is not None:
        scale_t, scale_t1 = v(t1, "total_assets"), ta_t2
        scale_basis = "beginning-of-year total assets"
    else:
        scale_t, scale_t1 = v(t, "total_assets"), v(t1, "total_assets")
        scale_basis = "year-end total assets"
        warnings.append(
            "ROA, CFO and asset turnover are scaled by year-end total assets "
            "for both years: Piotroski uses beginning-of-year assets, which "
            "needs a third year"
            + ("" if t2 is None else f" with total_assets ({t2.period_end})")
            + "."
        )

    signals: Dict[str, Dict[str, Any]] = {}

    def signal(name: str, inputs: Dict[str, Any], test) -> None:
        missing = [k for k, x in inputs.items() if x is None]
        if missing:
            signals[name] = {"value": None, "inputs": inputs}
            warnings.append(f"{name} not computable: missing {', '.join(missing)}.")
            return
        result = test(**inputs)
        if result is None:
            signals[name] = {"value": None, "inputs": inputs}
            warnings.append(f"{name} not computable: a denominator is zero.")
            return
        signals[name] = {"value": int(bool(result)), "inputs": inputs}

    ni_t, ni_t1 = v(t, "net_income"), v(t1, "net_income")
    cfo_t = v(t, "operating_cash_flow")

    signal(
        "roa_positive",
        {"net_income_t": ni_t, "assets_scale_t": scale_t},
        lambda net_income_t, assets_scale_t: _gt(_div(net_income_t, assets_scale_t), 0),
    )
    signal(
        "cfo_positive",
        {"operating_cash_flow_t": cfo_t},
        lambda operating_cash_flow_t: operating_cash_flow_t > 0,
    )
    signal(
        "roa_improved",
        {
            "net_income_t": ni_t,
            "assets_scale_t": scale_t,
            "net_income_t1": ni_t1,
            "assets_scale_t1": scale_t1,
        },
        lambda net_income_t, assets_scale_t, net_income_t1, assets_scale_t1: _gt(
            _div(net_income_t, assets_scale_t), _div(net_income_t1, assets_scale_t1)
        ),
    )
    signal(
        "cfo_exceeds_net_income",
        {"operating_cash_flow_t": cfo_t, "net_income_t": ni_t},
        lambda operating_cash_flow_t, net_income_t: operating_cash_flow_t
        > net_income_t,
    )

    # leverage: long-term debt over average assets, each year
    def avg_assets(a, b):
        return None if a is None or b is None else (a + b) / 2.0

    ta_t, ta_t1 = v(t, "total_assets"), v(t1, "total_assets")
    if ta_t2 is not None:
        avg_t, avg_t1 = avg_assets(ta_t, ta_t1), avg_assets(ta_t1, ta_t2)
    else:
        avg_t, avg_t1 = ta_t, ta_t1
        warnings.append(
            "leverage is long-term debt over YEAR-END total assets for both "
            "years: the average needs a third year of total assets."
        )
    signal(
        "leverage_fell",
        {
            "long_term_debt_t": v(t, "long_term_debt"),
            "average_assets_t": avg_t,
            "long_term_debt_t1": v(t1, "long_term_debt"),
            "average_assets_t1": avg_t1,
        },
        lambda long_term_debt_t, average_assets_t, long_term_debt_t1, average_assets_t1: _lt(
            _div(long_term_debt_t, average_assets_t),
            _div(long_term_debt_t1, average_assets_t1),
        ),
    )
    signal(
        "current_ratio_rose",
        {
            "current_assets_t": v(t, "current_assets"),
            "current_liabilities_t": v(t, "current_liabilities"),
            "current_assets_t1": v(t1, "current_assets"),
            "current_liabilities_t1": v(t1, "current_liabilities"),
        },
        lambda current_assets_t, current_liabilities_t, current_assets_t1, current_liabilities_t1: _gt(
            _div(current_assets_t, current_liabilities_t),
            _div(current_assets_t1, current_liabilities_t1),
        ),
    )

    share_item = "shares_outstanding"
    sh_t, sh_t1 = v(t, share_item), v(t1, share_item)
    if sh_t is None or sh_t1 is None:
        share_item = "shares_diluted"
        sh_t, sh_t1 = v(t, share_item), v(t1, share_item)
        if sh_t is not None and sh_t1 is not None:
            warnings.append(
                "no_new_shares uses shares_diluted (weighted-average diluted "
                "count): shares_outstanding is missing in one of the years."
            )
    signal(
        "no_new_shares",
        {f"{share_item}_t": sh_t, f"{share_item}_t1": sh_t1},
        lambda **kw: kw[f"{share_item}_t"] <= kw[f"{share_item}_t1"],
    )

    rev_t, rev_t1 = v(t, "revenue"), v(t1, "revenue")
    signal(
        "gross_margin_rose",
        {
            "gross_profit_t": v(t, "gross_profit"),
            "revenue_t": rev_t,
            "gross_profit_t1": v(t1, "gross_profit"),
            "revenue_t1": rev_t1,
        },
        lambda gross_profit_t, revenue_t, gross_profit_t1, revenue_t1: _gt(
            _div(gross_profit_t, revenue_t), _div(gross_profit_t1, revenue_t1)
        ),
    )
    signal(
        "asset_turnover_rose",
        {
            "revenue_t": rev_t,
            "assets_scale_t": scale_t,
            "revenue_t1": rev_t1,
            "assets_scale_t1": scale_t1,
        },
        lambda revenue_t, assets_scale_t, revenue_t1, assets_scale_t1: _gt(
            _div(revenue_t, assets_scale_t), _div(revenue_t1, assets_scale_t1)
        ),
    )

    computable = [s["value"] for s in signals.values() if s["value"] is not None]
    max_possible = len(computable)
    if max_possible < 9:
        warnings.append(
            f"only {max_possible} of 9 signals were computable; the score is out "
            f"of {max_possible}, not 9."
        )
    warnings.extend(n + "." for n in notes)
    return {
        "score": sum(computable) if computable else None,
        "max_possible": max_possible,
        "signals": signals,
        "assets_scale": scale_basis,
        "as_of_period": t.period_end,
        "warnings": warnings,
    }


def _gt(a: Optional[float], b: Optional[float]) -> Optional[bool]:
    return None if a is None or b is None else a > b


def _lt(a: Optional[float], b: Optional[float]) -> Optional[bool]:
    return None if a is None or b is None else a < b


# ---------------------------------------------------------------- Altman

_ALTMAN = {
    "public_manufacturer": {
        "weights": {"A": 1.2, "B": 1.4, "C": 3.3, "D": 0.6, "E": 1.0},
        "zones": (1.81, 2.99),
        "D": "market cap / total liabilities",
    },
    "private": {
        "weights": {"A": 0.717, "B": 0.847, "C": 3.107, "D": 0.420, "E": 0.998},
        "zones": (1.23, 2.90),
        "D": "book equity / total liabilities",
    },
    "non_manufacturer": {
        "weights": {"A": 6.56, "B": 3.26, "C": 6.72, "D": 1.05},
        "zones": (1.1, 2.6),
        "D": "book equity / total liabilities",
    },
}


def _altman_zone(score: float, variant: str) -> str:
    """distress below the lower cutoff, safe above the upper, grey between
    them with both cutoffs included."""
    low, high = _ALTMAN[variant]["zones"]
    return "distress" if score < low else ("safe" if score > high else "grey")


def altman_z_score(
    statements: FinancialStatements,
    market_cap: Optional[float] = None,
    variant: str = "public_manufacturer",
) -> Dict[str, Any]:
    """
    Altman's Z (public manufacturers), Z' (private firms) or Z''
    (non-manufacturers) on the latest fiscal year.

    Returns ``{"score", "zone", "variant", "components", "weights",
    "thresholds", "as_of_period", "warnings"}``; a component that cannot
    be computed is None, named in `warnings`, and then so is the score.
    """
    if variant not in _ALTMAN:
        raise ValidationError(
            f"variant={variant!r} is not one of {sorted(_ALTMAN)}: "
            "'public_manufacturer' is the 1968 Z, 'private' Z', "
            "'non_manufacturer' Z''."
        )
    periods = _annual(statements, 1, "altman_z_score")
    spec = _ALTMAN[variant]
    warnings: List[str] = []
    notes: List[str] = []
    _point_in_time_warning(statements, warnings)
    if variant == "public_manufacturer":
        if market_cap is None:
            raise ValidationError(
                "market_cap=None: the public-manufacturer Z uses market cap / "
                "total liabilities. Pass the market cap in the statements' "
                "currency, or variant='private' to use book equity."
            )
        try:
            cap = float(market_cap)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"market_cap={market_cap!r} is not a number.", exc)
        if not math.isfinite(cap) or cap <= 0.0:
            raise ValidationError(
                f"market_cap={market_cap!r} is not a positive finite number."
            )
    else:
        cap = None
        if market_cap is not None:
            warnings.append(
                f"market_cap is ignored by variant={variant!r}, which uses book "
                "equity / total liabilities."
            )
    t = periods[-1]

    def v(name: str) -> Optional[float]:
        return _value(t, name, notes)

    items = {
        name: v(name)
        for name in (
            "total_assets",
            "current_assets",
            "current_liabilities",
            "retained_earnings",
            "ebit",
            "total_liabilities",
            "total_equity",
            "revenue",
        )
    }
    missing = {k: _absent(k, t) for k, x in items.items() if x is None}

    def comp(label: str, num: Optional[float], den_key: str, needs: List[str]):
        gaps = [missing[k] for k in needs if k in missing]
        if gaps:
            warnings.append(f"component {label} not computable: {'; '.join(gaps)}.")
            return None
        den = items[den_key]
        if den <= 0.0:
            warnings.append(f"component {label}: {den_key} is not positive ({den!r}).")
            return None
        return num / den

    ca, cl = items["current_assets"], items["current_liabilities"]
    components: Dict[str, Optional[float]] = {
        "A": comp(
            "A",
            None if ca is None or cl is None else ca - cl,
            "total_assets",
            ["current_assets", "current_liabilities", "total_assets"],
        ),
        "B": comp(
            "B",
            items["retained_earnings"],
            "total_assets",
            ["retained_earnings", "total_assets"],
        ),
        "C": comp("C", items["ebit"], "total_assets", ["ebit", "total_assets"]),
    }
    if variant == "public_manufacturer":
        components["D"] = comp("D", cap, "total_liabilities", ["total_liabilities"])
    else:
        components["D"] = comp(
            "D",
            items["total_equity"],
            "total_liabilities",
            ["total_equity", "total_liabilities"],
        )
    if "E" in spec["weights"]:
        components["E"] = comp(
            "E", items["revenue"], "total_assets", ["revenue", "total_assets"]
        )

    weights = spec["weights"]
    score: Optional[float]
    if any(components[k] is None for k in weights):
        score = None
        zone = None
        warnings.append(
            "score is None: components "
            + ", ".join(k for k in weights if components[k] is None)
            + " could not be computed, and the weights were fitted jointly."
        )
    else:
        score = sum(weights[k] * components[k] for k in weights)
        zone = _altman_zone(score, variant)
    warnings.append(
        "the Z-score was estimated on US manufacturers from 1946-1965 (Z' and "
        "Z'' are later re-estimations); its cutoffs are not calibrated to "
        "today's firms."
    )
    warnings.append(_FINANCIALS_WARNING)
    warnings.extend(n + "." for n in notes)
    low, high = spec["zones"]
    return {
        "score": score,
        "zone": zone,
        "variant": variant,
        "components": components,
        "weights": dict(weights),
        "D_definition": spec["D"],
        "thresholds": {"distress_below": low, "safe_above": high},
        "inputs": items,
        "as_of_period": t.period_end,
        "warnings": warnings,
    }


# ---------------------------------------------------------------- Beneish

_BENEISH = {
    "intercept": -4.84,
    "DSRI": 0.920,
    "GMI": 0.528,
    "AQI": 0.404,
    "SGI": 0.892,
    "DEPI": 0.115,
    "SGAI": -0.172,
    "TATA": 4.679,
    "LVGI": -0.327,
}
BENEISH_THRESHOLD = -1.78
BENEISH_THRESHOLD_ALT = -2.22


def beneish_m_score(statements: FinancialStatements) -> Dict[str, Any]:
    """
    Beneish's eight-variable M-score on the latest two fiscal years.

    Returns ``{"score", "flag", "flag_at_minus_2_22", "threshold",
    "indices", "missing_indices", "coefficients", "as_of_period",
    "warnings"}``. With any index missing, the score and flags are None.
    """
    periods = _annual(statements, 2, "beneish_m_score")
    warnings: List[str] = []
    notes: List[str] = []
    _point_in_time_warning(statements, warnings)
    t, t1 = periods[-1], periods[-2]
    reasons: Dict[str, str] = {}

    def need(index: str, *pairs: Tuple[StatementPeriod, str]) -> Optional[list]:
        values, gaps = [], []
        for p, name in pairs:
            x = _value(p, name, notes)
            if x is None:
                gaps.append(_absent(name, p))
            values.append(x)
        if gaps:
            reasons[index] = "; ".join(gaps)
            return None
        return values

    def safe(index: str, fn) -> Optional[float]:
        try:
            out = fn()
        except ZeroDivisionError:
            reasons[index] = "a denominator is zero"
            return None
        if not math.isfinite(out):
            reasons[index] = "not finite"
            return None
        return out

    indices: Dict[str, Optional[float]] = {}

    x = need(
        "DSRI", (t, "receivables"), (t, "revenue"), (t1, "receivables"), (t1, "revenue")
    )
    indices["DSRI"] = (
        None if x is None else safe("DSRI", lambda: (x[0] / x[1]) / (x[2] / x[3]))
    )

    x = need(
        "GMI",
        (t, "gross_profit"),
        (t, "revenue"),
        (t1, "gross_profit"),
        (t1, "revenue"),
    )
    indices["GMI"] = (
        None if x is None else safe("GMI", lambda: (x[2] / x[3]) / (x[0] / x[1]))
    )

    x = need(
        "AQI",
        (t, "current_assets"),
        (t, "ppe_net"),
        (t, "total_assets"),
        (t1, "current_assets"),
        (t1, "ppe_net"),
        (t1, "total_assets"),
    )
    indices["AQI"] = (
        None
        if x is None
        else safe(
            "AQI",
            lambda: (1.0 - (x[0] + x[1]) / x[2]) / (1.0 - (x[3] + x[4]) / x[5]),
        )
    )

    x = need("SGI", (t, "revenue"), (t1, "revenue"))
    indices["SGI"] = None if x is None else safe("SGI", lambda: x[0] / x[1])

    x = need(
        "DEPI",
        (t, "depreciation_amortization"),
        (t, "ppe_net"),
        (t1, "depreciation_amortization"),
        (t1, "ppe_net"),
    )
    indices["DEPI"] = (
        None
        if x is None
        else safe("DEPI", lambda: (x[2] / (x[2] + x[3])) / (x[0] / (x[0] + x[1])))
    )

    x = need(
        "SGAI", (t, "sga_expense"), (t, "revenue"), (t1, "sga_expense"), (t1, "revenue")
    )
    indices["SGAI"] = (
        None if x is None else safe("SGAI", lambda: (x[0] / x[1]) / (x[2] / x[3]))
    )

    x = need(
        "LVGI",
        (t, "current_liabilities"),
        (t, "long_term_debt"),
        (t, "total_assets"),
        (t1, "current_liabilities"),
        (t1, "long_term_debt"),
        (t1, "total_assets"),
    )
    indices["LVGI"] = (
        None
        if x is None
        else safe("LVGI", lambda: ((x[0] + x[1]) / x[2]) / ((x[3] + x[4]) / x[5]))
    )

    x = need("TATA", (t, "net_income"), (t, "operating_cash_flow"), (t, "total_assets"))
    indices["TATA"] = None if x is None else safe("TATA", lambda: (x[0] - x[1]) / x[2])

    missing = [k for k, val in indices.items() if val is None]
    for k in missing:
        warnings.append(f"{k} not computable: {reasons.get(k, 'unknown')}.")
    if missing:
        score = None
        warnings.append(
            f"score is None: {', '.join(missing)} could not be computed; the "
            "eight coefficients were fitted jointly, so dropping an index is a "
            "different model, not a partial M-score."
        )
        flag = flag_alt = None
    else:
        score = _BENEISH["intercept"] + sum(_BENEISH[k] * indices[k] for k in indices)
        flag = score > BENEISH_THRESHOLD
        flag_alt = score > BENEISH_THRESHOLD_ALT
    warnings.append(
        "the M-score was estimated on 1982-1992 US manipulators (AAER cases) "
        "and flags a profile, not fraud; the -1.78 cutoff is Beneish 1999's, "
        "-2.22 a lower one that flags more firms."
    )
    warnings.append(
        "DEPI uses depreciation_amortization (no separate depreciation line), "
        "and TATA uses net income for income from continuing operations."
    )
    warnings.append(_FINANCIALS_WARNING)
    warnings.extend(n + "." for n in notes)
    return {
        "score": score,
        "flag": flag,
        "flag_at_minus_2_22": flag_alt,
        "threshold": BENEISH_THRESHOLD,
        "indices": indices,
        "missing_indices": missing,
        "coefficients": dict(_BENEISH),
        "as_of_period": t.period_end,
        "warnings": warnings,
    }


# ---------------------------------------------------------------- Sloan


def sloan_accruals(statements: FinancialStatements) -> Dict[str, Any]:
    """
    Total accruals of the latest fiscal year, (NI - CFO) / average total
    assets (the latest year-end alone when the prior is missing, said so).

    Returns ``{"value", "net_income", "operating_cash_flow",
    "average_total_assets", "assets_basis", "as_of_period", "warnings"}``.
    """
    periods = _annual(statements, 1, "sloan_accruals")
    warnings: List[str] = []
    notes: List[str] = []
    _point_in_time_warning(statements, warnings)
    t = periods[-1]
    t1 = periods[-2] if len(periods) >= 2 else None
    ni = _value(t, "net_income", notes)
    cfo = _value(t, "operating_cash_flow", notes)
    ta = _value(t, "total_assets", notes)
    ta1 = None if t1 is None else _value(t1, "total_assets", notes)
    if ta is not None and ta1 is not None:
        avg, basis = (ta + ta1) / 2.0, f"average of {t1.period_end} and {t.period_end}"
    else:
        avg, basis = ta, f"latest only ({t.period_end})"
        if ta is not None:
            warnings.append(
                "average total assets uses the latest year-end alone: "
                + ("no prior year" if t1 is None else _absent("total_assets", t1))
                + "."
            )
    value = None
    gaps = [
        _absent(name, t)
        for name, x in (
            ("net_income", ni),
            ("operating_cash_flow", cfo),
            ("total_assets", ta),
        )
        if x is None
    ]
    if gaps:
        warnings.append(f"accruals not computable: {'; '.join(gaps)}.")
    elif avg <= 0.0:
        warnings.append(
            f"accruals not computable: average total assets {avg!r} is not positive."
        )
    else:
        value = (ni - cfo) / avg
    warnings.append(
        "cash-flow accruals (NI - CFO), not Sloan's 1996 balance-sheet measure; "
        "high accruals predicted lower returns in his sample and the effect "
        "has weakened since publication."
    )
    warnings.extend(n + "." for n in notes)
    return {
        "value": value,
        "net_income": ni,
        "operating_cash_flow": cfo,
        "average_total_assets": avg,
        "assets_basis": basis,
        "as_of_period": t.period_end,
        "warnings": warnings,
    }
