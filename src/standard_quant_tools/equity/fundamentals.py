"""
Valuation, profitability, leverage and growth ratios from one company's
financial statements, each with its definition and, where it could not be
computed, the reason.

WHY RATIOS NEED A WINDOW, NOT A ROW. A ratio divides a flow (revenue, net
income, cash flow -- earned over a period) by a stock (assets, equity,
market value -- held at a date). A P/E on one quarter's earnings is about
four times the P/E on a year's, so the flow window is explicit:

    ttm=True, quarterly     the last 4 quarters summed (trailing twelve
                            months); refused, with the reason, unless 4
                            consecutive quarters (each end 60 to 120 days
                            after the previous) are present
    annual                  the latest fiscal year
    ttm=False, quarterly    the latest quarter alone ("latest_quarter"),
                            NOT annualised -- the result says so

Stocks are the latest period's balance sheet. Return-on-capital ratios
divide by the AVERAGE of the balance at the start and the end of the flow
window (the prior year-end for annual, the quarter just before the TTM
window for TTM), because earnings over a year were earned on the capital
held over that year; when the opening balance is missing the latest is
used and the result says which.

    market cap     market_cap, else price x shares (shares from the
                   argument, else balance-sheet shares_outstanding, else
                   the income statement's shares_diluted -- said which)
    EV             market cap + total_debt - cash_and_equivalents
    pe             market cap / net income          (None if NI <= 0)
    pb             market cap / total equity        (None if equity <= 0)
    ps, ev_sales   market cap / revenue, EV / revenue
    ev_ebitda      EV / EBITDA                      (None if EBITDA <= 0)
    p_fcf          market cap / FCF                 (None if FCF <= 0)
    fcf_yield      FCF / market cap
    earnings_yield net income / market cap
    dividend_yield dividends paid / market cap
    margins        gross profit, operating income, net income, FCF and
                   capex over revenue
    roa, roe       net income / average total assets, average equity
    roic           NOPAT / (total_debt + total_equity - cash), with
                   NOPAT = EBIT x (1 - t) and t = income_tax / pretax_income
                   clipped to [0, 0.5] (0 when pretax income is not
                   positive: a loss pays no tax at the margin); invested
                   capital at the latest balance sheet
    current_ratio  current assets / current liabilities
    debt_to_equity total_debt / total_equity        (None if equity <= 0)
    net_debt_to_ebitda (total_debt - cash) / EBITDA (None if EBITDA <= 0)
    interest_coverage  EBIT / interest expense      (None with none)
    asset_turnover revenue / average total assets
    growth         revenue and diluted EPS over the window a year earlier
                   (prior year; prior 4 quarters with 8 consecutive; the
                   same quarter a year earlier for latest_quarter);
                   None when the earlier figure is not positive
    accruals_ratio (net income - operating cash flow) / average assets

ABSENT IS NOT ZERO. A line item a provider did not serve is missing, and
every ratio that needs it is None with the missing item named in
`warnings`. A few items are derived when absent and the derivation is
said: free_cash_flow = operating_cash_flow - capital_expenditure,
gross_profit = revenue - cost_of_revenue, ebit = operating_income,
ebitda = ebit + depreciation_amortization. A flow summed over a TTM window
is None if any quarter lacks it. EPS over a TTM window is the sum of the
quarterly diluted EPS, which drifts from net income / shares when the
share count moved.

NOT POINT IN TIME UNLESS FLAGGED. When `statements.point_in_time` is False
the figures are the latest restated values, not what was known at each
period's end, and every result says so.

Refused, naming the argument and value: something that is not a
`FinancialStatements`, one with no periods, an unknown frequency, an
unparseable or duplicated period end, and a price, share count or market
cap that is not a positive finite number.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from standard_quant_tools.data.statements import FinancialStatements, StatementPeriod
from standard_quant_tools.error import ValidationError

__all__ = ["fundamental_ratios", "RATIO_DEFINITIONS"]

#: Items derived from others when a provider leaves them out; the
#: derivation is reported whenever it is used.
_DERIVED: Dict[str, Tuple[Tuple[str, ...], Callable[..., float], str]] = {
    "free_cash_flow": (
        ("operating_cash_flow", "capital_expenditure"),
        lambda a, b: a - b,
        "operating_cash_flow - capital_expenditure",
    ),
    "gross_profit": (
        ("revenue", "cost_of_revenue"),
        lambda a, b: a - b,
        "revenue - cost_of_revenue",
    ),
    "ebit": (("operating_income",), lambda a: a, "operating_income"),
    "ebitda": (
        ("ebit", "depreciation_amortization"),
        lambda a, b: a + b,
        "ebit + depreciation_amortization",
    ),
}

RATIO_DEFINITIONS: Dict[str, str] = {
    "pe": "market cap / net income",
    "pb": "market cap / total equity",
    "ps": "market cap / revenue",
    "ev_ebitda": "enterprise value / EBITDA",
    "ev_sales": "enterprise value / revenue",
    "p_fcf": "market cap / free cash flow",
    "fcf_yield": "free cash flow / market cap",
    "earnings_yield": "net income / market cap",
    "dividend_yield": "dividends paid / market cap",
    "gross_margin": "gross profit / revenue",
    "operating_margin": "operating income / revenue",
    "net_margin": "net income / revenue",
    "roa": "net income / average total assets",
    "roe": "net income / average total equity",
    "roic": (
        "EBIT x (1 - effective tax rate clipped to [0, 0.5]) / "
        "(total debt + total equity - cash)"
    ),
    "current_ratio": "current assets / current liabilities",
    "debt_to_equity": "total debt / total equity",
    "net_debt_to_ebitda": "(total debt - cash) / EBITDA",
    "interest_coverage": "EBIT / interest expense",
    "asset_turnover": "revenue / average total assets",
    "revenue_growth": "revenue / revenue a year earlier - 1",
    "eps_growth": "diluted EPS / diluted EPS a year earlier - 1",
    "fcf_margin": "free cash flow / revenue",
    "capex_to_revenue": "capital expenditure / revenue",
    "accruals_ratio": "(net income - operating cash flow) / average total assets",
}

_FLOWS = (
    "revenue",
    "gross_profit",
    "operating_income",
    "ebit",
    "ebitda",
    "interest_expense",
    "pretax_income",
    "income_tax",
    "net_income",
    "eps_diluted",
    "operating_cash_flow",
    "capital_expenditure",
    "free_cash_flow",
    "dividends_paid",
)
_STOCKS = (
    "total_assets",
    "current_assets",
    "current_liabilities",
    "cash_and_equivalents",
    "total_debt",
    "total_equity",
    "shares_outstanding",
)

_NOT_POINT_IN_TIME = (
    "statements are not point in time: the figures are the latest restated "
    "values for each period, not what was known at the time, so using them "
    "on a historical date reads later restatements into the past."
)


# ---------------------------------------------------------------- shared helpers
# (also used by accounting_quality)


def _validated_periods(statements: Any) -> List[StatementPeriod]:
    """The periods sorted oldest first, refusing malformed input."""
    if not isinstance(statements, FinancialStatements):
        raise ValidationError(
            f"statements={type(statements).__name__} is not a FinancialStatements; "
            "build one with standard_quant_tools.data.statements or fetch it "
            "from a provider."
        )
    if statements.frequency not in ("annual", "quarterly"):
        raise ValidationError(
            f"statements.frequency={statements.frequency!r} is neither 'annual' "
            "nor 'quarterly'."
        )
    if not statements.periods:
        raise ValidationError(
            f"statements for {statements.symbol!r} have no periods; there is "
            "nothing to compute a ratio from."
        )
    dated = []
    for p in statements.periods:
        try:
            when = pd.Timestamp(p.period_end)
        except (ValueError, TypeError) as exc:
            raise ValidationError(
                f"period_end={p.period_end!r} is not a date; use ISO " "'YYYY-MM-DD'.",
                exc,
            ) from exc
        dated.append((when, p))
    dated.sort(key=lambda pair: pair[0])
    for (a, _), (b, pb) in zip(dated, dated[1:]):
        if a == b:
            raise ValidationError(
                f"period_end={pb.period_end!r} appears twice in the statements "
                f"for {statements.symbol!r}; keep one row per period."
            )
    return [p for _, p in dated]


def _point_in_time_warning(statements: FinancialStatements, warnings: List[str]):
    if not statements.point_in_time:
        warnings.append(_NOT_POINT_IN_TIME)


def _days(a: StatementPeriod, b: StatementPeriod) -> int:
    return int((pd.Timestamp(b.period_end) - pd.Timestamp(a.period_end)).days)


def _consecutive_quarters(periods: Sequence[StatementPeriod]) -> bool:
    return all(60 <= _days(a, b) <= 120 for a, b in zip(periods, periods[1:]))


def _about_a_year(a: StatementPeriod, b: StatementPeriod) -> bool:
    return 330 <= _days(a, b) <= 400


def _value(period: StatementPeriod, name: str, notes: List[str]) -> Optional[float]:
    """An item of one period: reported, else derived (noted), else None."""
    raw = period.items.get(name)
    if raw is not None:
        try:
            number = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"{name}={raw!r} in the period ending {period.period_end} is not "
                "a number.",
                exc,
            ) from exc
        if math.isfinite(number):
            return number
    if name in _DERIVED:
        parts, fn, formula = _DERIVED[name]
        values = [_value(period, part, notes) for part in parts]
        if all(v is not None for v in values):
            note = f"{name} not reported; derived as {formula}"
            if note not in notes:
                notes.append(note)
            return float(fn(*values))
    return None


def _absent(name: str, period: StatementPeriod) -> str:
    return f"{name} is absent from the period ending {period.period_end}"


# ---------------------------------------------------------------- the ratios


def _positive_arg(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name}={value!r} is not a number.", exc) from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValidationError(
            f"{name}={value!r} is not a positive finite number; pass it in the "
            "statements' currency (and shares as a count), or leave it None."
        )
    return number


def fundamental_ratios(
    statements: FinancialStatements,
    price: Optional[float] = None,
    shares_outstanding: Optional[float] = None,
    market_cap: Optional[float] = None,
    ttm: bool = True,
) -> Dict[str, Any]:
    """
    Valuation, profitability, leverage and growth ratios (see the module
    docstring for every formula and window).

    Returns ``{"as_of_period", "basis", "market_cap", "enterprise_value",
    "ratios", "definitions", "inputs_used", "warnings"}``. A ratio that
    cannot be computed is None and `warnings` names why (the missing line
    item, negative earnings, too few quarters); it is never 0.
    """
    periods = _validated_periods(statements)
    price = _positive_arg(price, "price")
    shares_arg = _positive_arg(shares_outstanding, "shares_outstanding")
    cap_arg = _positive_arg(market_cap, "market_cap")
    if not isinstance(ttm, bool):
        raise ValidationError(f"ttm={ttm!r} is not a bool; pass True or False.")

    warnings: List[str] = []
    notes: List[str] = []
    _point_in_time_warning(statements, warnings)
    latest = periods[-1]
    n = len(periods)

    # ------------------------------------------------ the flow windows
    window: Optional[List[StatementPeriod]]
    prior: Optional[List[StatementPeriod]] = None
    opening: Optional[StatementPeriod] = None
    window_reason = ""
    if statements.frequency == "annual":
        basis = "annual"
        window = [latest]
        if n >= 2 and _about_a_year(periods[-2], latest):
            prior = [periods[-2]]
            opening = periods[-2]
    elif ttm:
        basis = "ttm"
        if n >= 4 and _consecutive_quarters(periods[-4:]):
            window = periods[-4:]
            if n >= 8 and _consecutive_quarters(periods[-8:]):
                prior = periods[-8:-4]
            if n >= 5 and _consecutive_quarters(periods[-5:]):
                opening = periods[-5]
        else:
            window = None
            window_reason = (
                "a trailing-twelve-month window needs the last 4 consecutive "
                f"quarters (each 60-120 days apart); the statements have {n} "
                "quarter(s) or a gap among the last 4. Pass ttm=False for the "
                "latest quarter alone, or annual statements."
            )
            warnings.append(f"no TTM flows: {window_reason}")
    else:
        basis = "latest_quarter"
        window = [latest]
        if n >= 5 and _about_a_year(periods[-5], latest):
            prior = [periods[-5]]
        if n >= 2 and _consecutive_quarters(periods[-2:]):
            opening = periods[-2]
        warnings.append(
            "flows are one quarter and NOT annualised: pe, ps, ev_ebitda, "
            "p_fcf, roa, roe, roic and asset_turnover are about 4x (or 1/4 of) "
            "their annual values. Use ttm=True for comparable figures."
        )

    vals: Dict[str, Optional[float]] = {}
    why: Dict[str, str] = {}

    def flow_sum(name: str, span: Optional[List[StatementPeriod]]) -> Tuple:
        if span is None:
            return None, window_reason or "no flow window"
        total = 0.0
        for p in span:
            v = _value(p, name, notes)
            if v is None:
                return None, _absent(name, p)
            total += v
        return total, ""

    for name in _FLOWS:
        vals[name], why[name] = flow_sum(name, window)
    for name in _STOCKS:
        vals[name] = _value(latest, name, notes)
        why[name] = "" if vals[name] is not None else _absent(name, latest)

    # ------------------------------------------------ averages over the window
    def average(name: str) -> Tuple[Optional[float], str]:
        end = vals[name]
        if end is None:
            return None, why[name]
        start = None if opening is None else _value(opening, name, notes)
        if start is not None:
            return (start + end) / 2.0, (
                f"average of {opening.period_end} and {latest.period_end}"
            )
        missing = (
            "no opening balance sheet a period before the flow window"
            if opening is None
            else _absent(name, opening)
        )
        warnings.append(
            f"average {name} uses the latest balance sheet ({latest.period_end}) "
            f"alone: {missing}."
        )
        return end, f"latest only ({latest.period_end})"

    vals["avg_total_assets"], assets_basis = average("total_assets")
    why["avg_total_assets"] = (
        "" if vals["avg_total_assets"] is not None else why["total_assets"]
    )
    vals["avg_total_equity"], equity_basis = average("total_equity")
    why["avg_total_equity"] = (
        "" if vals["avg_total_equity"] is not None else why["total_equity"]
    )

    # ------------------------------------------------ market cap and EV
    shares_source = None
    cap_source = None
    if cap_arg is not None:
        vals["market_cap"] = cap_arg
        cap_source = "market_cap argument"
    elif price is not None:
        shares = shares_arg
        shares_source = "shares_outstanding argument"
        if shares is None:
            shares = vals["shares_outstanding"]
            shares_source = f"balance-sheet shares_outstanding ({latest.period_end})"
        if shares is None:
            shares = _value(latest, "shares_diluted", notes)
            shares_source = (
                f"income-statement shares_diluted ({latest.period_end}), the "
                "period's weighted-average diluted count, not shares at its end"
            )
        if shares is None:
            shares_source = None
            vals["market_cap"] = None
            why["market_cap"] = (
                "price was given but no share count: shares_outstanding is "
                "neither an argument nor on the balance sheet, and "
                f"shares_diluted is absent from {latest.period_end}"
            )
        else:
            vals["market_cap"] = price * shares
            cap_source = f"price x shares from {shares_source}"
            if shares_arg is None:
                warnings.append(f"market cap uses shares from {shares_source}.")
    else:
        vals["market_cap"] = None
        why["market_cap"] = (
            "neither market_cap nor price was given, so no valuation ratio "
            "can be computed"
        )
    if vals["market_cap"] is None:
        warnings.append(f"market cap is None: {why['market_cap']}.")

    if vals["market_cap"] is None:
        vals["enterprise_value"] = None
        why["enterprise_value"] = why["market_cap"]
    elif vals["total_debt"] is None:
        vals["enterprise_value"] = None
        why["enterprise_value"] = (
            f"{why['total_debt']}, and absent debt is not zero debt"
        )
    elif vals["cash_and_equivalents"] is None:
        vals["enterprise_value"] = None
        why["enterprise_value"] = why["cash_and_equivalents"]
    else:
        vals["enterprise_value"] = (
            vals["market_cap"] + vals["total_debt"] - vals["cash_and_equivalents"]
        )
    if vals["enterprise_value"] is None and vals["market_cap"] is not None:
        warnings.append(f"enterprise value is None: {why['enterprise_value']}.")

    # ------------------------------------------------ derived inputs
    if vals["total_debt"] is not None and vals["cash_and_equivalents"] is not None:
        vals["net_debt"] = vals["total_debt"] - vals["cash_and_equivalents"]
    else:
        vals["net_debt"] = None
        why["net_debt"] = why["total_debt"] or why["cash_and_equivalents"]

    tax_rate = None
    if vals["ebit"] is None:
        vals["nopat"], why["nopat"] = None, why["ebit"]
    elif vals["pretax_income"] is None or vals["income_tax"] is None:
        vals["nopat"] = None
        why["nopat"] = (
            why["pretax_income"] or why["income_tax"]
        ) + " (needed for the effective tax rate)"
    else:
        if vals["pretax_income"] <= 0.0:
            tax_rate = 0.0
            warnings.append(
                "roic: pretax income is not positive, so the effective tax "
                "rate is taken as 0 (a loss pays no tax at the margin)."
            )
        else:
            raw_rate = vals["income_tax"] / vals["pretax_income"]
            tax_rate = min(max(raw_rate, 0.0), 0.5)
            if tax_rate != raw_rate:
                warnings.append(
                    f"roic: effective tax rate {raw_rate:.4f} clipped to "
                    f"{tax_rate:.4f} (bounds [0, 0.5])."
                )
        vals["nopat"] = vals["ebit"] * (1.0 - tax_rate)
    parts = ("total_debt", "total_equity", "cash_and_equivalents")
    if all(vals[p] is not None for p in parts):
        vals["invested_capital"] = (
            vals["total_debt"] + vals["total_equity"] - vals["cash_and_equivalents"]
        )
    else:
        vals["invested_capital"] = None
        why["invested_capital"] = next(why[p] for p in parts if vals[p] is None)

    if vals["net_income"] is not None and vals["operating_cash_flow"] is not None:
        vals["accruals"] = vals["net_income"] - vals["operating_cash_flow"]
    else:
        vals["accruals"] = None
        why["accruals"] = why["net_income"] or why["operating_cash_flow"]

    # ------------------------------------------------ ratio helper
    ratios: Dict[str, Optional[float]] = {}
    reasons: Dict[str, str] = {}

    def ratio(
        name: str, num: str, den: str, den_rule: Optional[str] = "positive"
    ) -> None:
        """num / den; `den_rule` "positive" refuses den <= 0, "nonzero" den == 0."""
        for key in (num, den):
            if vals.get(key) is None:
                reasons[name] = why.get(key) or f"{key} unavailable"
                ratios[name] = None
                return
        d = vals[den]
        if den_rule == "positive" and d <= 0.0:
            reasons[name] = f"{den} is not positive ({d!r})"
            ratios[name] = None
            return
        if d == 0.0:
            reasons[name] = f"{den} is zero"
            ratios[name] = None
            return
        ratios[name] = vals[num] / d

    ratio("pe", "market_cap", "net_income")
    if ratios["pe"] is None and vals.get("net_income") is not None:
        reasons["pe"] = f"negative earnings (net_income = {vals['net_income']!r})"
    ratio("pb", "market_cap", "total_equity")
    if ratios["pb"] is None and vals.get("total_equity") is not None:
        reasons["pb"] = (
            f"negative or zero book equity (total_equity = {vals['total_equity']!r})"
        )
    ratio("ps", "market_cap", "revenue")
    ratio("ev_ebitda", "enterprise_value", "ebitda")
    ratio("ev_sales", "enterprise_value", "revenue")
    ratio("p_fcf", "market_cap", "free_cash_flow")
    ratio("fcf_yield", "free_cash_flow", "market_cap")
    ratio("earnings_yield", "net_income", "market_cap")
    ratio("dividend_yield", "dividends_paid", "market_cap")
    ratio("gross_margin", "gross_profit", "revenue")
    ratio("operating_margin", "operating_income", "revenue")
    ratio("net_margin", "net_income", "revenue")
    ratio("roa", "net_income", "avg_total_assets")
    ratio("roe", "net_income", "avg_total_equity")
    if ratios["roe"] is None and vals.get("avg_total_equity") is not None:
        reasons["roe"] = "average total equity is not positive (negative equity)"
    ratio("roic", "nopat", "invested_capital")
    ratio("current_ratio", "current_assets", "current_liabilities")
    ratio("debt_to_equity", "total_debt", "total_equity")
    if ratios["debt_to_equity"] is None and vals.get("total_equity") is not None:
        if vals["total_equity"] <= 0.0 and vals.get("total_debt") is not None:
            reasons["debt_to_equity"] = (
                f"negative or zero equity (total_equity = {vals['total_equity']!r}): "
                "the ratio's sign would invert its meaning"
            )
    ratio("net_debt_to_ebitda", "net_debt", "ebitda")
    ratio("interest_coverage", "ebit", "interest_expense")
    if ratios["interest_coverage"] is None and vals.get("ebit") is not None:
        reasons["interest_coverage"] = (
            "no interest expense reported (absent or zero), so coverage is " "undefined"
        )
    ratio("asset_turnover", "revenue", "avg_total_assets")
    ratio("fcf_margin", "free_cash_flow", "revenue")
    ratio("capex_to_revenue", "capital_expenditure", "revenue")
    ratio("accruals_ratio", "accruals", "avg_total_assets")

    # ------------------------------------------------ growth
    def growth(name: str, item: str) -> None:
        cur = vals[item]
        if cur is None:
            ratios[name], reasons[name] = None, why[item]
            return
        if prior is None:
            ratios[name] = None
            reasons[name] = {
                "annual": "no fiscal year ending about a year before the latest",
                "ttm": "fewer than 8 consecutive quarters, so no prior TTM window",
                "latest_quarter": "no quarter ending about a year before the latest",
            }[basis]
            return
        before, missing = flow_sum(item, prior)
        if before is None:
            ratios[name], reasons[name] = None, missing
            return
        if before <= 0.0:
            ratios[name] = None
            reasons[name] = (
                f"{item} a year earlier is not positive ({before!r}); growth from "
                "a non-positive base has no meaningful sign"
            )
            return
        ratios[name] = cur / before - 1.0
        vals[f"prior_{item}"] = before

    growth("revenue_growth", "revenue")
    growth("eps_growth", "eps_diluted")

    ordered = {k: ratios[k] for k in RATIO_DEFINITIONS}
    for name, value in ordered.items():
        if value is None:
            warnings.append(f"{name} is None: {reasons.get(name, 'not computable')}.")
    for note in notes:
        warnings.append(note + ".")

    inputs_used = {
        "flow_periods": None if window is None else [p.period_end for p in window],
        "prior_periods": None if prior is None else [p.period_end for p in prior],
        "balance_sheet_period": latest.period_end,
        "opening_balance_period": None if opening is None else opening.period_end,
        "flows": {k: vals[k] for k in _FLOWS},
        "balance": {k: vals[k] for k in _STOCKS},
        "average_total_assets": vals["avg_total_assets"],
        "average_total_assets_basis": assets_basis,
        "average_total_equity": vals["avg_total_equity"],
        "average_total_equity_basis": equity_basis,
        "effective_tax_rate": tax_rate,
        "nopat": vals["nopat"],
        "invested_capital": vals["invested_capital"],
        "prior_revenue": vals.get("prior_revenue"),
        "prior_eps_diluted": vals.get("prior_eps_diluted"),
        "market_cap_source": cap_source,
        "shares_source": shares_source,
    }
    return {
        "as_of_period": latest.period_end,
        "basis": basis,
        "market_cap": vals["market_cap"],
        "enterprise_value": vals["enterprise_value"],
        "ratios": ordered,
        "definitions": dict(RATIO_DEFINITIONS),
        "inputs_used": inputs_used,
        "warnings": warnings,
    }
