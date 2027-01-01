"""
The equity runtime's fundamentals tools: what a company's statements say
today, how it compares with its peers, and when its events fall.

- `get_financial_statements` -- income statement, balance sheet and cash
  flow in one canonical vocabulary, whichever provider served them.
- `analyze_fundamentals` -- 25 valuation, profitability, leverage, growth
  and cash-flow ratios from the latest year or the trailing four quarters,
  each with its definition.
- `score_accounting_quality` -- Piotroski F, Altman Z, Beneish M and Sloan
  accruals, with every component, so a score can be read rather than trusted.
- `compare_peer_fundamentals` -- the same ratios for a set of peers, and the
  target's percentile, median gap and robust z against them.
- `get_corporate_actions` and `get_earnings_dates` -- dividends, splits and
  earnings announcements, the dates `run_event_study` takes.
- `build_stock_tearsheet` -- one name on one page: price behaviour over a
  year, valuation, quality, growth, balance sheet and accounting scores.

NONE OF THIS IS POINT IN TIME. The statements are the provider's latest
restated figures, the ratios use today's market value, and the sector is
today's. Each result says so; none publishes a history a backtest could
read. The library functions are `standard_quant_tools.equity.fundamentals`,
`accounting_quality` and `peers`, over `data.statements.FinancialStatements`.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from standard_quant_tools.data.statements import FinancialStatements
from standard_quant_tools.equity.accounting_quality import (
    altman_z_score,
    beneish_m_score,
    piotroski_f_score,
    sloan_accruals,
)
from standard_quant_tools.equity.fundamentals import (
    RATIO_DEFINITIONS,
    fundamental_ratios,
)
from standard_quant_tools.equity.peers import compare_peers
from standard_quant_tools.equity.price_factors import compute_price_factors
from standard_quant_tools.error import ValidationError

from .fundamentals_models import (
    AccountingQualityInput,
    AccountingQualityResult,
    AltmanSummary,
    BeneishSummary,
    CorporateActionsInput,
    CorporateActionsResult,
    EarningsDatesInput,
    EarningsDatesResult,
    FundamentalsInput,
    FundamentalsResult,
    PeerComparisonInput,
    PeerComparisonResult,
    PeerMetric,
    PiotroskiSummary,
    StatementPeriodRow,
    StatementsInput,
    StatementsResult,
    TearsheetInput,
    TearsheetResult,
)

#: Whether a larger value of each ratio is the better one, for the peer
#: table's `favorable`. Valuation multiples are cheaper when smaller; a
#: yield, a margin, a return or growth is better when larger; leverage is
#: better when smaller. Nothing here is a recommendation: it orients the
#: comparison so "favorable" reads the same way for every metric.
HIGHER_IS_BETTER: Dict[str, bool] = {
    "pe": False,
    "pb": False,
    "ps": False,
    "ev_ebitda": False,
    "ev_sales": False,
    "p_fcf": False,
    "fcf_yield": True,
    "earnings_yield": True,
    "dividend_yield": True,
    "gross_margin": True,
    "operating_margin": True,
    "net_margin": True,
    "roa": True,
    "roe": True,
    "roic": True,
    "current_ratio": True,
    "debt_to_equity": False,
    "net_debt_to_ebitda": False,
    "interest_coverage": True,
    "asset_turnover": True,
    "revenue_growth": True,
    "eps_growth": True,
    "fcf_margin": True,
    "capex_to_revenue": False,
    "accruals_ratio": False,
}
assert set(HIGHER_IS_BETTER) == set(RATIO_DEFINITIONS)


def _provider(source: Optional[str]) -> Any:
    from standard_quant_tools.data.factory import DataFactory

    return DataFactory.get_provider(source) if source else DataFactory.get_provider()


def _finite(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _statements(provider: Any, symbol: str, frequency: str) -> FinancialStatements:
    statements = provider.get_financial_statements(symbol, frequency=frequency)
    if not statements.periods:
        raise ValidationError(
            f"{symbol}: the provider returned no {frequency} statements. Check "
            "the ticker, or try frequency='annual' if quarterly ones are "
            "missing."
        )
    return statements


def _market_cap(provider: Any, symbol: str, warnings: List[str]) -> Optional[float]:
    """Today's market value from the provider's ratio snapshot, or None."""
    try:
        value = _finite(provider.get_financial_ratios(symbol).market_cap)
    except Exception as exc:  # noqa: BLE001 -- the ratios still compute without it
        warnings.append(
            f"market capitalisation could not be read ({type(exc).__name__}: "
            f"{exc}); the price multiples and enterprise value are null."
        )
        return None
    if value is None:
        warnings.append(
            "the provider reports no market capitalisation; the price "
            "multiples and enterprise value are null."
        )
    return value


def _ratios(
    provider: Any, symbol: str, frequency: str, warnings: List[str]
) -> Dict[str, Any]:
    statements = _statements(provider, symbol, frequency)
    market_cap = _market_cap(provider, symbol, warnings)
    return fundamental_ratios(
        statements, market_cap=market_cap, ttm=frequency == "quarterly"
    )


def _safely(call: Callable[[], Dict[str, Any]], what: str, warnings: List[str]):
    """Run one score; a refusal becomes a warning, so the others still report."""
    try:
        return call()
    except ValidationError as exc:
        warnings.append(f"{what} was not computed: {exc}")
        return None


# ── get_financial_statements ─────────────────────────────────────────────


def get_financial_statements(input_data: StatementsInput) -> StatementsResult:
    provider = _provider(input_data.source)
    statements = _statements(provider, input_data.symbol, input_data.frequency)
    periods = statements.periods[-input_data.periods :]
    return StatementsResult(
        symbol=input_data.symbol,
        frequency=statements.frequency,
        source=statements.source,
        point_in_time=statements.point_in_time,
        currency=statements.currency,
        periods=[
            StatementPeriodRow(
                period_end=p.period_end, filed=p.filed, items=dict(p.items)
            )
            for p in periods
        ],
        unmapped=list(statements.unmapped)[:40],
        warnings=list(statements.warnings),
    )


# ── analyze_fundamentals ─────────────────────────────────────────────────


def analyze_fundamentals(input_data: FundamentalsInput) -> FundamentalsResult:
    provider = _provider(input_data.source)
    warnings: List[str] = []
    out = _ratios(provider, input_data.symbol, input_data.frequency, warnings)
    return FundamentalsResult(
        symbol=input_data.symbol,
        as_of_period=out.get("as_of_period"),
        basis=str(out.get("basis")),
        market_cap=out.get("market_cap"),
        enterprise_value=out.get("enterprise_value"),
        ratios=dict(out["ratios"]),
        definitions=dict(out.get("definitions") or RATIO_DEFINITIONS),
        warnings=warnings + list(out["warnings"]),
    )


# ── score_accounting_quality ─────────────────────────────────────────────


def score_accounting_quality(
    input_data: AccountingQualityInput,
) -> AccountingQualityResult:
    provider = _provider(input_data.source)
    warnings: List[str] = []
    statements = _statements(provider, input_data.symbol, "annual")
    market_cap = (
        _market_cap(provider, input_data.symbol, warnings)
        if input_data.altman_variant == "public_manufacturer"
        else None
    )
    f = _safely(lambda: piotroski_f_score(statements), "Piotroski F", warnings)
    z = _safely(
        lambda: altman_z_score(
            statements, market_cap=market_cap, variant=input_data.altman_variant
        ),
        "Altman Z",
        warnings,
    )
    m = _safely(lambda: beneish_m_score(statements), "Beneish M", warnings)
    s = _safely(lambda: sloan_accruals(statements), "Sloan accruals", warnings)
    seen = set(warnings)
    for result in (f, z, m, s):
        for line in (result or {}).get("warnings", []):
            if line not in seen:
                seen.add(line)
                warnings.append(line)
    return AccountingQualityResult(
        symbol=input_data.symbol,
        as_of_period=next(
            (
                r.get("as_of_period")
                for r in (f, z, m, s)
                if r and r.get("as_of_period")
            ),
            None,
        ),
        piotroski=PiotroskiSummary(
            score=f.get("score") if f else None,
            max_possible=int(f.get("max_possible", 0)) if f else 0,
            signals={
                k: (None if v.get("value") is None else int(v["value"]))
                for k, v in ((f or {}).get("signals") or {}).items()
            },
        ),
        altman=AltmanSummary(
            variant=input_data.altman_variant,
            score=z.get("score") if z else None,
            zone=z.get("zone") if z else None,
            components={
                k: _finite(v) for k, v in ((z or {}).get("components") or {}).items()
            },
        ),
        beneish=BeneishSummary(
            score=m.get("score") if m else None,
            flag=m.get("flag") if m else None,
            indices={
                k: _finite(v) for k, v in ((m or {}).get("indices") or {}).items()
            },
            missing_indices=list((m or {}).get("missing_indices") or []),
        ),
        sloan_accruals=s.get("value") if s else None,
        warnings=warnings,
    )


# ── compare_peer_fundamentals ────────────────────────────────────────────


def compare_peer_fundamentals(input_data: PeerComparisonInput) -> PeerComparisonResult:
    provider = _provider(input_data.source)
    target = input_data.symbol
    names = [target] + [p for p in input_data.peers if p != target]
    warnings: List[str] = []
    failed: Dict[str, str] = {}
    groups: Optional[Dict[str, str]] = None
    if input_data.same_sector_only:
        from standard_quant_tools.modeling.features.sectors import sector_groups

        groups, sector_warnings = sector_groups(names, provider=provider)
        warnings.extend(sector_warnings)
        if target not in groups:
            raise ValidationError(
                f"same_sector_only: the provider has no sector for {target}, so "
                "there is no sector to keep peers in. Pass "
                "same_sector_only=false and choose the peers yourself."
            )
    table: Dict[str, Dict[str, Optional[float]]] = {}
    for name in names:
        if groups is not None and groups.get(name) != groups[target]:
            if name != target:
                failed[name] = f"not in {target}'s sector ({groups.get(name)})"
            continue
        try:
            ratios = _ratios(provider, name, input_data.frequency, [])["ratios"]
        except Exception as exc:  # noqa: BLE001 -- one bad peer is not the table
            if name == target:
                raise ValidationError(
                    f"{target}: its own fundamentals could not be computed: {exc}"
                ) from exc
            failed[name] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        table[name] = {m: _finite(ratios.get(m)) for m in input_data.metrics}
    out = compare_peers(
        table,
        target,
        groups={k: groups[k] for k in table} if groups is not None else None,
        higher_is_better={m: HIGHER_IS_BETTER[m] for m in input_data.metrics},
    )
    warnings.extend(out["warnings"])
    warnings.append(
        "Every figure is the provider's latest restated value and today's "
        "market value -- " + "a comparison today, not a history."
    )
    return PeerComparisonResult(
        symbol=target,
        group=out.get("group"),
        peers_used=list(out.get("peers") or []),
        failed=failed,
        metrics={
            metric: PeerMetric(
                target=row.get("target"),
                peer_median=row.get("peer_median"),
                peer_count=int(row.get("peer_count") or 0),
                percentile=row.get("percentile"),
                robust_z=row.get("robust_z"),
                relative=row.get("relative"),
                favorable=row.get("favorable"),
            )
            for metric, row in out["metrics"].items()
        },
        warnings=warnings,
    )


# ── get_corporate_actions / get_earnings_dates ───────────────────────────


def get_corporate_actions(input_data: CorporateActionsInput) -> CorporateActionsResult:
    provider = _provider(input_data.source)
    out = provider.get_corporate_actions(
        input_data.symbol, start=input_data.start_date, end=input_data.end_date
    )
    return CorporateActionsResult(
        symbol=input_data.symbol,
        dividends=[
            {"date": str(d["date"])[:10], "amount": d.get("amount")}
            for d in out.get("dividends", [])
        ],
        splits=[
            {"date": str(s["date"])[:10], "ratio": s.get("ratio")}
            for s in out.get("splits", [])
        ],
        warnings=list(out.get("warnings", [])),
    )


def get_earnings_dates(input_data: EarningsDatesInput) -> EarningsDatesResult:
    provider = _provider(input_data.source)
    out = provider.get_earnings_dates(input_data.symbol, limit=input_data.limit)
    return EarningsDatesResult(
        symbol=input_data.symbol,
        events=[
            {
                "date": str(e["date"])[:10],
                "eps_estimate": e.get("eps_estimate"),
                "eps_reported": e.get("eps_reported"),
                "surprise_pct": e.get("surprise_pct"),
            }
            for e in out.get("events", [])
        ],
        warnings=list(out.get("warnings", [])),
    )


# ── build_stock_tearsheet ────────────────────────────────────────────────

_VALUATION = ("pe", "pb", "ps", "ev_ebitda", "ev_sales", "fcf_yield", "dividend_yield")
_QUALITY = ("gross_margin", "operating_margin", "net_margin", "roa", "roe", "roic")
_GROWTH = ("revenue_growth", "eps_growth")
_BALANCE = (
    "current_ratio",
    "debt_to_equity",
    "net_debt_to_ebitda",
    "interest_coverage",
)


def _price_profile(
    provider: Any, symbol: str, benchmark: str, end: date, warnings: List[str]
) -> Dict[str, Optional[float]]:
    """A year of price behaviour from daily closes, with the benchmark."""
    start = end - timedelta(days=440)
    closes = {}
    for name in (symbol, benchmark):
        try:
            frame = provider.get_ohlcv(
                name, start_date=start.isoformat(), end_date=end.isoformat()
            )
            closes[name] = frame["Close"].astype(float)
        except Exception as exc:  # noqa: BLE001 -- the fundamentals still report
            warnings.append(
                f"price history for {name} could not be fetched "
                f"({type(exc).__name__}: {exc}); the price section is partial."
            )
    if symbol not in closes:
        return {}
    returns = pd.DataFrame(closes).pct_change(fill_method=None).iloc[1:]
    if getattr(returns.index, "tz", None) is not None:
        returns.index = returns.index.tz_localize(None)
    stock = returns[symbol].dropna()
    year = stock.iloc[-252:]
    curve = (1.0 + year).cumprod()
    profile: Dict[str, Optional[float]] = {
        "return_1y": _finite(curve.iloc[-1] - 1.0) if len(year) >= 200 else None,
        "volatility_1y": (
            _finite(year.std(ddof=1) * np.sqrt(252)) if len(year) >= 60 else None
        ),
        "max_drawdown_1y": (
            _finite((curve / curve.cummax() - 1.0).min()) if len(year) else None
        ),
    }
    if len(year) < 200:
        warnings.append(
            f"only {len(year)} daily returns in the last year; the one-year "
            "return needs 200 and is null."
        )
    bench = benchmark if benchmark in returns else None
    try:
        factors = compute_price_factors(
            returns,
            factors=("momentum_12_1", "low_beta", "high_52w_proximity"),
            benchmark=bench,
        )
        last = {k: v[symbol].iloc[-1] for k, v in factors["factors"].items()}
        profile["momentum_12_1"] = _finite(last.get("momentum_12_1"))
        low_beta = _finite(last.get("low_beta"))
        profile["beta_1y"] = -low_beta if low_beta is not None and bench else None
        profile["high_52w_proximity"] = _finite(last.get("high_52w_proximity"))
    except ValidationError as exc:
        warnings.append(
            f"momentum, beta and 52-week proximity were not computed: {exc}"
        )
    if bench is None:
        profile["beta_1y"] = None
    return profile


def build_stock_tearsheet(input_data: TearsheetInput) -> TearsheetResult:
    provider = _provider(input_data.source)
    symbol = input_data.symbol
    warnings: List[str] = []
    end = (
        datetime.strptime(input_data.end_date, "%Y-%m-%d").date()
        if input_data.end_date
        else date.today()
    )
    name = sector = industry = None
    try:
        info = provider.get_ticker_info(symbol)
        name, sector, industry = info.name, info.sector, info.industry
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"company profile unavailable ({type(exc).__name__}: {exc}).")

    ratios: Dict[str, Optional[float]] = {}
    as_of = None
    try:
        out = _ratios(provider, symbol, "annual", warnings)
        ratios, as_of = out["ratios"], out.get("as_of_period")
        warnings.extend(out["warnings"])
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"fundamentals unavailable ({type(exc).__name__}: {exc}).")

    scores: Dict[str, Optional[float]] = {}
    try:
        statements = _statements(provider, symbol, "annual")
        f = _safely(lambda: piotroski_f_score(statements), "Piotroski F", warnings)
        m = _safely(lambda: beneish_m_score(statements), "Beneish M", warnings)
        s = _safely(lambda: sloan_accruals(statements), "Sloan accruals", warnings)
        scores = {
            "piotroski_f": _finite((f or {}).get("score")),
            "piotroski_max_possible": _finite((f or {}).get("max_possible")),
            "beneish_m": _finite((m or {}).get("score")),
            "sloan_accruals": _finite((s or {}).get("value")),
        }
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"accounting scores unavailable ({type(exc).__name__}: {exc}).")

    next_earnings = None
    try:
        events = provider.get_earnings_dates(symbol, limit=8).get("events", [])
        upcoming = sorted(
            str(e["date"])[:10]
            for e in events
            if str(e["date"])[:10] >= end.isoformat()
        )
        next_earnings = upcoming[0] if upcoming else None
    except Exception:  # noqa: BLE001 -- an optional line, said below when absent
        warnings.append("the provider serves no earnings calendar for this name.")

    price = _price_profile(provider, symbol, input_data.benchmark, end, warnings)
    warnings.append(
        "One page from today's figures: the statements are the latest restated "
        "values, the sector is today's, and nothing here is a forecast or a "
        "recommendation."
    )
    pick = lambda keys: {k: _finite(ratios.get(k)) for k in keys}  # noqa: E731
    return TearsheetResult(
        symbol=symbol,
        name=name,
        sector=sector,
        industry=industry,
        as_of=as_of,
        price=price,
        valuation=pick(_VALUATION),
        quality=pick(_QUALITY),
        growth=pick(_GROWTH),
        balance_sheet=pick(_BALANCE),
        accounting_scores=scores,
        next_earnings_date=next_earnings,
        warnings=list(dict.fromkeys(warnings)),
    )


TOOL_DEFS = [
    (
        "get_financial_statements",
        "A company's income statement, balance sheet and cash flow by period, "
        "in one canonical vocabulary whichever provider served them. Yahoo's "
        "figures are the latest restated values with no filing date, so they "
        "are not point-in-time.",
        StatementsInput,
    ),
    (
        "analyze_fundamentals",
        "Valuation, profitability, leverage, growth and cash-flow ratios of "
        "one company from its latest year or trailing four quarters. Returns "
        "25 ratios, each with its definition, from today's restated "
        "statements and today's market value.",
        FundamentalsInput,
    ),
    (
        "score_accounting_quality",
        "Accounting-quality scores of one company from its annual statements, "
        "with every component. Returns Piotroski F (0-9), Altman Z with its "
        "zone, Beneish M with its manipulation flag, and Sloan accruals.",
        AccountingQualityInput,
    ),
    (
        "compare_peer_fundamentals",
        "Compares one company's fundamental ratios with a set of peers you "
        "name. For each ratio: the peer median, the target's percentile and "
        "robust z, its gap to the median, and whether that side is the "
        "favorable one.",
        PeerComparisonInput,
    ),
    (
        "get_corporate_actions",
        "Dividends and stock splits of one company over a window, from the "
        "data provider. Each dividend is a per-share amount on its ex-date "
        "and each split a ratio of new shares per old. Yahoo dividends already "
        "reflect later splits and can differ from cash per share at the time.",
        CorporateActionsInput,
    ),
    (
        "get_earnings_dates",
        "Recent and upcoming earnings announcement dates of one company, "
        "with the EPS estimate, the reported EPS and the surprise. Use the "
        "dates as events for run_event_study; the estimates are not "
        "point-in-time consensus.",
        EarningsDatesInput,
    ),
    (
        "build_stock_tearsheet",
        "A one-page profile of a single stock, from its price, statements "
        "and earnings calendar. It covers a year of returns, volatility, "
        "drawdown and beta against a benchmark, then valuation, quality, "
        "growth, balance-sheet ratios, accounting scores and the next "
        "earnings date. Today's figures; a profile, not a forecast.",
        TearsheetInput,
    ),
]

TOOL_DISPATCH = {
    "get_financial_statements": (get_financial_statements, StatementsInput),
    "analyze_fundamentals": (analyze_fundamentals, FundamentalsInput),
    "score_accounting_quality": (score_accounting_quality, AccountingQualityInput),
    "compare_peer_fundamentals": (compare_peer_fundamentals, PeerComparisonInput),
    "get_corporate_actions": (get_corporate_actions, CorporateActionsInput),
    "get_earnings_dates": (get_earnings_dates, EarningsDatesInput),
    "build_stock_tearsheet": (build_stock_tearsheet, TearsheetInput),
}

__all__ = [
    "HIGHER_IS_BETTER",
    "TOOL_DEFS",
    "TOOL_DISPATCH",
    "analyze_fundamentals",
    "build_stock_tearsheet",
    "compare_peer_fundamentals",
    "get_corporate_actions",
    "get_earnings_dates",
    "get_financial_statements",
    "score_accounting_quality",
]
