"""
Financial statements in one vocabulary, whichever provider served them.

WHY A CANONICAL SET OF LINE ITEMS. Every provider names the same number
differently -- Yahoo's "Total Revenue", Polygon's `revenues`, Bloomberg's
SALES_REV_TURN -- and an accounting score written against one provider's
names silently computes nothing on another's. So a provider maps what it
serves onto `LINE_ITEMS` once, here, and every ratio and score reads only
these names. A number a provider does not serve is ABSENT from a period's
`items`, never zero: a missing inventory line is not an inventory of zero,
and a score that needs it says it could not be computed.

SIGNS. Every item is stored with the sign of the economic quantity, not of
the cash-flow statement's presentation: `capital_expenditure`,
`dividends_paid` and `share_repurchases` are POSITIVE amounts spent, and
`interest_expense` is a positive expense. A provider that reports them
negative is flipped when mapped, so `free_cash_flow` is always
`operating_cash_flow - capital_expenditure`.

WHAT `point_in_time` MEANS HERE. A statement set from Yahoo is the latest
restated figures for each period with no filing date, so it is NOT point in
time: using its 2019 net income as though it were known in early 2020 reads
any later restatement into the past. Polygon's financials carry each
filing's date and are point in time to that date (`filed`). The flag
travels with the set, and every consumer that could put the figures on a
timeline must read it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

import pandas as pd

#: The canonical line items, by statement. Flows (income and cash flow)
#: cover the period; stocks (balance sheet) are at the period's end.
INCOME_ITEMS = (
    "revenue",
    "cost_of_revenue",
    "gross_profit",
    "sga_expense",
    "research_and_development",
    "operating_income",
    "ebit",
    "ebitda",
    "interest_expense",
    "pretax_income",
    "income_tax",
    "net_income",
    "eps_diluted",
    "shares_diluted",
)
BALANCE_ITEMS = (
    "total_assets",
    "current_assets",
    "cash_and_equivalents",
    "receivables",
    "inventory",
    "ppe_net",
    "total_liabilities",
    "current_liabilities",
    "long_term_debt",
    "total_debt",
    "total_equity",
    "retained_earnings",
    "shares_outstanding",
)
CASH_FLOW_ITEMS = (
    "operating_cash_flow",
    "capital_expenditure",
    "free_cash_flow",
    "depreciation_amortization",
    "dividends_paid",
    "share_repurchases",
    "share_issuance",
)
LINE_ITEMS = INCOME_ITEMS + BALANCE_ITEMS + CASH_FLOW_ITEMS

#: Items whose provider presentation is often negative and are stored as
#: positive amounts (see SIGNS above).
POSITIVE_OUTFLOWS = (
    "capital_expenditure",
    "dividends_paid",
    "share_repurchases",
    "interest_expense",
)

Frequency = Literal["annual", "quarterly"]


@dataclass
class StatementPeriod:
    """One fiscal period: its end, when it was filed (if known), its items."""

    period_end: str
    items: Dict[str, float] = field(default_factory=dict)
    filed: Optional[str] = None
    fiscal_label: Optional[str] = None


@dataclass
class FinancialStatements:
    """A company's statements over several periods, oldest first."""

    symbol: str
    frequency: Frequency
    source: str
    point_in_time: bool
    periods: List[StatementPeriod] = field(default_factory=list)
    currency: Optional[str] = None
    unmapped: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        """Periods by line item, indexed by period end, NaN where absent."""
        frame = pd.DataFrame(
            [p.items for p in self.periods],
            index=pd.to_datetime([p.period_end for p in self.periods]),
            columns=list(LINE_ITEMS),
            dtype=float,
        )
        frame.index.name = "period_end"
        return frame

    def latest(self, n: int = 1) -> List[StatementPeriod]:
        """The last `n` periods, newest last."""
        if n < 0:
            raise ValueError("n must be non-negative")
        return self.periods[-n:] if n else []


__all__ = [
    "BALANCE_ITEMS",
    "CASH_FLOW_ITEMS",
    "FinancialStatements",
    "Frequency",
    "INCOME_ITEMS",
    "LINE_ITEMS",
    "POSITIVE_OUTFLOWS",
    "StatementPeriod",
]
