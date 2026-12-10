"""The `equity` runtime's registry: what it advertises and what it can
execute, from each tool module's own lists, so a tool cannot be advertised
without being dispatchable or the reverse.

WHY THIS IS ITS OWN RUNTIME. These are the questions a stock picker asks:
which names score well on a factor, how a score should be cleaned before it
is trusted, how several scores combine and why a name ranks where it does,
whether a score predicted anything, what the market did around a known
date -- and, per company, what its statements say, how it compares with
its peers and how its accounts score. They are what separates it from
`research` (describing one asset or a universe's statistical structure)
and from `portfolio` (turning scores into weights). Placed in `research`
they would have pushed most of its tools behind `describe_tool` in every
default session; here they cost only the sessions that ask for them.

TWO CATEGORIES. `stock_selection` takes panels -- a returns panel or score
panels -- and publishes score panels. `fundamentals` takes one ticker (or a
target and its peers) and fetches today's statements, which are not point
in time; those tools never publish a history.

NOTHING MOVED HERE. `run_screener` and `get_stock_fundamentals` stay in
`research`; every tool here is new and no MOVED_FROM entry was needed.

SENTENCE ONE IS THE WHOLE DESCRIPTION under `--tool-detail auto`, which
thins everything after it, so each tool's first sentence names its
deliverable on its own.
"""

from . import fundamentals_tools, tools
from .fundamentals_tools import (  # noqa: F401
    analyze_fundamentals,
    build_stock_tearsheet,
    compare_peer_fundamentals,
    get_corporate_actions,
    get_earnings_dates,
    get_financial_statements,
    score_accounting_quality,
)
from .tools import (  # noqa: F401
    combine_factor_scores,
    compute_price_factors,
    evaluate_factor_panel,
    map_ticker_sectors,
    normalize_score_panel,
    rank_relative_strength,
    run_event_study,
    run_fama_macbeth,
)

#: One module per category. A new area is one import and one entry here.
_MODULES = {"stock_selection": tools, "fundamentals": fundamentals_tools}

TOOL_DEFS = [d for module in _MODULES.values() for d in module.TOOL_DEFS]

TOOL_DISPATCH = {
    name: entry
    for module in _MODULES.values()
    for name, entry in module.TOOL_DISPATCH.items()
}

TOOL_CATEGORY = {
    name: category
    for category, module in _MODULES.items()
    for name in module.TOOL_DISPATCH
}

__all__ = [
    "TOOL_CATEGORY",
    "TOOL_DEFS",
    "TOOL_DISPATCH",
    "analyze_fundamentals",
    "build_stock_tearsheet",
    "combine_factor_scores",
    "compare_peer_fundamentals",
    "compute_price_factors",
    "evaluate_factor_panel",
    "get_corporate_actions",
    "get_earnings_dates",
    "get_financial_statements",
    "map_ticker_sectors",
    "normalize_score_panel",
    "rank_relative_strength",
    "run_event_study",
    "run_fama_macbeth",
    "score_accounting_quality",
]
