import logging
import sys
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd

from standard_quant_tools._cpu import available_cpus
from standard_quant_tools.backtest.financing import (
    FinancingSpec,
    as_financing_spec,
    calendar_day_gaps,
    ratios_over_accrued_rate,
    ratios_over_benchmark,
    refuse_scalars_with_spec,
)
from standard_quant_tools.backtest.ranking import rank_rows, unrankable_note
from standard_quant_tools.backtest.screens import (  # noqa: F401
    SPLIT_SCREEN_THRESHOLD,
    require_sorted_unique_index,
    split_screen_warnings,
)
from standard_quant_tools.backtest.strategies import (
    _BUILTIN_GRID_ROWS,
    _BUILTIN_STRATEGIES,
    STRATEGY_REGISTRY,
)
from standard_quant_tools.backtest.strategy_params import resolve_strategy_params
from standard_quant_tools.data.adjustment import return_basis_of, split_adjusted_of
from standard_quant_tools.error import ValidationError
from standard_quant_tools.indicators.trend import sma
from standard_quant_tools.metrics.annualization import resolve_periods_per_year
from standard_quant_tools.metrics.return_metrics import (
    annualized_volatility,
    cumulative_return,
)
from standard_quant_tools.metrics.risk_metrics import (
    calmar_ratio,
    has_no_dispersion,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from standard_quant_tools.numeric_contract import (
    require_finite_scalar,
    require_positive_price_series,
)
from standard_quant_tools.validation import require_finite_array

_FILL_COLUMNS = {
    "close": ("Close",),
    "next_open": ("Close", "Open"),
    "hl2_exploratory": ("Close", "High", "Low"),
}
_VALID_FILL_PRICES = tuple(_FILL_COLUMNS)

# Column order for _cpp_core.batch_run_strategy's flat (num_tests, 11) array
# return -- MUST stay in sync with bindings.cpp's batch_run_strategy binding,
# which writes exactly these 11 columns in exactly this order.
_BATCH_METRIC_COLUMNS = [
    "final_equity",
    "total_return",
    "annualized_volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown",
    "calmar_ratio",
    "win_rate",
    "profit_factor",
    "num_trades",
    "avg_trade_return_pct",
]

# The decimals each float column of a native grid row is rounded to, the
# same as run_strategy's result. num_trades is the one integer column.
_BATCH_METRIC_DIGITS = {
    "final_equity": 2,
    "total_return": 6,
    "annualized_volatility": 6,
    "sharpe_ratio": 4,
    "sortino_ratio": 4,
    "max_drawdown": 6,
    "calmar_ratio": 4,
    "win_rate": 4,
    "profit_factor": 4,
    "avg_trade_return_pct": 4,
}

# ── Optional C++ fast path ────────────────────────────────────────────────────
from typing import Any as _Any

_cpp_core: _Any = None
HAS_CPP = False
try:
    from standard_quant_tools import (
        _sqt_core as _cpp_core,  # type: ignore[attr-defined]
    )

    HAS_CPP = True
except ImportError:
    pass


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────


def _numeric_dtype(values: Any) -> bool:
    """True for a NumPy integer or float dtype, not an extension dtype."""
    dtype = getattr(values, "dtype", None)
    return isinstance(dtype, np.dtype) and dtype.kind in "iuf"


def _require_positive_prices(
    series: pd.Series, name: str, where: str, values: Optional[np.ndarray] = None
) -> None:
    """`require_positive_price_series(..., allow_nan=False)`, answered from
    the array when it plainly passes.

    A non-empty column of a NumPy integer or float dtype whose values are
    all finite and above zero is one the validator accepts, so its Series
    work is skipped for it. Every other column, including one that might
    fail, goes through the validator and gets its exact message.
    """
    if _numeric_dtype(series) and len(series):
        if values is None:
            values = series.to_numpy(dtype=np.float64)
        if np.all((values > 0.0) & (values < np.inf)):
            return
    require_positive_price_series(series, name, where, allow_nan=False)


def _require_fill_columns(price_data: pd.DataFrame, fill_price: str) -> None:
    missing_cols = [c for c in _FILL_COLUMNS[fill_price] if c not in price_data.columns]
    if missing_cols:
        raise ValidationError(
            f"price_data is missing column(s) {missing_cols} required for "
            f"fill_price={fill_price!r}"
        )


def _hl2_prices(high: pd.Series, low: pd.Series) -> np.ndarray:
    """Midpoints of aligned, validated price columns for single and grid fills."""
    # Promote before adding: even 200 + 198 wraps in a uint8 column.
    hi = high.to_numpy(dtype=np.float64)
    lo = low.to_numpy(dtype=np.float64)
    with np.errstate(over="ignore"):
        midpoint = hi + lo
    midpoint *= 0.5
    # The sum can overflow float64 even though the midpoint is finite.
    # Halve first only on those bars to preserve ordinary and subnormal sums.
    overflow = np.isinf(midpoint)
    if overflow.any():
        midpoint[overflow] = hi[overflow] * 0.5 + lo[overflow] * 0.5
    return midpoint


def _lagged(values: np.ndarray) -> np.ndarray:
    """`Series.shift(1).fillna(0.0)` on a float array: 0.0, then values[:-1]."""
    out = np.empty(values.shape, dtype=np.float64)
    if values.size:
        out[0] = 0.0
        out[1:] = values[:-1]
    return out


def _simple_returns(values: np.ndarray) -> np.ndarray:
    """`Series.pct_change(fill_method=None)` from bar 1 on: values[1:] /
    values[:-1] - 1, the same two IEEE operations in the same order."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return values[1:] / values[:-1] - 1.0


def _overnight_growth(
    close_prices: pd.Series, executed: pd.Series, fill_prices: pd.Series
) -> pd.Series:
    prev_close = close_prices.shift(1)
    overnight_leg = ((fill_prices - prev_close) / prev_close).fillna(0.0)
    return 1.0 + executed.shift(1).fillna(0.0) * overnight_leg


def _strategy_bar_returns(
    close_prices: pd.Series,
    executed: pd.Series,
    cost_per_unit: float,
    fill_prices: Optional[pd.Series] = None,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    The per-bar pieces of the equity curve: (net strategy return, held leg,
    position change, transaction cost).

    One definition, shared by run_strategy's Python path and the trade log,
    so a lot's return is read off exactly the arithmetic the curve uses.

    `fill_prices` is None for fill_price="close", where a change transacts at
    the previous close and a bar earns executed * close-to-close return. For
    the two-leg fills it is that bar's Open or (High + Low) / 2: the
    overnight leg (previous close -> fill) at YESTERDAY's position, the
    intraday leg (fill -> close) at TODAY's, compounded, so an unchanged
    position earns exactly the close-to-close move. backtest.cpp's
    gross_return_at compounds them identically.

    The held leg is what the position held INTO a bar earns before that
    bar's change -- 1.0 under a close fill, 1 + yesterday's position *
    overnight leg under a two-leg fill -- which is where the trade log splits
    a flip bar between the lot that closes and the lot that opens.
    """
    pos_diff = executed.diff().fillna(executed.iloc[0])
    transaction_costs = pos_diff.abs() * cost_per_unit
    if fill_prices is not None:
        held_leg = _overnight_growth(close_prices, executed, fill_prices)
        intraday_leg = (close_prices - fill_prices) / fill_prices
        gross_returns = held_leg * (1.0 + executed * intraday_leg) - 1.0
    else:
        returns = close_prices.pct_change(fill_method=None).fillna(0.0)
        held_leg = pd.Series(1.0, index=close_prices.index)
        gross_returns = executed * returns
    return gross_returns - transaction_costs, held_leg, pos_diff, transaction_costs


def _build_trade_log(
    ref_prices: pd.Series,
    close_prices: pd.Series,
    executed: pd.Series,
    cost_per_unit: float = 0.0,
    *,
    two_leg: bool = False,
    equity_curve: Optional[pd.Series] = None,
    held_leg: Optional[pd.Series] = None,
    returns_only: bool = False,
) -> pd.DataFrame:
    """
    Build a per-trade log from the same events, legs and costs the equity
    curve uses -- and reconcile with it exactly.

    return_pct IS THE LOT'S SHARE OF THE EQUITY CURVE: the equity when the
    lot ends over the equity when it began, minus one. So the product of
    (1 + return_pct/100) over the log equals the curve's final equity over
    its initial capital, costs included, under every fill_price and at every
    position size; a flat bar contributes exactly 1. Before the CHANGELOG
    entry of 2026-09-28 each lot was priced fill-to-fill with its costs
    charged as a simple fraction of notional, which matched the curve to
    first order only -- the log overstated cumulative P&L by 0.07-0.15
    points over five years of daily bars at 15 bps, and a lot sized other
    than 1 differed even at zero cost.

    Two consequences worth knowing. A position of size s is a constant
    fraction s of equity, re-marked every bar, which is what the curve
    compounds; for a unit LONG lot at zero cost return_pct is still exactly
    the fill-to-fill move (exit / entry - 1), but a short or any other size
    returns the compounded path, not s * (exit / entry - 1). And costs enter
    as the curve
    charges them -- a fraction of the equity of the bar they are paid on --
    so a round trip at cost c on a +20% move is (1 - c) * 1.2 * (1 - c) - 1,
    not 0.20 - 2c.

    A FLIP bar closes one lot and opens the opposite one, and the curve
    charges it once: gross factor minus both costs, as fractions of the
    equity the bar started with. The closing lot ends once it has earned the
    leg it still held (nothing under fill_price="close", whose exit is at the
    previous close; the overnight leg under the two-leg fills, held to the
    open) and paid its exit cost; the opening lot begins there and ends the
    bar at the curve's own equity. The two factors multiply back to the bar.

    `equity_curve` is the curve to reconcile with -- the native kernel's
    when it produced the result. Without one, the curve is built here from
    `_strategy_bar_returns`, the same arithmetic run_strategy's Python path
    uses. `two_leg` says whether `ref_prices` are the bars' own fill prices
    (next_open / hl2_exploratory) rather than the previous close.

    entry_price/exit_price use ref_prices — the same reference price series
    run_strategy's return calculation uses: Close[i-1] under
    fill_price="close" (since executed[i] = signals[i-1], a position that
    "appears" in `executed` at event date i actually earns its first
    return over Close[i-1] -> Close[i], so i-1's close is its true economic
    entry/exit point), or Open[i] / (High[i]+Low[i])/2 directly under
    "next_open"/"hl2_exploratory", where the two-leg decomposition already
    prices entries/exits at that bar's own reference price (no shift
    needed there). They label the lot; its return is read off the curve.

    A "trade" is one LOT: from the moment exposure leaves zero until it
    returns to zero. Same-sign resizes and partial reductions happen
    *inside* a trade rather than ending one. This mirrors
    backtest.cpp::apply_position_event exactly, and that shared definition
    is the point — the two used to disagree. The C++ kernel counted a
    resized lot as one trade while this function emitted two rows for it,
    so a single run_strategy result could report num_trades=1 (read from
    the native kernel) beside a two-row trade_log, with an
    avg_trade_return_pct that matched neither reading. Verified before the
    fix on a 1.0 -> 2.5 -> 0 sequence: native 1 trade / 17.4492% average,
    Python log 2 trades / 8.5113% average, from the identical inputs.

    Costs follow the same shared model: each position-changing event is
    charged abs(pdiff) * cost_per_unit, the amount actually transacted,
    which is what run_strategy deducts from the curve -- so a resize
    1.0 -> 2.5 -> 0 pays 1.0 + 1.5 + 2.5 = 5 units, not the 7 an old
    close-and-reopen reading charged. cost_per_unit is a cost per unit of
    *notional exposure traded*, so a 5x-leveraged trade pays 5x what a 1x
    trade pays.

    A lot still open at the final bar is flushed as a synthesized
    mark-to-market exit at the final Close (equity is marked to Close
    regardless of fill_price), ending at the curve's final equity. No exit
    cost is charged for it, because no exit event occurred and the equity
    curve never deducted one either.

    For a lot that was resized, entry_price is the weighted-average cost
    basis across the whole lot rather than the price of its first leg.
    position_size is the signed peak exposure the lot ever carried (2.5 for
    a lot that went 1.0 -> 2.5), not just its sign. direction
    ("long"/"short") is a readable label derived from its sign.

    Vectorized detection of position changes; only iterates over trade
    events (orders-of-magnitude fewer than bars).
    """
    pos_diff = executed.diff()
    pos_diff.iloc[0] = executed.iloc[0]
    diffs = pos_diff.to_numpy(dtype=np.float64)

    events = np.flatnonzero(diffs != 0)
    if len(events) == 0:
        return pd.DataFrame(
            columns=[
                "entry_date",
                "exit_date",
                "direction",
                "entry_price",
                "exit_price",
                "position_size",
                "return_pct",
            ]
        )

    index = executed.index

    def _aligned(series: pd.Series) -> np.ndarray:
        # Positional arrays on `executed`'s bars. Every caller passes series
        # on the same index; the reindex is for one that does not.
        if not series.index.equals(index):
            series = series.reindex(index)
        return series.to_numpy(dtype=np.float64)

    positions = executed.to_numpy(dtype=np.float64)
    refs = _aligned(ref_prices)
    closes = _aligned(close_prices)
    if equity_curve is None:
        strategy_returns, held_leg, _, _ = _strategy_bar_returns(
            close_prices.reindex(index),
            executed,
            cost_per_unit,
            ref_prices if two_leg else None,
        )
        # run_strategy's own Python curve, from 1.0: the same floor at zero
        # for a bar that loses everything.
        equity = (1.0 + strategy_returns).clip(lower=0.0).cumprod().to_numpy()
        initial = 1.0
    else:
        equity = _aligned(equity_curve)
        # run_strategy never has an event on bar 0 (executed[0] is always
        # 0), so the curve's first value is the equity every lot starts from.
        initial = float(equity[0])

    # Only a flip splits a bar between two lots. The Python path has
    # already computed its held leg. The native path needs no extra bar
    # arithmetic for close fills, or for runs without a flip.
    held = None if held_leg is None else _aligned(held_leg)
    records: List[Dict[str, Any]] = []
    returns: List[float] = []
    # The open lot: None when flat. Mirrors backtest.cpp's PositionState,
    # plus the reporting fields (entry_date / peak_size / cost_basis) the
    # C++ side has no need for because it only accumulates scalar stats.
    lot: Optional[Dict[str, Any]] = None

    def _close_record(exit_date: Any, exit_price: float, end_equity: float) -> None:
        """Emit the finished lot, ending at `end_equity`."""
        assert lot is not None
        peak = lot["peak_size"]
        start = lot["start_equity"]
        growth = end_equity / start - 1.0 if start > 0.0 else -1.0
        if returns_only:
            returns.append(round(float(growth) * 100, 4))
            return
        records.append(
            {
                "entry_date": lot["entry_date"],
                "exit_date": exit_date,
                "direction": "long" if peak > 0 else "short",
                "entry_price": round(float(lot["cost_basis"]), 4),
                "exit_price": round(float(exit_price), 4),
                "position_size": round(float(peak), 4),
                "return_pct": round(float(growth) * 100, 4),
            }
        )

    for p in events:
        date = None if returns_only else index[p]
        ref_price = float(refs[p])
        new_pos = float(positions[p])
        pdiff = float(diffs[p])
        before = float(equity[p - 1]) if p > 0 else initial
        after = float(equity[p])

        split: Optional[float] = None
        if lot is not None and (pdiff > 0) != (lot["size"] > 0):
            # Opposite sign: reduce, fully close, or close-then-flip. Only
            # the quantity that actually offsets existing exposure is
            # closed here; a flip's fresh leg is opened by the block below.
            pos_sign = 1.0 if lot["size"] > 0 else -1.0
            closing_qty = min(abs(pdiff), abs(lot["size"]))
            lot["size"] -= closing_qty * pos_sign

            if lot["size"] == 0.0:
                # A plain close ends at the bar's own equity. A flip ends at
                # the split point -- the leg the lot still held, less its
                # exit cost -- where the opposite lot begins.
                if new_pos == 0.0:
                    end = after
                else:
                    if two_leg and held is None:
                        # Use exactly the same pandas operations as the curve.
                        held = _overnight_growth(
                            close_prices.reindex(index), executed, ref_prices
                        ).to_numpy(dtype=np.float64)
                    factor = float(held[p]) if held is not None else 1.0
                    end = before * (factor - closing_qty * cost_per_unit)
                    split = end
                _close_record(date, ref_price, end)
                lot = None
        elif lot is not None:
            # Same sign: a resize/add. Blend the cost basis for the label.
            # This does NOT complete a trade — the lot lives on.
            old_notional = lot["size"] * lot["cost_basis"]
            lot["size"] += pdiff
            lot["cost_basis"] = (old_notional + pdiff * ref_price) / lot["size"]
            if abs(lot["size"]) > abs(lot["peak_size"]):
                lot["peak_size"] = lot["size"]
            continue

        if lot is None and new_pos != 0.0:
            # Opening a fresh lot — from flat at the bar's starting equity,
            # or on a flip at the split point. Uses the raw target position,
            # not a delta-derived value.
            lot = {
                "entry_date": date,
                "size": new_pos,
                "peak_size": new_pos,
                "cost_basis": ref_price,
                "start_equity": split if split is not None else before,
            }

    # Flush a lot still open at the last bar (buy-and-hold, trend
    # strategies that never exit): marked to the final Close, ending at the
    # final equity, with no exit cost.
    if lot is not None:
        _close_record(index[-1], float(closes[-1]), float(equity[-1]))

    if returns_only:
        return pd.DataFrame({"return_pct": returns})
    return pd.DataFrame(records)


def _compute_trade_stats(trade_log: pd.DataFrame) -> Dict[str, float]:
    if trade_log.empty:
        # NaN, not 0.0, for all three: 0.0 is what "every trade lost" (or
        # "every trade was flat") produces, and nothing traded. A strategy
        # that never traded read as a 0% win rate and a flat average trade,
        # which a sort or an average then took at its word. backtest.cpp
        # starts from the same NaN.
        return {
            "win_rate": float("nan"),
            "profit_factor": float("nan"),
            "num_trades": 0,
            "avg_trade_return_pct": float("nan"),
        }

    num_trades = len(trade_log)
    returns = trade_log["return_pct"].to_numpy(dtype=float)
    winners = returns[returns > 0]
    losers = returns[returns <= 0]

    win_rate = len(winners) / num_trades
    gross_profit = float(winners.sum())
    gross_loss = float(np.abs(losers).sum())
    # x/0 with x > 0 is +inf, the "never lost" reading. 0/0 -- every trade
    # returned exactly 0.0, so there is neither a gross profit nor a gross
    # loss -- is undefined, and NaN like every other 0/0 ratio in this
    # library (a Sharpe without dispersion, a Sortino or Calmar of a book
    # that never moved). It was +inf, which ranked such a run first under
    # sort_by="profit_factor". backtest.cpp's profit_factor_of is the same.
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = np.inf
    else:
        profit_factor = float("nan")

    return {
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 4),
        "num_trades": num_trades,
        "avg_trade_return_pct": round(float(trade_log["return_pct"].mean()), 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Core engine
# ──────────────────────────────────────────────────────────────────────────────


def _turnover_and_cost(
    signals: pd.Series, cost_per_unit: float, values: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Position changed, summed over bars, and the cost that charged --
    the same lagged positions the returns are computed on.

    `values` is the signal as finite float64, when the caller has it. For a
    NumPy numeric signal the lagged changes are taken on that array: the
    first lagged position is 0.0, so the first change is 0.0, as
    `diff().fillna(executed.iloc[0])` leaves it, and the rest are the same
    consecutive differences.
    """
    if values is not None and _numeric_dtype(signals):
        executed_arr = _lagged(values)
        changes = np.empty_like(executed_arr)
        if executed_arr.size:
            changes[0] = executed_arr[0]
            changes[1:] = executed_arr[1:] - executed_arr[:-1]
        turnover = float(np.abs(changes).sum())
    else:
        executed = signals.shift(1).fillna(0.0)
        pos_diff = executed.diff().fillna(executed.iloc[0])
        turnover = float(pos_diff.abs().sum())
    return {
        "turnover": round(turnover, 6),
        "realized_cost_pct": round(turnover * float(cost_per_unit), 6),
    }


def _strategy_financing(
    risk_free_rate: float,
    cash_rate: Optional[float],
    financing_rate: Optional[float],
    borrow_fee_bps: float,
    where: str,
) -> Tuple[float, float, float]:
    """The three financing terms, resolved: a rate left as None is the
    risk-free rate, which is what idle cash earns and borrowed money costs
    in the world the Sharpe is measured in."""
    cash = risk_free_rate if cash_rate is None else cash_rate
    debit = risk_free_rate if financing_rate is None else financing_rate
    cash = require_finite_scalar(cash, "cash_rate", where)
    debit = require_finite_scalar(debit, "financing_rate", where)
    borrow = require_finite_scalar(borrow_fee_bps, "borrow_fee_bps", where, minimum=0.0)
    return float(cash), float(debit), float(borrow)


#: run_strategy's financing scalars at their defaults: what "not given" is
#: when a FinancingSpec arrives with them.
_STRATEGY_SCALAR_DEFAULTS: Dict[str, Any] = {
    "risk_free_rate": 0.0,
    "cash_rate": None,
    "financing_rate": None,
    "borrow_fee_bps": 0.0,
}


def _spec_or_none(
    financing: Any,
    where: str,
    risk_free_rate: float,
    cash_rate: Optional[float],
    financing_rate: Optional[float],
    borrow_fee_bps: float,
) -> Optional[FinancingSpec]:
    """The financing spec, refused beside any scalar term set away from its
    default and refused with segregated proceeds, which this engine's one
    cash account does not hold apart."""
    spec = as_financing_spec(financing, f"{where}: financing")
    if spec is None:
        return None
    refuse_scalars_with_spec(
        {
            "risk_free_rate": risk_free_rate,
            "cash_rate": cash_rate,
            "financing_rate": financing_rate,
            "borrow_fee_bps": borrow_fee_bps,
        },
        _STRATEGY_SCALAR_DEFAULTS,
        where,
    )
    if spec.segregated:
        raise ValidationError(
            f"{where}: financing.short_proceeds='segregated' is not something "
            "this engine can hold: a signal is a fraction of one equity, and a "
            "short's proceeds are part of the cash it earns on. Use "
            "short_proceeds='net_cash' here, or run_portfolio_simulation, "
            "which keeps proceeds with the lender."
        )
    return spec


def _spec_per_bar(
    spec: FinancingSpec,
    index: pd.Index,
    asset: Optional[str],
    signals: Optional[np.ndarray],
    where: str,
) -> Dict[str, np.ndarray]:
    """
    A financing spec as the four per-bar fractions run_strategy accrues and
    measures against, each annual rate * calendar days / basis (0 on bar 0):
    `cash` (what a unit of cash earned), `debit` (what a unit borrowed
    paid), `borrow` (what a unit short paid) and `benchmark` (the rate the
    Sharpe subtracts). backtest.cpp reads the same four arrays.

    `signals` are the raw signals, or None when every signal the run will
    see is not known yet (a grid checks each combination as it builds it);
    a short in them with no borrow rate is refused, naming `asset`.
    """
    gaps = calendar_day_gaps(index)
    frac = gaps / spec.basis
    applied = spec.applied_benchmark(index)
    bps = spec.borrow_rate_for(asset)
    if bps is None and signals is not None:
        _refuse_unpriced_short(spec, asset, signals, where)
    credit = applied - spec.credit_spread_bps / 10_000.0
    debit = applied + spec.debit_spread_bps / 10_000.0
    return {
        "cash": credit * frac,
        "debit": debit * frac,
        "borrow": ((0.0 if bps is None else bps) / 10_000.0) * frac,
        "benchmark": applied * frac,
    }


def _refuse_unpriced_short(
    spec: FinancingSpec, asset: Optional[str], signals: np.ndarray, where: str
) -> None:
    """Refuse a short held with no borrow rate under a spec. The last
    signal is never held (it would fill after the last bar)."""
    if spec.borrow_rate_for(asset) is not None:
        return
    held = np.asarray(signals, dtype=np.float64)[:-1]
    if not (held < 0.0).any():
        return
    name = repr(asset) if asset is not None else "this run's instrument"
    hint = (
        f"set borrow_bps[{asset!r}] or default_borrow_bps"
        if asset is not None
        else "pass asset= to name it (borrow_bps is keyed by asset) or set "
        "default_borrow_bps"
    )
    raise ValidationError(
        f"{where}: the signal holds {name} short and financing has no borrow "
        "rate for it. A short is borrowed stock, and with a financing spec in "
        f"use nothing borrows for free by default: {hint}."
    )


def _native_per_bar(per_bar: Optional[Dict[str, np.ndarray]]) -> Dict[str, Any]:
    """The kernel's keyword arguments for a spec's per-bar arrays: all three
    financing arrays when any is nonzero, the benchmark when it is nonzero,
    and nothing at all for a spec that accrues nothing -- which the kernel
    then runs exactly as a zero-rate call."""
    if per_bar is None:
        return {}
    kwargs: Dict[str, Any] = {}
    if per_bar["cash"].any() or per_bar["debit"].any() or per_bar["borrow"].any():
        kwargs.update(
            cash_per_bar=np.ascontiguousarray(per_bar["cash"], dtype=np.float64),
            debit_per_bar=np.ascontiguousarray(per_bar["debit"], dtype=np.float64),
            borrow_per_bar=np.ascontiguousarray(per_bar["borrow"], dtype=np.float64),
        )
    if per_bar["benchmark"].any():
        kwargs["benchmark_per_bar"] = np.ascontiguousarray(
            per_bar["benchmark"], dtype=np.float64
        )
    return kwargs


def _with_financing(
    strategy_returns: pd.Series,
    executed: pd.Series,
    *,
    two_leg: bool,
    cash_rate: float,
    financing_rate: float,
    borrow_fee_bps: float,
    periods_per_year: int,
    per_bar: Optional[Dict[str, np.ndarray]] = None,
) -> pd.Series:
    """
    Each bar's return plus what its cash earned, its leverage cost and its
    short paid, as fractions of the equity it started with.

    The account holds `1 - held` of its equity in cash, where `held` is the
    position at the previous close: positive cash earns cash_rate, negative
    cash (a position above 1x) pays financing_rate, and a short pays the
    borrow fee on its size, each per bar at rate / periods_per_year. Nothing
    accrues on bar 0. backtest.cpp's financing_at is the same two selects in
    the same order, so a bar's return is the same double on both paths.

    `per_bar` is a financing spec's own fractions (see `_spec_per_bar`),
    which replace the three rate / periods_per_year quotients element for
    element.

    With every rate zero this returns `strategy_returns` itself, untouched.
    """
    if per_bar is not None:
        if not (
            per_bar["cash"].any() or per_bar["debit"].any() or per_bar["borrow"].any()
        ):
            return strategy_returns
        cash_pp: Any = per_bar["cash"]
        debit_pp: Any = per_bar["debit"]
        borrow_pp: Any = per_bar["borrow"]
    else:
        if cash_rate == 0.0 and financing_rate == 0.0 and borrow_fee_bps == 0.0:
            return strategy_returns
        cash_pp = cash_rate / periods_per_year
        debit_pp = financing_rate / periods_per_year
        borrow_pp = borrow_fee_bps / 10_000.0 / periods_per_year
    held_series = executed.shift(1).fillna(0.0) if two_leg else executed
    held = held_series.to_numpy(dtype=np.float64)
    cash_frac = 1.0 - held
    financing = np.where(
        cash_frac > 0.0, cash_frac * cash_pp, cash_frac * debit_pp
    ) - np.where(held < 0.0, -held * borrow_pp, 0.0)
    if financing.size:
        financing[0] = 0.0
    return strategy_returns + financing


def _ratios_after_bar_zero(
    strategy_returns: pd.Series,
    risk_free_rate: float,
    periods_per_year: int,
    financed: bool = False,
    benchmark: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Sharpe and Sortino over the risk-free rate as it accrued: rate /
    periods_per_year on every bar after bar 0, and nothing on bar 0, the
    account's opening, over which no time passed. Charging that bar a
    period of the rate gave a book that only held cash -- and earned the
    rate on every other bar -- a Sharpe of -sqrt(periods_per_year / n)
    rather than zero. backtest.cpp sums the same excess.

    At a zero rate this is `sharpe_ratio` and `sortino_ratio` themselves,
    so a rate-free run reports exactly what it always did.

    `financed`: whether cash earned or leverage paid a rate. A book that
    then sits in cash earns exactly the rate on every bar after bar 0, so
    its only dispersion is bar 0's placeholder; its Sharpe is NaN, as
    backtest.cpp reports it, because there is no risk to divide by.

    `benchmark`: a financing spec's benchmark as each bar accrued it (0 on
    bar 0), which replaces rate / periods_per_year.
    """
    if benchmark is not None:
        sharpe, sortino = ratios_over_benchmark(
            strategy_returns,
            pd.Series(benchmark, index=strategy_returns.index, dtype=float),
            periods_per_year,
        )
    elif risk_free_rate == 0.0:
        sharpe, sortino = (
            sharpe_ratio(strategy_returns, 0.0, periods_per_year),
            sortino_ratio(strategy_returns, 0.0, periods_per_year),
        )
    else:
        benchmark = pd.Series(
            risk_free_rate / periods_per_year,
            index=strategy_returns.index,
            dtype=float,
        )
        if len(benchmark):
            benchmark.iloc[0] = 0.0
        sharpe, sortino = ratios_over_accrued_rate(
            strategy_returns,
            risk_free_rate,
            periods_per_year=periods_per_year,
            benchmark=benchmark,
        )
    after = strategy_returns.to_numpy(dtype=np.float64)[1:]
    if financed and after.size >= 2:
        scale = float(np.max(np.abs(after)))
        if scale > 0.0 and float(after.max() - after.min()) <= scale * 1e-12:
            sharpe = float("nan")
    return sharpe, sortino


def _undefined_ratios_as_nan(
    sortino: Any,
    calmar: Any,
    profit_factor: Any,
    total_return: Any,
    annualized_vol: Any,
    num_trades: Any,
    risk_free_rate: float,
    win_rate: Any = None,
) -> tuple:
    """
    The 0/0 convention for a native result, applied at the boundary.

    backtest.cpp now returns NaN, not +inf, for a Sortino or Calmar over an
    empty denominator when the numerator is zero too, and NaN, not 0.0, for
    the profit factor of a run that never traded -- the same convention
    `risk_metrics` and `_compute_trade_stats` follow. An extension compiled
    before that change keeps the old values until it is rebuilt, and the old
    +inf ranked a do-nothing parameter set first, so the rule is enforced
    here as well, the way the Sharpe convention is below. Idempotent after a
    rebuild. Works on scalars and on whole grid columns alike.

    A Sortino is 0/0 only when every excess return is exactly zero: a book
    that never moved under a zero rate (a positive rate makes the first bar
    downside; a negative one makes every flat bar a gain, and +inf is right).
    A Calmar over no drawdown is 0/0 when the curve did not grow. A profit
    factor of +inf is 0/0 when no trade won (`win_rate` 0): +inf means there
    was no gross loss, and with no winner there was no gross profit either --
    every trade returned exactly zero.
    """
    total_return = np.asarray(total_return, dtype=float)
    no_motion = (total_return == 0.0) & (np.asarray(annualized_vol, dtype=float) == 0.0)
    sortino = np.asarray(sortino, dtype=float)
    calmar = np.asarray(calmar, dtype=float)
    sortino = np.where(
        np.isinf(sortino) & no_motion & (risk_free_rate >= 0.0), np.nan, sortino
    )
    calmar = np.where(np.isinf(calmar) & (total_return <= 0.0), np.nan, calmar)
    profit_factor = np.asarray(profit_factor, dtype=float)
    undefined = np.asarray(num_trades) == 0
    if win_rate is not None:
        undefined = undefined | (
            np.isinf(profit_factor) & (np.asarray(win_rate, dtype=float) == 0.0)
        )
    profit_factor = np.where(undefined, np.nan, profit_factor)
    return sortino, calmar, profit_factor


def run_strategy(
    price_data: pd.DataFrame,
    signal_series: pd.Series,
    initial_capital: float = 10_000.0,
    commission_pct: float = 0.001,
    slippage_pct: float = 0.0005,
    include_trade_log: bool = False,
    fill_price: str = "close",
    risk_free_rate: float = 0.0,
    adjusted: Optional[bool] = None,
    periods_per_year: Optional[int] = None,
    interval: Optional[str] = None,
    cash_rate: Optional[float] = None,
    financing_rate: Optional[float] = None,
    borrow_fee_bps: float = 0.0,
    financing: Optional[Any] = None,
    asset: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Vectorized backtesting engine with transaction costs.

    Args:
        price_data: DataFrame with 'Close' column (and 'Open' if fill_price="next_open").
            Its index must be sorted and unique: bar order is time order.
        signal_series: Series of 1 (long), 0 (flat), -1 (short), aligned to
            price_data by date. Its index must be unique.
        periods_per_year: bars per year for every annualized metric
            (volatility, Sharpe, Sortino, Calmar). A positive whole number.
        interval: the interval the bars were fetched at ("1d", "1wk",
            "1mo", ...), used for periods_per_year when that is not given.
            With neither, the number is read off the bar spacing (daily ->
            252, weekly -> 52, monthly -> 12, quarterly -> 4), and when the
            spacing cannot say (intraday bars, irregular spacing, a
            non-date index) 252 is used and a warning says so. The value
            used and where it came from are returned as `periods_per_year`
            and `periods_per_year_source`. This engine used 252 always, so
            weekly bars reported a volatility 2.2x too high and monthly bars
            a CAGR of 38%/yr against a true 1.6%.
        initial_capital: Starting capital.
        commission_pct: Commission per unit of position changed (default 0.1%).
        slippage_pct: Slippage per unit of position changed (default 0.05%).
        include_trade_log: If True, build and return per-trade log.
        risk_free_rate: Annualized risk-free rate as a decimal fraction
            (0.045 = 4.5%), subtracted per period (rate / periods_per_year)
            from every bar after the first before Sharpe and Sortino -- bar
            0 is the account opening, over which nothing accrued. Defaults
            to 0.0 — the value this engine always assumed — so an unset
            rate cannot move a number that was already reported. It is also
            the default for cash_rate and financing_rate below, so a rate
            given here is EARNED by idle cash and PAID by leverage, as the
            Sharpe that subtracts it assumes. Passed identically to the
            native kernel and the Python fallback: a machine with the C++
            extension built must not report a different ratio from one
            without it.
        cash_rate: Annual rate earned by the uninvested fraction of equity,
            1 - signal, when positive -- a flat bar, a 0.5 position's other
            half, and a short's proceeds on top of the equity. None (default)
            is risk_free_rate. Accrued per bar at cash_rate /
            periods_per_year, the convention the Sharpe uses.
        financing_rate: Annual rate paid on exposure beyond 1x, signal - 1,
            when positive. None (default) is risk_free_rate. With both at
            the rate, a constant k-times signal returns k*R - (k - 1)*r on
            every bar, so its Sharpe is the 1x Sharpe -- at 5% the same
            signal read -0.062 at 3x against -0.258 at 1x, because the two
            borrowed units were free.
        borrow_fee_bps: Annual basis points paid on a short's size, |signal|
            when the signal is negative. 0.0 (default) borrows for free.
            All three accrue on the position held at the previous close
            (the lagged signal under a close fill, the one before it under
            a two-leg fill, whose change lands at the next open), from the
            second bar on; with all three zero no bar changes.
        financing: the full terms instead of the three rates above -- a
            `backtest.financing.FinancingSpec` (or its input model, or a
            mapping of its fields). Cash earns its benchmark less the credit
            spread, borrowing beyond 1x pays the benchmark plus the debit
            spread, and a short pays the asset's borrow rate, each per bar
            at rate * calendar days / the spec's day count (so the bars
            must be dated) on the benchmark in force on the previous bar.
            The benchmark is then also the rate the Sharpe and Sortino
            subtract, bar by bar, in place of risk_free_rate. Refused beside
            risk_free_rate, cash_rate, financing_rate or borrow_fee_bps set
            away from their defaults, with segregated short proceeds (one
            cash account holds a short's proceeds), and for a short with no
            borrow rate.
        asset: the instrument's name, which picks its entry in the spec's
            borrow_bps. Without it only default_borrow_bps applies.
        adjusted: whether the bars are split-adjusted, when the caller
            knows (a provider's DataSetMetadata.split_adjusted). Read from
            `price_data.attrs` when not passed (`split_adjusted`, else the
            older `adjusted` stamp). Used only
            to phrase the split screen's warning: this engine compounds
            every bar return, so an unadjusted split prints as a real
            -50% bar (a 10:1 split reported buy-and-hold at -62% against
            +276% true, findings D6).
        fill_price: "close" (default) — a signal known at bar t-1's close is
            assumed filled at that same close, earning bar t's full
            close-to-close return. "next_open" — decomposes each bar into
            an overnight leg (prior close -> this bar's open, priced at
            yesterday's position) and an intraday leg (this bar's open ->
            close, priced at today's position), so an entry only earns its
            own open-to-close move, an exit still bears the overnight gap
            it was held through before selling at the open, and a held
            position compounds the two legs, earning exactly the
            close-to-close move. (They used to be added, which left the
            equity curve 0.2-0.5 points below the fill-to-fill trade log
            over five years of daily bars at zero cost.)
            "hl2_exploratory" — identical two-leg decomposition, but using
            that bar's own (High + Low) / 2 ("HL2") as the reference fill
            price instead of Open. This is NOT a bid/ask midpoint quote —
            it requires knowing the bar's High and Low, which are only
            determined once the bar has already completed, so pricing a
            fill at a bar's own HL2 is look-ahead the same way fill_price=
            "close" is (see the warning below); the name says "exploratory"
            deliberately, so it's never mistaken for a real, tradable
            execution price. entry_price/exit_price in the trade log use
            this same fill-mode-aware reference price, not always Close —
            see _build_trade_log.

    Returns:
        Dict with performance metrics, equity curve, `periods_per_year` and
        `periods_per_year_source`, `return_basis` (what the compounded
        bar returns are: "total_return" when the frame's provider adjusted
        for dividends, "price_return" when it did not, "unknown" when the
        frame does not say -- read off `price_data.attrs`, see
        `data.adjustment`), and optionally trade_log. When fill_price
        is "close" or "hl2_exploratory", result["warnings"] includes a
        look-ahead-bias caveat (see below). sortino_ratio and calmar_ratio
        are +inf over an empty denominator with a positive numerator and
        NaN when both are zero (a book that never moved); profit_factor is
        +inf when no trade lost and some trade won, and NaN when nothing
        traded or every trade returned exactly zero (0/0); win_rate and
        avg_trade_return_pct are NaN when nothing traded, for there is no
        trade to count or average (they were 0.0). The trade log's
        return_pct is each lot's share of the equity curve, so the log
        compounds to exactly the curve's total return -- see
        _build_trade_log.

    Raises:
        ValidationError: fill_price is not one of "close", "next_open",
            "hl2_exploratory"; a cost, the capital, the risk-free rate or
            periods_per_year is out of range; or price_data's index is
            unsorted or duplicated, or signal_series' index is duplicated.
    """
    if fill_price not in _VALID_FILL_PRICES:
        raise ValidationError(
            f"fill_price must be one of {_VALID_FILL_PRICES}, got {fill_price!r}"
        )
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValidationError(
            f"initial_capital must be positive and finite, got {initial_capital!r} "
            "— a zero/negative/non-finite value silently produces inf/nan in "
            "total_return and calmar_ratio instead of a meaningful result."
        )
    for name, value in (
        ("commission_pct", commission_pct),
        ("slippage_pct", slippage_pct),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValidationError(
                f"{name} must be non-negative and finite, got {value!r}"
            )
    # Up front, for both paths. The native binding refuses a NaN rate and
    # sharpe_ratio refuses one on the Python path, but only after the whole
    # simulation has run -- and a build that predated the binding check
    # returned a NaN Sharpe beside a +inf Sortino. Any sign is allowed:
    # negative policy rates are real.
    require_finite_scalar(risk_free_rate, "risk_free_rate", "run_strategy")
    spec = _spec_or_none(
        financing,
        "run_strategy",
        risk_free_rate,
        cash_rate,
        financing_rate,
        borrow_fee_bps,
    )
    cash_rate, financing_rate, borrow_fee_bps = _strategy_financing(
        risk_free_rate, cash_rate, financing_rate, borrow_fee_bps, "run_strategy"
    )

    # Columns each fill mode actually reads — checked up front so a missing
    # one is a clear error naming the mode that needs it, not a raw KeyError
    # from deep inside the return calculation.
    _require_fill_columns(price_data, fill_price)

    # Bar order is time order on both paths below, and the intersection
    # keeps price_data's own order, so an unsorted price index is refused
    # here, before anything is computed from it. The signal is read onto
    # those bars by label, so only a repeated signal date matters.
    require_sorted_unique_index(price_data.index, "price_data", "run_strategy")
    require_sorted_unique_index(
        signal_series.index, "signal_series", "run_strategy", order_matters=False
    )

    # Fast path: skip the intersection + two .loc[] calls entirely when the
    # indices are already identical (the common case for a signal derived
    # directly from price_data) -- .equals() is a cheap array comparison,
    # intersection+loc is real allocation work neither index needs here.
    if price_data.index.equals(signal_series.index):
        idx = price_data.index

        # The frame's own index is the key, so a label lookup would select
        # every row in place, with this same index.
        def column(name: str) -> pd.Series:
            return price_data[name]

    else:
        idx = price_data.index.intersection(signal_series.index)

        def column(name: str) -> pd.Series:
            return price_data.loc[idx, name]

    prices = column("Close")
    # Derived signals typically share the price index object. For equal
    # but distinct indexes keep .loc's version-specific metadata behavior.
    signals = signal_series if signal_series.index is idx else signal_series.loc[idx]

    # Finite-input contract, enforced once here for EVERY path.
    #
    # This used to live inside the C++ branch only, which made the contract
    # depend on whether the extension happened to be built: the same call with
    # the same data raised ValidationError with _sqt_core present and silently
    # produced NaN metrics without it. It also never covered fill_price=
    # "next_open"/"hl2_exploratory" at all, where a NaN reference price is
    # worse than merely NaN-poisoning the result -- pandas' cumprod() is
    # skipna=True, so the NaN bar's return is silently DROPPED from the
    # compounded equity curve and total_return is computed over a quietly
    # shortened series that still looks like a complete one.
    if len(idx) == 0:
        # After intersecting price dates with signal dates there may be
        # nothing left. Everything below assumes at least one bar, and the
        # failure surfaced far from here as an empty-slice error.
        raise ValidationError(
            "price_data and signal_series share no dates, so there is nothing "
            "to backtest. Check that the two are on the same calendar and "
            "cover overlapping ranges."
        )
    # Resolved once, on the bars actually backtested, and passed to BOTH
    # paths -- the native kernel took this number all along and was always
    # handed 252.0.
    ppy, ppy_source, ppy_warnings = resolve_periods_per_year(
        idx,
        periods_per_year=periods_per_year,
        interval=interval,
        where="run_strategy",
    )
    prices_arr = prices.to_numpy(dtype=np.float64)
    signals_arr = signals.to_numpy(dtype=np.float64)
    # STRICTLY POSITIVE, not merely finite. Every price column here feeds a
    # ratio -- pct_change for Close, open/prev_close and close/open for the
    # fill-aware paths -- so 0.0 divides by zero and a negative price flips
    # the sign of the return it produces. Both are perfectly finite, so the
    # finite check alone passed them: a single Close of -5.0 produced a
    # total_return of +0.397914 (a plausible profit computed through a
    # negative price), and a Close of 0.0 produced a silent -1.0 wipeout.
    _require_positive_prices(prices, "Close", "run_strategy", prices_arr)
    require_finite_array(signals_arr, "signals", "run_strategy")
    fill_series = None
    if fill_price == "next_open":
        fill_series = column("Open")
        _require_positive_prices(fill_series, "Open", "run_strategy")
    elif fill_price == "hl2_exploratory":
        high = column("High")
        _require_positive_prices(high, "High", "run_strategy")
        low = column("Low")
        _require_positive_prices(low, "Low", "run_strategy")
        fill_series = pd.Series(_hl2_prices(high, low), index=high.index)

    # The spec's per-bar fractions, on the bars actually backtested, built
    # once and read by both paths. None without a spec.
    per_bar = (
        _spec_per_bar(spec, idx, asset, signals_arr, "run_strategy")
        if spec is not None
        else None
    )
    financed = (
        bool(per_bar["cash"].any() or per_bar["debit"].any() or per_bar["borrow"].any())
        if per_bar is not None
        else bool(cash_rate or financing_rate or borrow_fee_bps)
    )
    # The rate the Sharpe subtracts per bar under a spec, and the number the
    # 0/0 convention reads its sign from.
    sharpe_benchmark = per_bar["benchmark"] if per_bar is not None else None
    rate_for_conventions = (
        float(np.mean(per_bar["benchmark"][1:]))
        if per_bar is not None and len(idx) > 1
        else risk_free_rate
    )

    n_bars = len(prices)
    logger.debug(
        "[run_strategy] bars=%d  capital=%.0f  commission=%.4f  slippage=%.4f  fill_price=%s",
        n_bars,
        initial_capital,
        commission_pct,
        slippage_pct,
        fill_price,
    )

    # `returns`/`executed` are NOT computed here anymore -- the C++ path
    # below needs neither (it recomputes both internally from raw prices/
    # signals), and building them unconditionally was pure waste whenever
    # the C++ kernel actually ran. Each is now computed only where it's
    # actually used: `executed` lazily inside the C++ branch (only if
    # include_trade_log requests a Python-side trade log) or unconditionally
    # at the top of the Python fallback branch below (where both are
    # genuinely needed for the return/cost calculation itself).

    warnings: List[str] = list(ppy_warnings)
    # ── The split screen (findings D6) ──────────────────────────────────
    # Nothing under backtest/ read the provider's `adjusted` flag, and a
    # split on unadjusted bars is a real -50% bar to this engine: LRCX's
    # 10:1 split reported buy-and-hold at -62.40% against +276.04% true,
    # and a short held through it printed a fictitious +93%. The engine
    # already walks every bar for the total-loss guard; this pass is free.
    warnings.extend(
        split_screen_warnings(
            prices,
            adjusted if adjusted is not None else split_adjusted_of(price_data),
        )
    )
    # Whether the returns compounded below include dividends, as the
    # provider stamped the frame. One frame, one basis: nothing to mix.
    return_basis = return_basis_of(price_data)
    if fill_price == "close":
        warnings.append(
            "fill_price='close': a signal known at bar t-1's close is assumed filled "
            "at that same close. If signal_series was derived from that bar's own "
            "Close (e.g. a same-day indicator/score), this is a look-ahead bias — the "
            "trade could not actually have been placed at that price in real time. "
            "Use fill_price='next_open' for a lookahead-free simulation."
        )
    elif fill_price == "hl2_exploratory":
        warnings.append(
            "fill_price='hl2_exploratory': fills at a bar's own (High + Low) / 2 — "
            "not a real bid/ask midpoint quote, and not knowable until that bar has "
            "already completed (High/Low are only determined in retrospect), so this "
            "is look-ahead the same way fill_price='close' is. Intended for "
            "exploratory analysis only; use fill_price='next_open' for a "
            "lookahead-free simulation."
        )

    # ── C++ fast path ─────────────────────────────────────────────────────────
    # Pass raw signals — C++ applies the one-bar lag internally (executed[i] = signals[i-1]).
    # Do NOT pass `executed` here: it is already shifted, which would cause a 2-bar lag.
    #
    # EVERY fill mode runs here now. The kernel used to know only Close
    # prices, so "next_open" and "hl2_exploratory" always fell back to
    # Python -- which meant the MORE REALISTIC execution model was also the
    # slow one, and the native grid could not be used for it at all. The
    # kernel now takes an optional per-bar reference (fill) price and applies
    # the same two-leg overnight/intraday decomposition this module's Python
    # fallback does.
    # ── total-loss guard, BEFORE either path ─────────────────────────────
    # A bar return at or below -100% wipes the account out. Neither engine
    # models that: both compound `1 + r` unguarded, so equity goes NEGATIVE
    # and then keeps compounding. A 1x short (signal -1.0, inside the
    # documented {-1, 0, 1}) through a +200% bar gave
    # [10000, 10000, 10000, -10000, -11666, -12833] -- equity getting MORE
    # negative on bars where the short profits, max_drawdown -2.283 (deeper
    # than a total loss), and at 2x through a -60% bar a sharpe_ratio of
    # +2.5923 on a dead account.
    #
    # This refuses rather than truncating, because the engine has no
    # bankruptcy model to truncate INTO -- no margin call, no forced
    # liquidation, no borrow. Returning a number for a scenario it cannot
    # represent is what produced the +2.59 Sharpe. `run_portfolio_simulation`
    # models the account properly and is the tool for leveraged shorts.
    #
    # Computed from `prices` and `signals` directly because `returns` is
    # built after the dispatch below; it is the same one-bar lag both paths
    # apply. Bar 0 is 0.0 * 0.0 and cannot lose, so for NumPy numeric
    # columns the arrays from bar 1 answer whether any bar does, and only a
    # loss needs the labelled Series. Other dtypes keep the Series
    # arithmetic, which is also what refuses one that cannot be divided.
    _wipeout = None
    if not (
        _numeric_dtype(prices)
        and _numeric_dtype(signals)
        and not np.any(signals_arr[:-1] * _simple_returns(prices_arr) <= -1.0)
    ):
        _wipeout = signals.shift(1).fillna(0.0) * prices.pct_change(
            fill_method=None
        ).fillna(0.0)
    if _wipeout is not None and bool((_wipeout <= -1.0).any()):
        _at = _wipeout.index[_wipeout <= -1.0][0]
        raise ValidationError(
            f"run_strategy: the position loses "
            f"{float(_wipeout.loc[_at]) * 100:.1f}% of the account on the bar "
            f"at {_at}, which is a total loss. This engine compounds "
            f"(1 + r) with no bankruptcy model, so it would carry equity "
            f"negative from there and report a drawdown deeper than -100% "
            f"and a Sharpe computed on a dead account. Reduce the signal "
            f"magnitude, or use run_portfolio_simulation, which models cash "
            f"and margin."
        )

    if HAS_CPP and _cpp_core is not None:
        logger.debug("[run_strategy] using C++ kernel  fill_price=%s", fill_price)
        ref_arr = (
            None if fill_series is None else fill_series.to_numpy(dtype=np.float64)
        )
        # prices_arr/signals_arr were built and validated above, for every
        # path — not just this one.
        r = _cpp_core.run_strategy(
            prices_arr,
            signals_arr,
            initial_capital,
            commission_pct,
            slippage_pct,
            float(ppy),
            ref_arr,
            risk_free_rate,
            cash_rate=cash_rate,
            financing_rate=financing_rate,
            borrow_fee_bps=borrow_fee_bps,
            **_native_per_bar(per_bar),
        )
        equity_values = np.asarray(r["equity_curve"], dtype=np.float64)
        equity_curve = pd.Series(equity_values, index=idx)

        # THE ZERO-DISPERSION CONVENTION, applied at the boundary.
        # `backtest.cpp` returned 0.0 for a Sharpe with no dispersion where
        # `metrics/risk_metrics.py` returns NaN, and that is not cosmetic:
        # in `backtest_grid` a no-trade combination scored 0.0 natively and
        # sorted ABOVE genuinely losing combinations, while in Python it
        # sorts to the bottom as NaN -- the two backends ranked the same
        # grid differently.
        #
        # The kernel source is fixed too, but a compiled extension already
        # in the tree keeps the old value until it is rebuilt, so the
        # convention is enforced here as well. Idempotent: after a rebuild
        # the kernel returns NaN and this changes nothing.
        # `pct_change(fill_method=None).dropna()` on the curve's array.
        native_returns = _simple_returns(equity_values)
        native_returns = native_returns[~np.isnan(native_returns)]
        r = dict(r)
        if native_returns.size and has_no_dispersion(native_returns):
            r["sharpe_ratio"] = float("nan")
        # The 0/0 convention for Sortino, Calmar and a no-trade profit
        # factor, enforced here for the same reason -- see the helper.
        sortino_v, calmar_v, pf_v = _undefined_ratios_as_nan(
            r["sortino_ratio"],
            r["calmar_ratio"],
            r["profit_factor"],
            r["total_return"],
            r["annualized_volatility"],
            r["num_trades"],
            rate_for_conventions,
            win_rate=r["win_rate"],
        )
        r["sortino_ratio"] = float(sortino_v)
        r["calmar_ratio"] = float(calmar_v)
        r["profit_factor"] = float(pf_v)
        # win_rate/profit_factor/num_trades/avg_trade_return_pct: read
        # straight from the native result. backtest.cpp's own trade-log
        # logic uses the identical convention _build_trade_log does (one
        # lot per excursion from zero, its return read off the equity curve
        # it shares, a flip bar split at the leg the old lot still held),
        # and TestNativeTradeStatsCorrectness pins native and Python trade
        # stats against each other -- so rebuilding the full Python trade
        # log here just to recompute numbers the C++ kernel already
        # returned would be redundant work, not a correctness requirement.
        # The Python trade log itself is still built below, but only when
        # include_trade_log actually asks for the DataFrame, not for its
        # stats.
        result: Dict[str, Any] = {
            "final_equity": round(float(r["final_equity"]), 2),
            "total_return": round(float(r["total_return"]), 6),
            "annualized_volatility": round(float(r["annualized_volatility"]), 6),
            "sharpe_ratio": round(float(r["sharpe_ratio"]), 4),
            "sortino_ratio": round(float(r["sortino_ratio"]), 4),
            "max_drawdown": round(float(r["max_drawdown"]), 6),
            "calmar_ratio": round(float(r["calmar_ratio"]), 4),
            "num_trades": int(r["num_trades"]),
            "win_rate": round(float(r["win_rate"]), 4),
            "profit_factor": round(float(r["profit_factor"]), 4),
            "avg_trade_return_pct": round(float(r["avg_trade_return_pct"]), 4),
            "equity_curve": equity_curve,
            "warnings": warnings,
            "periods_per_year": ppy,
            "periods_per_year_source": ppy_source,
            "return_basis": return_basis,
        }
        # Turnover and the cost it realized, which the Python path computes
        # on its way to the returns and this path recomputes here from the
        # same lagged positions; both were dropped on the floor before.
        result.update(
            _turnover_and_cost(signals, commission_pct + slippage_pct, signals_arr)
        )
        if include_trade_log:
            executed = signals.shift(1).fillna(0.0)
            # Same reference-price convention the Python path uses: Close[i-1]
            # under "close" (a position appearing at bar i earns its first
            # return over Close[i-1] -> Close[i]), or that bar's own fill
            # price under the fill-aware modes, where the two-leg
            # decomposition already prices entries and exits there.
            ref_for_log = fill_series if fill_series is not None else prices.shift(1)
            # Reconciled with THIS curve -- the kernel's -- so the log's lots
            # multiply back to exactly the equity the result reports.
            result["trade_log"] = _build_trade_log(
                ref_for_log,
                prices,
                executed,
                commission_pct + slippage_pct,
                two_leg=fill_price != "close",
                equity_curve=equity_curve,
            )
        logger.debug(
            "[run_strategy] C++  return=%.2f%%  sharpe=%.3f  trades=%d  maxdd=%.2f%%",
            result["total_return"] * 100,
            result["sharpe_ratio"],
            result["num_trades"],
            result["max_drawdown"] * 100,
        )
        return result

    # ── Python fallback ───────────────────────────────────────────────────────
    logger.debug("[run_strategy] using Python fallback  fill_price=%s", fill_price)
    executed = signals.shift(1).fillna(0.0)
    cost_per_unit = commission_pct + slippage_pct

    if fill_series is not None:
        # Two-leg decomposition, correct for entries, continuations, exits,
        # and same-bar flips alike:
        #   overnight leg (Close[t-1] -> ref_price[t]) priced at YESTERDAY's
        #     position (executed.shift(1)) — captures the gap a position
        #     still held overnight is exposed to, including on an exit bar
        #     (sold at today's reference price, so still exposed to the
        #     overnight gap but not today's remaining move).
        #   intraday leg (ref_price[t] -> Close[t]) priced at TODAY's
        #     position (executed) — captures a same-day entry's move from
        #     the reference price to the close, and a held-through day's
        #     remaining move.
        # The legs COMPOUND: the intraday leg is earned on the equity the
        # overnight leg left, so an unchanged position earns exactly the
        # close-to-close move. They used to be summed, which dropped the
        # product term -- over five years of daily bars at zero cost that
        # put the equity curve 0.2-0.5 points below the fill-to-fill trade
        # log, the curve being the approximate side. backtest.cpp's
        # gross_return_at compounds them identically. "next_open" uses that
        # bar's Open as the reference price; "hl2_exploratory" uses (High + Low) / 2 —
        # NOT a real bid/ask midpoint, and only knowable after the bar has
        # already completed (see the look-ahead warning above).
        ref_prices = fill_series
        strategy_returns, held_leg, pos_diff, transaction_costs = _strategy_bar_returns(
            prices, executed, cost_per_unit, ref_prices
        )
    else:
        strategy_returns, held_leg, pos_diff, transaction_costs = _strategy_bar_returns(
            prices, executed, cost_per_unit
        )
        # executed[i] = signals[i-1], so a position "appearing" in `executed`
        # at bar i actually earns its first return over Close[i-1] -> Close[i]
        # — Close[i-1] is its true economic entry/exit reference, not Close[i]
        # (only used for the trade log below; the return calc above is
        # already correct as-is).
        ref_prices = prices.shift(1)
    # What the cash earned and the leverage and shorts cost, on the position
    # held at the previous close -- backtest.cpp's financing_at, expression
    # for expression, so the two paths agree bit for bit per bar.
    strategy_returns = _with_financing(
        strategy_returns,
        executed,
        two_leg=fill_price != "close",
        cash_rate=cash_rate,
        financing_rate=financing_rate,
        borrow_fee_bps=borrow_fee_bps,
        periods_per_year=ppy,
        per_bar=per_bar,
    )
    # A BAR RETURN AT OR BELOW -100% WIPES THE ACCOUNT OUT; it does not
    # take equity negative. An unguarded cumprod does exactly that, and
    # then keeps compounding: a 1x short (signal -1.0, inside the
    # documented {-1, 0, 1}) through a +200% bar produced
    # [10000, 10000, 10000, -10000, -12500, -11250] -- equity getting MORE
    # negative on bars where the short profits, a max_drawdown of -2.283
    # (deeper than a total loss), and at 2x leverage through a -60% bar a
    # sharpe_ratio of +2.5923 on a dead account.
    #
    # Floored at zero and held there, which is what a broker does.
    # `run_portfolio_simulation` already models this; `run_strategy` did
    # not, and it is what run_custom_signal_backtest, run_backtest_compact,
    # run_signal_panel_backtest, run_strategy_matrix and every backtest_grid
    # run through.
    growth = (1 + strategy_returns).clip(lower=0.0)
    equity_curve = initial_capital * growth.cumprod()
    if bool((strategy_returns <= -1.0).any()):
        first = strategy_returns.index[strategy_returns <= -1.0][0]
        logger.warning(
            "[run_strategy] a bar return of %.4f at %s is a total loss; "
            "equity is floored at zero from there rather than compounding "
            "negative.",
            float(strategy_returns.loc[first]),
            first,
        )

    total_ret = cumulative_return(equity_curve)
    annual_vol = annualized_volatility(strategy_returns, ppy)
    sr, srt = _ratios_after_bar_zero(
        strategy_returns,
        risk_free_rate,
        ppy,
        financed=financed,
        benchmark=sharpe_benchmark,
    )
    mdd = max_drawdown(equity_curve)
    cal = calmar_ratio(equity_curve, ppy)
    final_eq = (
        float(equity_curve.iloc[-1]) if not equity_curve.empty else initial_capital
    )

    result = {
        "final_equity": round(final_eq, 2),
        "total_return": round(total_ret, 6),
        "annualized_volatility": round(annual_vol, 6),
        "sharpe_ratio": round(sr, 4),
        "sortino_ratio": round(srt, 4),
        "max_drawdown": round(mdd, 6),
        "calmar_ratio": round(cal, 4),
        "equity_curve": equity_curve,
        "warnings": warnings,
        # Already computed above for the returns; returned rather than
        # discarded (findings: 'computed at engine.py:604-605 and thrown
        # away').
        "turnover": round(float(pos_diff.abs().sum()), 6),
        "realized_cost_pct": round(float(transaction_costs.sum()), 6),
        "periods_per_year": ppy,
        "periods_per_year_source": ppy_source,
        "return_basis": return_basis,
    }

    trade_log = _build_trade_log(
        ref_prices,
        prices,
        executed,
        cost_per_unit,
        two_leg=fill_price != "close",
        equity_curve=equity_curve,
        held_leg=held_leg,
        returns_only=not include_trade_log,
    )
    result.update(_compute_trade_stats(trade_log))

    if include_trade_log:
        result["trade_log"] = trade_log

    logger.debug(
        "[run_strategy] Python  return=%.2f%%  sharpe=%.3f  trades=%d  maxdd=%.2f%%",
        result["total_return"] * 100,
        result["sharpe_ratio"],
        result["num_trades"],
        result["max_drawdown"] * 100,
    )
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Grid search — module-level worker (must be picklable for ProcessPoolExecutor)
# ──────────────────────────────────────────────────────────────────────────────


def _fused_crossover_metrics(
    price_data: pd.DataFrame,
    keys: List[str],
    combos: List[tuple],
    initial_capital: float,
    commission_pct: float,
    slippage_pct: float,
    ref_arr: Optional[np.ndarray],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    financing: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    per_bar: Optional[Dict[str, np.ndarray]] = None,
) -> Optional[np.ndarray]:
    """
    Fused path for two-moving-average crossover grids.

    Profiling a 300-combination x 5,000-bar SMA grid showed the batch kernel
    was solving the small half of the problem:

        python signal generation   121.4 ms   92.1%
        vstack into (combos,bars)    3.2 ms    2.4%
        native batch backtest        7.2 ms    5.4%

    and the grid computed 600 moving averages where only 35 UNIQUE periods
    existed -- every combination recomputing an average another combination
    had already produced.

    So this computes each unique SMA ONCE (through the same `sma` the
    strategy itself uses, so there is no second definition of the indicator
    to drift), hands the resulting (n_unique x n_bars) matrix to C++ with a
    (num_combos x 2) index pair per combination, and lets the kernel build
    each signal into one reusable buffer and backtest it immediately.

    Peak memory becomes O(n_unique * n_bars) instead of
    O(num_combos * n_bars): the 50,000-combination cap over 100,000 bars was
    a 40 GB signal matrix, and is now bounded by the number of distinct
    periods.

    Returns None when this grid is not a plain fast/slow crossover, in which
    case the caller falls back to the general path.
    """
    if sorted(keys) != ["fast_period", "slow_period"]:
        return None
    fast_i, slow_i = keys.index("fast_period"), keys.index("slow_period")

    periods = sorted(
        {int(c[fast_i]) for c in combos} | {int(c[slow_i]) for c in combos}
    )
    row_of = {p: i for i, p in enumerate(periods)}
    close = price_data["Close"]
    indicators = np.empty((len(periods), len(close)), dtype=np.float64)
    for period, row in row_of.items():
        indicators[row, :] = sma(close, period).to_numpy(dtype=np.float64)

    pair_idx = np.asarray(
        [[row_of[int(c[fast_i])], row_of[int(c[slow_i])]] for c in combos],
        dtype=np.int32,
    )
    return _cpp_core.batch_backtest_crossover(
        close.to_numpy(dtype=np.float64),
        indicators,
        pair_idx,
        initial_capital,
        commission_pct,
        slippage_pct,
        float(periods_per_year),
        ref_arr,
        risk_free_rate,
        cash_rate=financing[0],
        financing_rate=financing[1],
        borrow_fee_bps=financing[2],
        **_native_per_bar(per_bar),
    )


def _run_grid_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Worker function for backtest_grid. Must live at module level to be
    picklable by ProcessPoolExecutor on Windows (spawn start method).

    Only reached via ProcessPoolExecutor when `strategy` was a registry
    name (see backtest_grid) — a raw user callable is never sent through
    this path, since arbitrary callables (lambdas, closures) are frequently
    unpicklable across the spawn boundary.
    """
    df = job["price_data"]
    signal_fn = STRATEGY_REGISTRY[job["strategy"]]
    signals = signal_fn(df, **job["params"])

    result = run_strategy(
        df,
        signals,
        initial_capital=job["initial_capital"],
        commission_pct=job["commission_pct"],
        slippage_pct=job["slippage_pct"],
        fill_price=job.get("fill_price", "close"),
        # A grid that ranked on a zero-rate Sharpe while the single run it
        # is compared against used a real one would pick a different
        # winner, and nothing in either result would say why.
        risk_free_rate=job.get("risk_free_rate", 0.0),
        # Resolved once by backtest_grid for the whole grid, so every row is
        # annualized alike and the per-row run does not re-infer (or re-warn).
        periods_per_year=job.get("periods_per_year"),
        # Resolved once by backtest_grid, so every row is financed alike and
        # alike with the native batch path.
        cash_rate=job.get("cash_rate", 0.0),
        financing_rate=job.get("financing_rate", 0.0),
        borrow_fee_bps=job.get("borrow_fee_bps", 0.0),
        # A spec in place of the three (they are then None, None and 0.0).
        financing=job.get("financing"),
        asset=job.get("asset"),
    )
    result.pop("equity_curve", None)
    result.pop("trade_log", None)
    result.pop("periods_per_year", None)
    result.pop("periods_per_year_source", None)
    # One frame for the whole grid, so one basis: `_finish_grid` sets it on
    # every row of both paths alike, after the rows are built.
    result.pop("return_basis", None)
    result.update(job["params"])
    return result


def _checked_custom_signal(signals: Any, label: str, index: pd.Index) -> pd.Series:
    """Refuse a custom callable's signal outside [-1, 1] by name."""
    series = pd.Series(signals, copy=True)
    # A default RangeIndex carries positions when the price bars are
    # dated. Preserve explicit label mappings and integer price calendars.
    default_positions = (
        isinstance(signals, pd.Series)
        and isinstance(index, pd.DatetimeIndex)
        and isinstance(series.index, pd.RangeIndex)
        and series.index.equals(pd.RangeIndex(len(series)))
    )
    if default_positions or (
        not isinstance(signals, (pd.Series, Mapping))
        and pd.api.types.is_list_like(signals)
    ):
        # A plain vector has no dates. Its values belong to the bars that
        # the callback received, even when the native batch is unavailable.
        if len(series) != len(index):
            raise ValidationError(
                f"backtest_grid: custom strategy {label!r} returned "
                f"{len(series)} values for {len(index)} price bars. Return a "
                "Series indexed by date to use a shorter calendar."
            )
        series.index = index
    values = series.to_numpy(dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size and float(np.abs(finite).max()) > 1.0 + 1e-9:
        worst = float(finite[np.argmax(np.abs(finite))])
        raise ValidationError(
            f"backtest_grid: custom strategy {label!r} produced a signal of "
            f"{worst:+.4f}, outside [-1, 1]. run_strategy multiplies the lagged "
            "signal into the bar return, so a value of 2.0 is a 2x levered "
            "position and nothing in the result would say so. Scale the "
            "signal to [-1, 1], or run run_portfolio_simulation, which models "
            "leverage explicitly."
        )
    return series


def _run_signal_fn_job(
    price_data: pd.DataFrame,
    signals: pd.Series,
    params: Dict[str, Any],
    initial_capital: float,
    commission_pct: float,
    slippage_pct: float,
    fill_price: str = "close",
    risk_free_rate: float = 0.0,
    periods_per_year: Optional[int] = None,
    financing: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    spec: Optional[FinancingSpec] = None,
    asset: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Sequential-only counterpart to _run_grid_job for a user-supplied signal
    callable. Always runs in the calling process (never via
    ProcessPoolExecutor), so signal_fn need not be picklable.

    `risk_free_rate` reaches `run_strategy` here as it does in
    `_run_grid_job`; it used to be dropped on this path alone, so a
    callable strategy's grid Sharpe disagreed with its single run.
    """
    scalars: Dict[str, Any] = (
        {
            "cash_rate": financing[0],
            "financing_rate": financing[1],
            "borrow_fee_bps": financing[2],
        }
        if spec is None
        else {"financing": spec, "asset": asset}
    )
    result = run_strategy(
        price_data,
        signals,
        initial_capital=initial_capital,
        commission_pct=commission_pct,
        slippage_pct=slippage_pct,
        fill_price=fill_price,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
        **scalars,
    )
    result.pop("equity_curve", None)
    result.pop("trade_log", None)
    result.pop("periods_per_year", None)
    result.pop("periods_per_year_source", None)
    result.pop("return_basis", None)
    result.update(params)
    return result


def _distinct_in_order(values: List[Any]) -> List[Any]:
    """One entry per distinct value, first occurrence first.

    Hashable values go through a dict, which also collapses 10 and 10.0 --
    the same parameter to every strategy here. An unhashable value falls
    back to an equality scan.
    """
    try:
        return list(dict.fromkeys(values))
    except TypeError:
        kept: List[Any] = []
        for value in values:
            if not any(value is k or value == k for k in kept):
                kept.append(value)
        return kept


def _distinct_axes(
    param_grid: Dict[str, List],
) -> Tuple[Dict[str, List], Dict[str, int]]:
    """
    Each axis with its repeated values removed, and how many each lost.

    A grid is the product of its axes, so {"fast": [10, 10, 20], "slow":
    [50, 50]} ran six backtests for two distinct combinations, and the row
    count is what a caller hands deflated_sharpe_ratio as n_trials: tripled
    trials and a dispersion shrunk by identical rows nearly doubled the
    selection-bias benchmark a real result is judged against.
    """
    axes = {key: _distinct_in_order(list(values)) for key, values in param_grid.items()}
    dropped = {
        key: len(param_grid[key]) - len(axes[key])
        for key in axes
        if len(param_grid[key]) != len(axes[key])
    }
    return axes, dropped


def _finish_grid(
    df_out: pd.DataFrame,
    sort_by: str,
    ascending: bool,
    periods_per_year: int,
    ppy_source: str,
    ppy_warnings: List[str],
    dropped: Dict[str, int],
    return_basis: str,
) -> pd.DataFrame:
    """
    Rank the grid and stamp what the ranking and the run depended on.

    Shared by the native and the Python path, so the two cannot rank the
    same grid differently -- they did once, over a Sharpe of 0.0 against
    NaN. `attrs` carries: n_unrankable, n_combinations (distinct
    combinations run), duplicate_values_dropped, periods_per_year,
    periods_per_year_source, return_basis and warnings.

    Every row also carries `return_basis`, the frame's, so a grid row says
    what run_strategy's result says for the same arguments. It was dropped
    from each row because the native path builds no such column; it is the
    whole grid's, one frame, so it is set here for both paths alike.
    """
    df_out = df_out.assign(return_basis=return_basis)
    ranked = rank_rows(df_out, sort_by, ascending)
    warnings = list(ppy_warnings)
    if dropped:
        warnings.append(
            "param_grid repeated value(s) "
            + ", ".join(f"{k}: {n}" for k, n in dropped.items())
            + "; each distinct combination was run once, and n_combinations "
            "counts distinct combinations."
        )
    n_unrankable = int(ranked.attrs.get("n_unrankable", 0))
    if n_unrankable:
        note = unrankable_note(n_unrankable, len(ranked), sort_by, "combination")
        warnings.append(note)
        logger.warning("[backtest_grid] %s", note)
    ranked.attrs.update(
        {
            "n_unrankable": n_unrankable,
            "n_combinations": len(ranked),
            "duplicate_values_dropped": dict(dropped),
            "periods_per_year": periods_per_year,
            "periods_per_year_source": ppy_source,
            "return_basis": return_basis,
            "warnings": warnings,
        }
    )
    return ranked


def backtest_grid(
    price_data: pd.DataFrame,
    strategy: Union[str, Callable[..., pd.Series]],
    param_grid: Dict[str, List],
    initial_capital: float = 10_000.0,
    commission_pct: float = 0.001,
    slippage_pct: float = 0.0005,
    sort_by: str = "sharpe_ratio",
    ascending: bool = False,
    n_workers: Optional[int] = None,
    fill_price: str = "close",
    risk_free_rate: float = 0.0,
    periods_per_year: Optional[int] = None,
    interval: Optional[str] = None,
    cash_rate: Optional[float] = None,
    financing_rate: Optional[float] = None,
    borrow_fee_bps: float = 0.0,
    financing: Optional[Any] = None,
    asset: Optional[str] = None,
) -> pd.DataFrame:
    """
    Run a backtest across every parameter combination in param_grid in parallel.

    Args:
        price_data:     OHLCV DataFrame (from provider.get_ohlcv).
        strategy:       Either one of the built-in registry names
                        ('sma_crossover', 'rsi_mean_reversion', 'macd_crossover',
                        'bollinger_reversion', 'donchian_breakout',
                        'momentum_timeseries', 'vwap_reversion', 'adx_trend'
                        — see backtest.strategies.STRATEGY_REGISTRY), or your
                        own signal-generating callable with signature
                        `(price_data: pd.DataFrame, **params)
                        -> pd.Series` (values in {-1, 0, 1}). A custom callable
                        gets the C++ batch-kernel speedup when `_sqt_core`
                        is built and its signal dates match the price dates
                        in order. Other calendars use run_strategy's label
                        alignment for each combination. Plain vectors need
                        one position per price bar in the same order.
        param_grid:     Dict mapping parameter name → list of values.
                        e.g. {'fast_period': [5, 10, 20], 'slow_period': [30, 50]}
                        A value repeated on an axis is run once (10 and 10.0
                        are the same value), so the row count is the number
                        of distinct combinations.
        initial_capital: Starting capital for every backtest.
        commission_pct: Commission per trade side (fraction).
        slippage_pct:   Slippage per trade side (fraction).
        sort_by:        Output column to rank results by (default: 'sharpe_ratio').
                        Only rows whose value is finite AND that traded are
                        ranked; the rest (a combination that never traded,
                        or a ratio over an empty denominator) follow every
                        ranked row in grid order, and their count is
                        `attrs["n_unrankable"]`.
        ascending:      Sort direction (default: False = best first).
        n_workers:      Worker processes for the PYTHON grid loop, defaulting
                        to the CPUs available to this process, bounded by
                        the number of jobs. Pass 1 to run sequentially.
                        HAS NO EFFECT ON A NORMAL INSTALL. The C++ batch path
                        below runs the whole sweep in one call with no
                        subprocessing, and `_sqt_core` is built by
                        `pip install`, so the pool is reached only where the
                        extension is absent or failed. Measured: zero pools
                        created at any setting with the extension present,
                        and a real pool without it.
                        Also forced to 1 for a custom callable when the
                        extension is not built — arbitrary callables
                        (lambdas, closures) are frequently unpicklable across
                        the ProcessPoolExecutor spawn boundary.
        fill_price:     "close" (default), "next_open", or "hl2_exploratory" — see
                        run_strategy. All three take the C++ batch path: it
                        passes the Open or HL2 reference array alongside the
                        closes. The note that used to sit here, that the
                        latter two "force the Python path" because "the C++
                        batch kernel only knows Close prices", was left
                        behind by the change that added `grid_ref_arr`.
        periods_per_year, interval: resolved once for the whole grid, as
                        run_strategy resolves them (explicit, then the
                        interval, then the bar spacing, then 252 with a
                        warning), and applied to every path.
        cash_rate, financing_rate, borrow_fee_bps: what idle cash earns and
                        leverage and shorts cost -- see run_strategy. The
                        two rates default to risk_free_rate, and every path
                        (fused, batch and Python) is financed alike, so a
                        grid row is the single run with the same arguments.
        financing, asset: the full terms in place of those three, and the
                        instrument whose borrow rate they name -- see
                        run_strategy. Every path reads the same per-bar
                        arrays, and the Sharpe each row ranks on subtracts
                        the spec's benchmark.

    Returns:
        pd.DataFrame with one row per distinct parameter combination, ranked
        by sort_by. Columns include all metric keys plus the parameter
        names and `return_basis` (the frame's, the same on every row, as
        run_strategy reports it). A row that never traded has NaN
        win_rate, profit_factor and avg_trade_return_pct, as run_strategy
        does, and is ranked after every row that traded. `attrs` carries
        n_unrankable, n_combinations, duplicate_values_dropped,
        periods_per_year, periods_per_year_source, return_basis and
        warnings.

    Raises:
        ValidationError: price_data's index is unsorted or duplicated, or a
            cost, the capital, the rate or periods_per_year is out of range.

    Example (built-in strategy)::

        df = provider.get_ohlcv("AAPL", "2020-01-01", "2024-01-01")
        results = backtest_grid(
            df,
            strategy="sma_crossover",
            param_grid={"fast_period": [5, 10, 20], "slow_period": [30, 50, 100]},
        )
        print(results[["fast_period", "slow_period", "sharpe_ratio", "total_return"]].head())

    Example (your own signal, still grid-searched and C++-accelerated)::

        def my_signal(price_data: pd.DataFrame, threshold: float) -> pd.Series:
            # any proprietary alpha logic — the grid searcher doesn't care
            edge = my_model.score(price_data)
            return (edge > threshold).astype(int)

        results = backtest_grid(
            df,
            strategy=my_signal,
            param_grid={"threshold": [0.1, 0.2, 0.3]},
        )
    """
    if fill_price not in _VALID_FILL_PRICES:
        raise ValidationError(
            f"fill_price must be one of {_VALID_FILL_PRICES}, got {fill_price!r}"
        )
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValidationError(
            f"initial_capital must be positive and finite, got {initial_capital!r}"
        )
    for name, value in (
        ("commission_pct", commission_pct),
        ("slippage_pct", slippage_pct),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValidationError(
                f"{name} must be non-negative and finite, got {value!r}"
            )
    require_finite_scalar(risk_free_rate, "risk_free_rate", "backtest_grid")
    _require_fill_columns(price_data, fill_price)
    spec = _spec_or_none(
        financing,
        "backtest_grid",
        risk_free_rate,
        cash_rate,
        financing_rate,
        borrow_fee_bps,
    )
    scalar_financing = _strategy_financing(
        risk_free_rate, cash_rate, financing_rate, borrow_fee_bps, "backtest_grid"
    )
    # Before either path, and before the bars are read for anything: the
    # native path used to backtest a reversed frame (signals computed on the
    # reversed series) and a duplicated bar without a word, where run_strategy
    # raised on the same input.
    require_sorted_unique_index(price_data.index, "price_data", "backtest_grid")
    ppy, ppy_source, ppy_warnings = resolve_periods_per_year(
        price_data.index,
        periods_per_year=periods_per_year,
        interval=interval,
        where="backtest_grid",
    )
    # The spec's per-bar fractions on the grid's bars, once for every row;
    # each combination's signal is checked for an unpriced short as it is
    # built (run_strategy checks its own on the Python path).
    grid_per_bar = (
        _spec_per_bar(spec, price_data.index, asset, None, "backtest_grid")
        if spec is not None
        else None
    )
    grid_benchmark_sign = (
        float(np.mean(grid_per_bar["benchmark"][1:]))
        if grid_per_bar is not None and len(price_data.index) > 1
        else risk_free_rate
    )

    is_custom = callable(strategy)
    if is_custom:
        raw_signal_fn: Callable[..., pd.Series] = strategy  # type: ignore[assignment]
        strategy_label = getattr(strategy, "__name__", "custom_strategy")

        # A registry strategy emits {-1, 0, 1} by construction. A caller's
        # callable emits whatever it emits, and a value of 2.0 ran a levered
        # book through every combination with nothing saying so. Checked
        # at the one point every path -- fused, batch and sequential --
        # reads the callable.
        def signal_fn(price_data_, **params):
            return _checked_custom_signal(
                raw_signal_fn(price_data_, **params), strategy_label, price_data_.index
            )

    else:
        if strategy not in STRATEGY_REGISTRY:
            raise ValueError(
                f"Unknown strategy '{strategy}'. "
                f"Available: {list(STRATEGY_REGISTRY)}"
            )
        signal_fn = STRATEGY_REGISTRY[strategy]
        strategy_label = strategy

    # Build every DISTINCT parameter combination -- see _distinct_axes.
    axes, dropped = _distinct_axes(param_grid)
    builtin = not is_custom and signal_fn is _BUILTIN_STRATEGIES.get(strategy_label)
    if builtin and dropped:
        # Equality alone can hide invalid values, e.g. [1, True] becomes
        # [1]. Check the original values on axes that lost an entry.
        for name in dropped:
            for value in param_grid[name]:
                resolve_strategy_params(
                    strategy_label, {name: value}, check_relations=False
                )
    keys = list(axes.keys())
    combos = list(product(*[axes[k] for k in keys]))

    t0 = time.perf_counter()

    # The batch kernel consumes a positional matrix. A custom signal may
    # arrive in reverse order or on a smaller calendar, in which case the
    # label alignment in run_strategy must happen before computing returns.
    # Keep the callback results for that path instead of calling it twice.
    use_batch = HAS_CPP and _cpp_core is not None
    custom_rows = None
    if use_batch and is_custom:
        custom_rows = [signal_fn(price_data, **dict(zip(keys, c))) for c in combos]
        use_batch = all(row.index.equals(price_data.index) for row in custom_rows)

    # ── C++ batch path ────────────────────────────────────────────────────────
    # Generate all signal arrays in Python, then ship the entire batch to C++
    # in a single call — no subprocess overhead, no per-combo boundary crossing.
    # NOT scoped to fill_price="close": `grid_ref_arr` below carries the Open
    # or HL2 series for the other two, so every fill price takes this path.
    if use_batch:
        # Checked before the try/except below -- that except catches
        # Exception broadly (to fall back to the Python grid loop on any
        # C++ failure), which would otherwise silently swallow a
        # ValidationError and mask bad input behind a confusing fallback
        # instead of rejecting it.
        close_series = price_data["Close"]
        prices_arr = close_series.to_numpy(dtype=np.float64)
        # STRICTLY POSITIVE, matching run_strategy. This path had only the
        # finiteness check, so the positive-price contract added for the
        # single-call path did not cover the grid: a Close of -5.0 ran through
        # an entire parameter sweep and returned a full results table, because
        # -5.0 is perfectly finite. Found by auditing the fixes themselves for
        # parallel paths rather than by a new symptom.
        _require_positive_prices(
            close_series, "Close", "batch_run_strategy", prices_arr
        )
        for name in _FILL_COLUMNS[fill_price][1:]:
            _require_positive_prices(price_data[name], name, "batch_run_strategy")
        try:
            # Reference (fill) prices, resolved BEFORE either branch below
            # uses them. They were originally computed just above the batch
            # call, which put them AFTER the fused branch that reads them --
            # a NameError that the broad `except Exception` below caught and
            # turned into a silent fallback to the Python grid loop. The
            # fused path simply never ran, and nothing said so.
            grid_ref_arr = None
            if fill_price == "next_open":
                grid_ref_arr = price_data["Open"].to_numpy(dtype=np.float64)
            elif fill_price == "hl2_exploratory":
                grid_ref_arr = _hl2_prices(price_data["High"], price_data["Low"])

            logger.debug(
                "[backtest_grid] strategy=%s  combos=%d  path=C++  sort_by=%s",
                strategy_label,
                len(combos),
                sort_by,
            )

            # Fused path first: for a plain fast/slow crossover grid this
            # skips signal generation and the (num_combos x n_bars) matrix
            # entirely -- see _fused_crossover_metrics for the profile that
            # motivated it.
            metrics_arr = None
            grid_rows = getattr(signal_fn, "grid_signal_rows", None)
            if not builtin and grid_rows is _BUILTIN_GRID_ROWS.get(strategy_label):
                # A wrapped registry entry can still carry the original
                # strategy's row builder even when its signals differ.
                grid_rows = None
            if (
                builtin
                and strategy_label == "sma_crossover"
                and grid_rows is _BUILTIN_GRID_ROWS[strategy_label]
                and sorted(keys) == ["fast_period", "slow_period"]
            ):
                # The fused kernel skips the registry wrapper. Validate
                # each distinct period before int() could truncate it.
                for name, values in axes.items():
                    for value in values:
                        resolve_strategy_params(
                            strategy_label, {name: value}, check_relations=False
                        )
                metrics_arr = _fused_crossover_metrics(
                    price_data,
                    keys,
                    combos,
                    initial_capital,
                    commission_pct,
                    slippage_pct,
                    grid_ref_arr,
                    risk_free_rate,
                    ppy,
                    scalar_financing,
                    per_bar=grid_per_bar,
                )

            if metrics_arr is None:
                param_dicts = (
                    [dict(zip(keys, combo)) for combo in combos]
                    if custom_rows is None
                    else []
                )
                # A registry strategy builds its rows with each indicator
                # computed once per distinct value (the same rows the
                # per-combination call gives); anything else is called per
                # combination.
                if (
                    grid_rows is not None
                    and grid_rows is _BUILTIN_GRID_ROWS.get(strategy_label)
                    and param_dicts
                ):
                    signals_mat = grid_rows._matrix(price_data, param_dicts)
                else:
                    if custom_rows is not None:
                        sig_rows = [
                            row.to_numpy(dtype=np.float64) for row in custom_rows
                        ]
                    elif grid_rows is not None:
                        sig_rows = grid_rows(price_data, param_dicts)
                    else:
                        sig_rows = [
                            signal_fn(price_data, **params).to_numpy(dtype=np.float64)
                            for params in param_dicts
                        ]
                    signals_mat = np.ascontiguousarray(
                        np.vstack(sig_rows), dtype=np.float64
                    )
                require_finite_array(signals_mat, "signals", "batch_run_strategy")
                if spec is not None:
                    for row in signals_mat:
                        _refuse_unpriced_short(spec, asset, row, "backtest_grid")

                # win_rate/profit_factor/num_trades/avg_trade_return_pct here come
                # straight from the native kernel's own trade-log logic, same as
                # run_strategy's single-call C++ path above -- unlike that path,
                # nothing overwrites them per-combo here (rebuilding a Python-side
                # trade log for every parameter combination in the grid would
                # defeat the point of the batch C++ path's speed). This used to
                # be a real gap (native entry price one bar off, no commission/
                # slippage in trade returns), but backtest.cpp's run_strategy
                # (which batch_run_strategy calls per test) now uses the same
                # fill-aware, cost-aware accounting as _build_trade_log directly,
                # so these native stats should already agree with the Python
                # recomputation without an override -- see
                # tests/test_backtest.py's TestNativeTradeStatsCorrectness for
                # the gated equivalence check.
                # A flat (num_tests, 11) NumPy array instead of a Python list of
                # dicts -- for a large grid (thousands of combos), building that
                # many Python dict objects just to immediately feed them into
                # pd.DataFrame(rows) was itself real, avoidable overhead. Column
                # order is a fixed contract with bindings.cpp -- see
                # _BATCH_METRIC_COLUMNS above.
                metrics_arr = _cpp_core.batch_run_strategy(
                    prices_arr,
                    signals_mat,
                    initial_capital,
                    commission_pct,
                    slippage_pct,
                    float(ppy),
                    grid_ref_arr,
                    risk_free_rate,
                    cash_rate=scalar_financing[0],
                    financing_rate=scalar_financing[1],
                    borrow_fee_bps=scalar_financing[2],
                    **_native_per_bar(grid_per_bar),
                )
            # Each metric column is finished as an array and the frame is
            # built once; Series.round is ndarray.round on the same values.
            metrics_arr = np.asarray(metrics_arr, dtype=np.float64)
            metrics = {
                name: metrics_arr[:, j] for j, name in enumerate(_BATCH_METRIC_COLUMNS)
            }
            metrics["num_trades"] = metrics["num_trades"].astype(int)
            # The same boundary rule run_strategy's native branch applies.
            (
                metrics["sortino_ratio"],
                metrics["calmar_ratio"],
                metrics["profit_factor"],
            ) = _undefined_ratios_as_nan(
                metrics["sortino_ratio"],
                metrics["calmar_ratio"],
                metrics["profit_factor"],
                metrics["total_return"],
                metrics["annualized_volatility"],
                metrics["num_trades"],
                grid_benchmark_sign,
                win_rate=metrics["win_rate"],
            )
            for name, digits in _BATCH_METRIC_DIGITS.items():
                metrics[name] = metrics[name].round(digits)

            params_df = pd.DataFrame(combos, columns=keys)
            df_out = pd.concat(
                [pd.DataFrame(metrics), params_df.reset_index(drop=True)], axis=1
            )
            df_out = _finish_grid(
                df_out,
                sort_by,
                ascending,
                ppy,
                ppy_source,
                ppy_warnings,
                dropped,
                return_basis_of(price_data),
            )

            elapsed_ms = (time.perf_counter() - t0) * 1000
            if not df_out.empty and sort_by in df_out.columns:
                best = df_out.iloc[0]
                best_params = {k: best[k] for k in keys if k in best}
                logger.debug(
                    "[backtest_grid] ✓ %.0fms (C++)  best %s=%.4f  params=%s",
                    elapsed_ms,
                    sort_by,
                    best[sort_by],
                    best_params,
                )
            else:
                logger.debug(
                    "[backtest_grid] ✓ %.0fms (C++)  %d results",
                    elapsed_ms,
                    len(df_out),
                )
            return df_out

        except ValidationError:
            # Bad input (e.g. NaN/Inf in a generated signal array) is a
            # real problem to surface, not something to silently retry
            # via the Python fallback below.
            raise
        except Exception as exc:
            logger.warning(
                "[backtest_grid] C++ batch path failed (%s) — falling back to Python",
                exc,
            )

    # ── Python fallback ───────────────────────────────────────────────────────
    if is_custom:
        # A callable may be unpicklable. Also keep its results in this process
        # when different calendars require individual alignment.
        if n_workers is not None and n_workers != 1:
            logger.debug(
                "[backtest_grid] custom strategy outside native batch — "
                "forcing sequential execution (n_workers=%s ignored)",
                n_workers,
            )
        logger.debug(
            "[backtest_grid] strategy=%s  combos=%d  workers=1 (forced)  path=Python  sort_by=%s",
            strategy_label,
            len(combos),
            sort_by,
        )
        results = [
            _run_signal_fn_job(
                price_data,
                (
                    custom_rows[i]
                    if custom_rows is not None
                    else signal_fn(price_data, **params)
                ),
                params,
                initial_capital,
                commission_pct,
                slippage_pct,
                fill_price=fill_price,
                risk_free_rate=risk_free_rate,
                periods_per_year=ppy,
                financing=scalar_financing,
                spec=spec,
                asset=asset,
            )
            for i, params in enumerate(dict(zip(keys, c)) for c in combos)
        ]
    else:
        # Under a spec the three scalars stay at their defaults, so the
        # single run each job makes takes the spec alone.
        job_financing: Dict[str, Any] = (
            {
                "cash_rate": scalar_financing[0],
                "financing_rate": scalar_financing[1],
                "borrow_fee_bps": scalar_financing[2],
            }
            if spec is None
            else {
                "cash_rate": None,
                "financing_rate": None,
                "borrow_fee_bps": 0.0,
                "financing": spec,
                "asset": asset,
            }
        )
        jobs = [
            {
                "price_data": price_data,
                "strategy": strategy,
                "params": dict(zip(keys, combo)),
                "initial_capital": initial_capital,
                "commission_pct": commission_pct,
                "slippage_pct": slippage_pct,
                "fill_price": fill_price,
                "risk_free_rate": risk_free_rate,
                "periods_per_year": ppy,
                **job_financing,
            }
            for combo in combos
        ]
        if not builtin or len(jobs) <= 1:
            # A spawned worker imports the original registry. Only the
            # current process knows about run-time strategy replacements.
            workers = 1
        elif n_workers is not None:
            workers = n_workers
        else:
            workers = min(len(jobs), available_cpus())
            if sys.platform == "win32":
                # Supplying a count bypasses ProcessPoolExecutor's default
                # Windows cap on the number of wait handles it can manage.
                from concurrent.futures import process

                workers = min(
                    workers, getattr(process, "_MAX_WINDOWS_WORKERS", workers)
                )
        logger.debug(
            "[backtest_grid] strategy=%s  combos=%d  workers=%d  path=Python  sort_by=%s",
            strategy_label,
            len(jobs),
            workers,
            sort_by,
        )

        if workers == 1:
            results = [_run_grid_job(job) for job in jobs]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_run_grid_job, jobs))

    df_out = _finish_grid(
        pd.DataFrame(results),
        sort_by,
        ascending,
        ppy,
        ppy_source,
        ppy_warnings,
        dropped,
        return_basis_of(price_data),
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    if not df_out.empty and sort_by in df_out.columns:
        best = df_out.iloc[0]
        best_params = {k: best[k] for k in keys if k in best}
        logger.debug(
            "[backtest_grid] ✓ %.0fms (Python)  best %s=%.4f  params=%s",
            elapsed_ms,
            sort_by,
            best[sort_by],
            best_params,
        )
    else:
        logger.debug(
            "[backtest_grid] ✓ %.0fms (Python)  %d results", elapsed_ms, len(df_out)
        )

    return df_out
