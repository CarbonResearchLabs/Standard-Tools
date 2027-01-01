"""
Two-leg pair-trade backtest: reuses run_portfolio_simulation
(backtest/portfolio_engine.py) so both legs enter and exit on the same
rebalance event, share one cash account, and get synchronized costs — a
pair trade is just a 2-asset portfolio with a dollar-neutral weight vector
at each transition, not a new state machine or execution engine.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from standard_quant_tools.analysis.cointegration import compute_spread, spread_zscore
from standard_quant_tools.backtest.costs import DEFAULT_DAY_COUNT
from standard_quant_tools.backtest.portfolio_engine import run_portfolio_simulation
from standard_quant_tools.error import ValidationError

logger = logging.getLogger(__name__)


def _execution_prices_for_weights(
    frame: pd.DataFrame,
    close: pd.Series,
    positions: np.ndarray,
    fill_price: str,
) -> np.ndarray:
    """Gather only transition prices, using the shared calendar for next-open."""
    dates = close.index
    if fill_price == "next_open":
        # The last trigger is invalid. Keep a placeholder close there so the
        # portfolio engine can issue its normal missing-fill diagnostic.
        valid = positions + 1 < len(dates)
        result = close.to_numpy(dtype=float)[positions]
        if valid.any():
            if "Open" not in frame:
                raise ValidationError("next_open pair sizing requires Open prices.")
            result[valid] = (
                frame["Open"]
                .loc[dates.take(positions[valid] + 1)]
                .to_numpy(dtype=float)
            )
        return result
    if fill_price == "hl2_exploratory":
        if "High" not in frame or "Low" not in frame:
            raise ValidationError(
                "hl2_exploratory pair sizing requires High and Low prices."
            )
        selected = dates.take(positions)
        high = frame["High"].loc[selected].to_numpy(dtype=float)
        low = frame["Low"].loc[selected].to_numpy(dtype=float)
        return (high + low) / 2.0
    return close.to_numpy(dtype=float)[positions]


def _spread_state(z: pd.Series, entry_z: float, exit_z: float) -> pd.Series:
    """
    Stateful entry/exit machine on the z-scored spread: +1 = long the
    spread (long symbol_a, short symbol_b), entered when z crosses at or
    below -entry_z, held until z crosses back at or above -exit_z; -1 =
    short the spread (mirror condition); 0 = flat. NaN z-scores (e.g. before
    a rolling window fills) hold the previous state rather than forcing
    flat — the same "hold until exit condition" pattern the mean-reversion
    signal generators in strategies.py use.
    """
    values = []
    state = 0.0
    for zi in z.to_numpy(dtype=float):
        if zi != zi:  # NaN holds the last position.
            values.append(state)
            continue
        if state == 0.0:
            if zi <= -entry_z:
                state = 1.0
            elif zi >= entry_z:
                state = -1.0
        elif state == 1.0 and zi >= -exit_z:
            state = 0.0
        elif state == -1.0 and zi <= exit_z:
            state = 0.0
        values.append(state)
    return pd.Series(values, index=z.index, dtype=float)


def run_pair_backtest(
    price_data: Dict[str, pd.DataFrame],
    symbol_a: str,
    symbol_b: str,
    hedge_ratio: float,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    zscore_window: Optional[int] = 30,
    initial_capital: float = 10_000.0,
    commission_pct: float = 0.001,
    slippage_pct: float = 0.0005,
    gross_leverage: float = 1.0,
    fill_price: str = "next_open",
    borrow_fee_bps: float = 0.0,
    margin_interest_rate: float = 0.0,
    cash_rate: float = 0.0,
    short_proceeds: str = "net_cash",
    short_rebate_rate: float = 0.0,
    day_count: str = DEFAULT_DAY_COUNT,
    financing: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Backtest a cointegrated pair as one synchronized two-leg trade: long the
    spread (long symbol_a, short symbol_b) when the z-scored spread falls to
    or below -entry_z, short the spread on the mirror condition, exit to
    flat once the z-score reverts inside exit_z. Both legs enter/exit on the
    same rebalance event by construction — they're two columns of one
    target_weights row passed to run_portfolio_simulation, so there is no
    separate per-leg state machine that could fall out of sync.

    Args:
        price_data: {symbol_a: OHLCV df, symbol_b: OHLCV df}, each with a
            'Close' column. Aligned to the intersection of both indices
            before computing the spread, so every date used for a rebalance
            is guaranteed valid for run_portfolio_simulation.
        hedge_ratio: spread = Close_a - hedge_ratio * Close_b (same
            convention as analysis/cointegration.py's compute_spread — the
            hedge_ratio from cointegration_test's Engle-Granger regression
            is the typical source).
        entry_z, exit_z: z-score thresholds — see _spread_state.
        zscore_window: rolling window for spread_zscore; defaults to 30 so
            every signal only uses spread history available up to that bar.
            Passing None reverts to spread_zscore's full-sample static
            z-score, which computes mean/std over the ENTIRE series
            (including bars after the signal date) — this leaks future
            spread statistics into historical signals and will produce an
            optimistically-biased backtest. Only pass None for exploratory
            analysis, never to evaluate real strategy performance.
        gross_leverage: sum(|weight|) while in a position, split between the
            two legs so the *share* ratio matches hedge_ratio (1 share of
            symbol_a per hedge_ratio shares of symbol_b — the same
            convention compute_spread uses), not a dollar ratio. Converting
            a share ratio to dollar weights requires the price the trade
            will actually EXECUTE at (Close on the trigger date itself for
            fill_price="close"; the FOLLOWING bar's Open for the default
            "next_open" — sizing off the trigger date's Close and then
            executing a bar later would silently break the share ratio
            unless both legs happened to gap overnight by the same
            percentage): weight_a = gross_leverage * exec_price_a /
            (exec_price_a + |hedge_ratio| * exec_price_b), weight_b =
            sign(hedge_ratio) * gross_leverage * |hedge_ratio| *
            exec_price_b / (exec_price_a + |hedge_ratio| * exec_price_b)
            (sign also flips with the position direction). This is only
            dollar-neutral when |hedge_ratio| * exec_price_b ~= exec_price_a;
            recomputed at every transition since the two legs' prices drift
            apart over time.
        initial_capital, commission_pct, slippage_pct: passed through to
            run_portfolio_simulation.
        borrow_fee_bps, margin_interest_rate, cash_rate, short_proceeds,
            short_rebate_rate, day_count: the financing terms, passed through
            to run_portfolio_simulation. A pair is always short one leg, so
            borrow_fee_bps is what its short pays -- the simulation's own
            warning when it is 0 named this argument while this function
            could not take it. cash_rate is what the account's cash earns:
            a dollar-neutral pair holds its equity plus the short leg's
            proceeds in cash.
        financing: the full terms instead of those six -- a
            `backtest.financing.FinancingSpec` (or its input model, or a
            mapping of its fields), passed to run_portfolio_simulation. Long
            the spread shorts symbol_b and short the spread shorts symbol_a;
            whichever leg is held short pays its own entry in the spec's
            borrow_bps, or its default_borrow_bps, and a short leg with
            neither is refused by name.
        fill_price: passed through to run_portfolio_simulation; defaults to
            "next_open" (not "close") because the z-score signal used to
            decide a transition is itself computed from that same bar's
            Close — executing at that bar's own Close would be look-ahead
            (trading at the exact price the signal was computed from).
            Pass "close" only for explicit same-bar/exploratory analysis.

    Returns:
        run_portfolio_simulation's result dict, plus: hedge_ratio,
        entry_spread (spread value at the most recent entry, None if the
        spread never crossed either entry threshold), current_spread (last
        spread value), n_round_trips (completed entry -> exit cycles),
        state (pd.Series — the daily long/short/flat spread position).

    Raises:
        ValidationError: missing symbol in price_data, or the spread never
        crosses entry_z (nothing to backtest).
    """
    missing = [s for s in (symbol_a, symbol_b) if s not in price_data]
    if missing:
        raise ValidationError(f"price_data is missing OHLCV for: {missing}")

    if symbol_a == symbol_b:
        raise ValidationError("A pair needs two distinct symbols.")
    for symbol in (symbol_a, symbol_b):
        frame = price_data[symbol]
        if frame.index.has_duplicates or frame.columns.has_duplicates:
            raise ValidationError(
                f"price_data[{symbol!r}] has duplicate dates or columns."
            )
        if "Close" not in frame:
            raise ValidationError(f"price_data[{symbol!r}] needs Close prices.")
    common_idx = (
        price_data[symbol_a]
        .index.intersection(price_data[symbol_b].index)
        .sort_values()
    )
    if common_idx.empty:
        raise ValidationError("Pair legs have no common trading dates.")
    close_a = price_data[symbol_a]["Close"].loc[common_idx]
    close_b = price_data[symbol_b]["Close"].loc[common_idx]

    spread = compute_spread(close_a, close_b, hedge_ratio=hedge_ratio)
    z = spread_zscore(spread, window=zscore_window)
    state = _spread_state(z, entry_z=entry_z, exit_z=exit_z)

    values = state.to_numpy(dtype=float)
    positions = np.flatnonzero(np.diff(values, prepend=0.0))
    transition_dates = state.index.take(positions)
    sides = values[positions]

    if len(transition_dates) == 0:
        raise ValidationError(
            "spread z-score never crossed entry_z — no trade to backtest "
            f"(entry_z={entry_z}, z range=[{float(z.min()):.2f}, {float(z.max()):.2f}])"
        )

    # hedge_ratio is a SHARE ratio (1 share of A per hedge_ratio shares of
    # B), not a dollar-weight ratio — converting to dollar weights requires
    # the price the trade will ACTUALLY execute at (see
    # _execution_prices_for_weights), recomputed at every transition since
    # Close_a/Close_b (and Open_a/Open_b) drift apart over time (a static
    # split, as if computed once from a single date's prices, would
    # silently size the hedge leg wrong as soon as prices move).
    sign_hedge = 1.0 if hedge_ratio >= 0 else -1.0
    abs_hedge = abs(hedge_ratio)
    price_a = _execution_prices_for_weights(
        price_data[symbol_a], close_a, positions, fill_price
    )
    price_b = _execution_prices_for_weights(
        price_data[symbol_b], close_b, positions, fill_price
    )
    denom = price_a + abs_hedge * price_b
    with np.errstate(invalid="ignore", divide="ignore"):
        weight_a_vals = sides * (gross_leverage * price_a / denom)
        weight_b_vals = -sides * (
            sign_hedge * gross_leverage * abs_hedge * price_b / denom
        )

    # A large |hedge_ratio| (or gross_leverage > 1) can put one leg's own
    # weight above run_portfolio_simulation's default max_position_pct=1.0,
    # which would reject an otherwise-valid gross_leverage. Derive the bound
    # from the actual largest realized leg weight instead of hardcoding 1.0.
    max_leg_weight = float(
        max(np.abs(weight_a_vals).max(), np.abs(weight_b_vals).max())
    )

    target_weights = pd.DataFrame(
        {symbol_a: weight_a_vals, symbol_b: weight_b_vals},
        index=transition_dates,
    )

    result = run_portfolio_simulation(
        price_data,
        target_weights,
        initial_capital=initial_capital,
        commission_pct=commission_pct,
        slippage_pct=slippage_pct,
        max_gross_leverage=gross_leverage + 1e-6,
        max_position_pct=max_leg_weight + 1e-6,
        fill_price=fill_price,
        borrow_fee_bps=borrow_fee_bps,
        margin_interest_rate=margin_interest_rate,
        cash_rate=cash_rate,
        short_proceeds=short_proceeds,
        short_rebate_rate=short_rebate_rate,
        day_count=day_count,
        financing=financing,
    )

    entries = positions[sides != 0.0]
    n_round_trips = len(positions) - len(entries)
    entry_spread = float(spread.iloc[entries[-1]]) if len(entries) else None

    logger.debug(
        "[pair_backtest] %s/%s  hedge_ratio=%.4f  transitions=%d  round_trips=%d  final_equity=%.2f",
        symbol_a,
        symbol_b,
        hedge_ratio,
        len(transition_dates),
        n_round_trips,
        result["final_equity"],
    )

    result["hedge_ratio"] = hedge_ratio
    result["entry_spread"] = entry_spread
    result["current_spread"] = float(spread.iloc[-1])
    result["n_round_trips"] = n_round_trips
    result["state"] = state
    return result
