"""Scenario, P&L and signed gamma views of fixed European option positions.

Quantities are signed contracts and every leg supplies its own multiplier.
Stock units are signed shares. All currency amounts must share one currency.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import product
from numbers import Integral, Real
from typing import Any

import numpy as np

from standard_quant_tools.error import ValidationError

from . import option_book, options_batch

__all__ = ["attribute_option_pnl", "find_gamma_crossings", "stress_option_book"]

MAX_SCENARIOS = 256
MAX_GRID = 1001
_MAX_CELLS = 2_100_000
_Lines = Sequence[Mapping[str, Any]]
_Map = Mapping[str, float]
_MARK_WARNING = (
    "European BSM, fixed positions, constant continuous rates and yields. "
    "Price changes omit financing, dividend cash flows and early exercise."
)


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(f"{field} must be a finite number.")
    try:
        out = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValidationError(f"{field} must be a finite number.") from exc
    if not math.isfinite(out):
        raise ValidationError(f"{field} must be a finite number.")
    return out


_sum = option_book._fsum


def _checked_map(values: _Map | None, field: str) -> dict[str, float]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise ValidationError(f"{field} must map each underlying to a number.")
    result = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key or key != key.strip():
            raise ValidationError(
                f"{field} needs nonempty underlying names without outer spaces."
            )
        result[key] = _finite(value, f"{field}[{key!r}]")
    return result


def _spot_map(values: _Map, field: str) -> dict[str, float]:
    result = _checked_map(values, field)
    if not result or any(
        not 0 < value <= option_book._MAX_PRICE for value in result.values()
    ):
        raise ValidationError(f"{field} requires positive spots up to 1e12.")
    return result


def _vector(values, field: str, *, size: int | None = None) -> np.ndarray:
    if (
        not isinstance(values, (Sequence, np.ndarray))
        or isinstance(values, (str, bytes))
        or (isinstance(values, np.ndarray) and values.ndim != 1)
        or not len(values)
    ):
        raise ValidationError(f"{field} must be a nonempty list.")
    if size is not None and len(values) != size:
        raise ValidationError(
            f"{field} needs one value per option in input order ({size})."
        )
    if size is None and len(values) > MAX_SCENARIOS:
        raise ValidationError(
            f"{field} exceeds the limit of {MAX_SCENARIOS} scenarios."
        )
    result = np.array([_finite(x, field) for x in values])
    if size is None and np.unique(result).size != result.size:
        raise ValidationError(f"{field} must not repeat grid entries.")
    return result


class _Book:
    """One parsed set of aligned arrays for repricing, attribution and hedging."""

    def __init__(
        self,
        options,
        spots,
        rates,
        dividend_yields,
        valuation_date,
        underlying_units=None,
    ):
        if (
            not isinstance(options, Sequence)
            or isinstance(options, (str, bytes))
            or not options
        ):
            raise ValidationError(
                "options must contain at least one signed option position."
            )
        self.spots = _spot_map(spots, "spots")
        self.hedges = _checked_map(underlying_units, "underlying_units")
        if any(units == 0 for units in self.hedges.values()):
            raise ValidationError("Remove zero positions from underlying_units.")
        for i, leg in enumerate(options):
            if not isinstance(leg, Mapping):
                raise ValidationError(f"options[{i}] must be a mapping.")
            if leg.get("exercise_style", "european") != "european":
                raise ValidationError(f"options[{i}] must be a European option.")
            for name in (
                "strike",
                "volatility",
                "quantity",
                "multiplier",
                "time_to_expiry",
            ):
                if leg.get(name) is not None:
                    _finite(leg[name], f"options[{i}].{name}")
        try:
            lines = option_book._option_lines(options, self.spots, valuation_date)
        except ValidationError as exc:
            raise ValidationError(
                str(exc).removeprefix("aggregate_option_book: ")
            ) from None
        self.groups = option_book._leg_groups(lines, self.hedges)
        self.names = list(self.groups)
        if self.spots.keys() != self.groups.keys():
            raise ValidationError(
                "spots must match the underlyings held in options and underlying_units."
            )
        self.warnings = [_MARK_WARNING]
        self.labels = [x["underlying"] for x in lines]
        optioned = {name for name, idx in self.groups.items() if idx}

        def market_map(values, field):
            table = _checked_map(values, field)
            if table.keys() - optioned:
                raise ValidationError(f"{field} names an underlying with no options.")
            missing = sorted(optioned - table.keys())
            if missing and values is not None and field == "rates":
                raise ValidationError(
                    "rates needs every option underlying when supplied."
                )
            if missing:
                self.warnings.append(
                    f"Assumed zero {field} for {len(missing)} underlying(s), including {missing[:5]}."
                )
            return table

        (
            self.s,
            self.k,
            self.t,
            self.vol,
            self.r,
            self.q,
            self.calls,
            self.size,
        ) = option_book._leg_arrays(
            lines,
            self.spots,
            market_map(rates, "rates"),
            market_map(dividend_yields, "dividend_yields"),
        )
        self.qty = np.array([x["quantity"] for x in lines])

    def opening(self, greeks=("price",)):
        return options_batch.black_scholes_greeks_batch(
            self.s, self.k, self.t, self.vol, self.r, self.q, self.calls, greeks=greeks
        )

    def remaining(self, days: np.ndarray) -> np.ndarray:
        """Remaining ACT/365F time. Later horizons need missing settlement spots."""
        if (days < 0).any():
            raise ValidationError("elapsed_days cannot be negative.")
        first = float(self.t.min()) * 365
        if (days > np.nextafter(first, np.inf)).any():
            raise ValidationError(
                f"elapsed_days crosses the first expiry at {first:.12g} days. "
                "Split the interval at expiry and supply settlement prices."
            )
        remaining = self.t[None, :] - days[:, None] / 365
        exact = np.isclose(days[:, None], self.t[None, :] * 365, rtol=4e-16, atol=0)
        return np.where(exact, 0.0, remaining)

    def prices(
        self, spots: np.ndarray, vols: np.ndarray, remaining: np.ndarray
    ) -> np.ndarray:
        """Price a scenario by leg matrix in one batch, cash-settling expired legs."""
        if not np.all((spots > 0) & (spots <= option_book._MAX_PRICE)):
            raise ValidationError("Shocked spots must be positive and at most 1e12.")
        live = remaining > 0
        if not np.all(~live | ((vols > 0) & (vols <= 100))):
            raise ValidationError(
                "Every live option needs volatility in (0, 100] after volatility_shifts."
            )
        # In the common pre-expiry case, broadcast the leg arrays directly.
        # This avoids both the cash-settlement matrix and per-cell gather indices.
        if live.all():
            return options_batch.black_scholes_greeks_batch(
                spots,
                self.k,
                remaining,
                vols,
                self.r,
                self.q,
                self.calls,
                greeks=["price"],
            )["price"]
        price = np.maximum(np.where(self.calls, spots - self.k, self.k - spots), 0.0)
        if np.any(live):
            _, legs = np.nonzero(live)
            price[live] = options_batch.black_scholes_greeks_batch(
                spots[live],
                self.k[legs],
                remaining[live],
                vols[live],
                self.r[legs],
                self.q[legs],
                self.calls[legs],
                greeks=["price"],
            )["price"]
        return price

    def base_value(self, price: np.ndarray) -> float:
        return _sum(
            [
                *(price * self.size),
                *(units * self.spots[u] for u, units in self.hedges.items()),
            ]
        )


def stress_option_book(
    options: _Lines,
    spots: _Map,
    *,
    rates: _Map | None = None,
    dividend_yields: _Map | None = None,
    valuation_date: str | None = None,
    underlying_units: _Map | None = None,
    spot_shocks: Sequence[float] = (-0.1, 0.0, 0.1),
    volatility_shifts: Sequence[float] = (0.0, 0.05),
    elapsed_days: Sequence[float] = (0.0,),
    cost_per_contract: float = 0.0,
    stock_cost_bps: float = 0.0,
) -> dict[str, Any]:
    """Reprice the Cartesian product of parallel spot, IV and ACT/365F time shocks.

    Decimal spot moves are fractional. Decimal IV moves are additive. Exit
    costs apply to gross live contracts and ending absolute stock notional.
    A contract exactly at expiry settles to cash intrinsic without a closing
    trade. No expiry settlement price is inferred from a later spot.
    """
    book = _Book(
        options, spots, rates, dividend_yields, valuation_date, underlying_units
    )
    axes = (
        _vector(spot_shocks, "spot_shocks"),
        _vector(volatility_shifts, "volatility_shifts"),
        _vector(elapsed_days, "elapsed_days"),
    )
    count = math.prod(len(x) for x in axes)
    if count > MAX_SCENARIOS or count * len(options) > _MAX_CELLS:
        raise ValidationError(
            f"Use at most {MAX_SCENARIOS} scenarios and {_MAX_CELLS:,} line valuations."
        )
    if (axes[0] <= -1).any() or (axes[0] > 10).any():
        raise ValidationError("spot_shocks must be fractional changes in (-1, 10].")
    if max(book.spots.values()) * (1 + axes[0].max()) > option_book._MAX_PRICE:
        raise ValidationError("Shocked spots must be positive and at most 1e12.")
    fee = _finite(cost_per_contract, "cost_per_contract")
    bps = _finite(stock_cost_bps, "stock_cost_bps")
    if fee < 0 or not 0 <= bps <= 10_000:
        raise ValidationError(
            "cost_per_contract must be nonnegative and stock_cost_bps in [0, 10000]."
        )
    shock, shift, days = np.array(list(product(*axes))).T
    remaining = book.remaining(days)
    opening = book.opening()["price"]
    prices = book.prices(
        book.s * (1 + shock[:, None]), book.vol + shift[:, None], remaining
    )
    stock = _sum(units * book.spots[u] for u, units in book.hedges.items())
    gross = _sum(abs(units) * book.spots[u] for u, units in book.hedges.items())
    # Expiration and contract fees depend only on the time axis, the last
    # coordinate of the Cartesian product. Compute them once per horizon.
    expiries = remaining[: len(axes[2])] == 0
    expired_counts = expiries.sum(axis=1)
    close_fees = [
        fee * _sum(abs(book.qty[~expired])) if fee else 0.0 for expired in expiries
    ]
    rows = []
    for i, delta in enumerate(shock):
        horizon = i % len(axes[2])
        option_pnl = _sum((prices[i] - opening) * book.size)
        stock_pnl = _finite(stock * delta, "stock_pnl")
        close_cost = _sum([close_fees[horizon], gross * (1 + delta) * (bps / 10_000)])
        pnl = _sum([stock_pnl, option_pnl])
        rows.append(
            dict(
                spot_shock=float(delta),
                volatility_shift=float(shift[i]),
                elapsed_days=float(days[i]),
                expired_lines=int(expired_counts[horizon]),
                option_pnl=option_pnl,
                stock_pnl=stock_pnl,
                full_pnl=pnl,
                liquidation_cost=close_cost,
                net_pnl=_sum([pnl, -close_cost]),
            )
        )
    if expiries.any():
        book.warnings.append(
            "Expiry uses cash intrinsic value. Only live contracts incur closing fees."
        )
    return {
        "base_value": book.base_value(opening),
        "n_options": len(options),
        "n_underlyings": len(book.names),
        "scenarios": rows,
        "worst_index": min(range(count), key=lambda i: rows[i]["net_pnl"]),
        "best_index": max(range(count), key=lambda i: rows[i]["net_pnl"]),
        "warnings": book.warnings,
    }


def find_gamma_crossings(
    options: _Lines,
    spots: _Map,
    *,
    spot_low: float,
    spot_high: float,
    rates: _Map | None = None,
    dividend_yields: _Map | None = None,
    valuation_date: str | None = None,
    n_grid: int = 201,
) -> dict[str, Any]:
    """Net gamma roots of signed positions on one underlying at fixed IV.

    The nearest root is chosen by distance to the supplied current spot.
    Return every detected root plus up to 41 samples of the grid actually
    used. No position sign is inferred from option type or market volume.
    """
    book = _Book(options, spots, rates, dividend_yields, valuation_date)
    if len(book.names) != 1:
        raise ValidationError("A gamma crossing needs options on one underlying.")
    if (
        isinstance(n_grid, bool)
        or not isinstance(n_grid, Integral)
        or not 3 <= n_grid <= MAX_GRID
    ):
        raise ValidationError(f"n_grid must be an integer in [3, {MAX_GRID}].")
    if n_grid * len(options) > _MAX_CELLS:
        raise ValidationError(
            f"Use at most {_MAX_CELLS:,} line evaluations per gamma grid."
        )
    root = options_batch.zero_gamma_spot(
        book.k,
        book.t,
        book.vol,
        book.size,
        spot_low=_finite(spot_low, "spot_low"),
        spot_high=_finite(spot_high, "spot_high"),
        risk_free_rate=book.r,
        dividend_yield=book.q,
        reference_spot=book.s[0],
        n_grid=n_grid,
        include_profile=True,
    )
    grid = root.pop("profile_spots")
    gamma = root.pop("profile_gamma")
    root.pop("path")
    profile = [
        dict(
            spot=float(grid[i]),
            net_gamma=float(gamma[i]),
            dollar_gamma=_finite(gamma[i] * grid[i] ** 2 / 100, "dollar_gamma"),
        )
        for i in np.linspace(0, n_grid - 1, min(41, n_grid), dtype=int)
    ]
    root["warnings"] += book.warnings + [
        "Only supplied signed positions enter the scan. No dealer positioning is inferred."
    ]
    return dict(
        **root,
        underlying=book.names[0],
        reference_spot=float(book.s[0]),
        profile=profile,
    )


def attribute_option_pnl(
    options: _Lines,
    spots: _Map,
    *,
    end_spots: _Map,
    end_volatilities: Sequence[float],
    elapsed_days: float,
    rates: _Map | None = None,
    dividend_yields: _Map | None = None,
    valuation_date: str | None = None,
    underlying_units: _Map | None = None,
    start_marks: Sequence[float] | None = None,
    end_marks: Sequence[float] | None = None,
    transaction_costs: float = 0.0,
) -> dict[str, Any]:
    """Reconcile fixed-position changes to opening Greeks, model residual and mark basis.

    End volatilities are annual decimals in input order. At expiry keep the
    opening volatility for attribution, since intrinsic has no closing IV.
    Optional observed marks are per unit, with both endpoints required.
    Stock P&L enters delta once. All costs are positive currency amounts.
    """
    book = _Book(
        options, spots, rates, dividend_yields, valuation_date, underlying_units
    )
    end = _spot_map(end_spots, "end_spots")
    if set(end) != set(book.spots):
        raise ValidationError("end_spots must name exactly the held underlyings.")
    days = _finite(elapsed_days, "elapsed_days")
    remaining = book.remaining(np.array([days]))
    expired = remaining[0] == 0
    costs = _finite(transaction_costs, "transaction_costs")
    if costs < 0:
        raise ValidationError("transaction_costs must be nonnegative.")
    if (start_marks is None) != (end_marks is None):
        raise ValidationError("Supply start_marks and end_marks together.")
    vols = _vector(end_volatilities, "end_volatilities", size=len(options))
    if (vols[expired] != book.vol[expired]).any():
        raise ValidationError(
            "At expiry keep the opening volatility in end_volatilities."
        )
    final_s = np.array([end[u] for u in book.labels])
    opening = book.opening(("price", "delta", "gamma", "vega", "theta"))
    final = book.prices(final_s[None, :], vols[None, :], remaining)[0]
    model = (final - opening["price"]) * book.size
    observed = model
    if start_marks is not None:
        start_px = _vector(start_marks, "start_marks", size=len(options))
        end_px = _vector(end_marks, "end_marks", size=len(options))
        if (start_px < 0).any() or (end_px < 0).any():
            raise ValidationError("Observed option marks must be nonnegative per unit.")
        if not np.allclose(end_px[expired], final[expired], rtol=1e-12, atol=1e-10):
            raise ValidationError(
                "Expiry end_marks must equal settlement intrinsic value."
            )
        observed = (end_px - start_px) * book.size
    move = final_s - book.s
    terms = {
        "delta_pnl": opening["delta"] * move * book.size,
        "gamma_pnl": 0.5 * opening["gamma"] * move**2 * book.size,
        "vega_pnl": opening["vega"] * ((vols - book.vol) * 100.0) * book.size,
        "theta_pnl": opening["theta"] * days * book.size,
    }

    def bridge(selected, names):
        components = {name: _sum(values[selected]) for name, values in terms.items()}
        stock = _sum(book.hedges.get(u, 0.0) * (end[u] - book.spots[u]) for u in names)
        components["delta_pnl"] = _sum([components["delta_pnl"], stock])
        full = _sum([_sum(model[selected]), stock])
        gross = _sum([_sum(observed[selected]), stock])
        return dict(
            **components,
            model_pnl=full,
            residual_pnl=_sum([full, -_sum(components.values())]),
            mark_basis_pnl=_sum([gross, -full]),
            gross_pnl=gross,
        )

    total = bridge(slice(None), book.names)
    if expired.any():
        book.warnings.append(
            "Expiring options use intrinsic value. Their closing IV change is zero by convention."
        )
    return {
        "basis": "observed_marks" if start_marks is not None else "model",
        "elapsed_days": days,
        "expired_lines": int(expired.sum()),
        "totals": total,
        "by_underlying": {
            u: bridge(np.asarray(idx, dtype=np.intp), [u])
            for u, idx in book.groups.items()
        },
        "transaction_costs": costs,
        "net_pnl": _sum([total["gross_pnl"], -costs]),
        "warnings": book.warnings,
    }
