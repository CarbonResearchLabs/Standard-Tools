"""Integer option and stock hedges for a European book at its current marks.

Contract quantities are signed, while candidate limits are nonnegative
counts of lots. A candidate's order is a change in position. All exposures
and costs use the same currency as the book. The loss is a weighted sum
of absolute Greek deviations, with no cross-underlying cancellation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from standard_quant_tools.error import ValidationError

from . import option_book
from .book_risk import _Book, _finite, _sum

__all__ = ["plan_option_hedge"]

MAX_HEDGES = 32
MAX_LOTS = 1_000_000
GREEKS = (
    "delta_units",
    "dollar_delta",
    "dollar_gamma",
    "dollar_vega",
    "dollar_theta",
    "dollar_rho",
)
# Dollar changes from a 1% spot shock and one IV point. In particular,
# dollar_gamma = gamma * spot^2 / 100, so its Taylor P&L factor is .005.
_DEFAULTS = dict(dollar_delta=0.01, dollar_gamma=0.005, dollar_vega=1.0)
_ENUM_LIMIT = 65_536
_OPTION_FIELDS = ("strike", "volatility", "multiplier", "expiry", "time_to_expiry")
_FIELDS = {
    "name",
    "underlying",
    "option_type",
    "lot_size",
    "max_buy_lots",
    "max_sell_lots",
    "cost_per_unit",
    "cost_bps",
    *_OPTION_FIELDS,
}


def _nonnegative(value: Any, name: str) -> float:
    number = _finite(value, name)
    if number < 0:
        raise ValidationError(f"{name} must be at least 0.")
    return number


def _integer(value: Any, name: str, low: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not low <= value <= MAX_LOTS
    ):
        raise ValidationError(f"{name} must be an integer from {low} to {MAX_LOTS}.")
    return int(value)


@dataclass(frozen=True)
class _Candidate:
    name: str
    underlying: str
    instrument: str
    lot: int
    buy: int
    sell: int
    fee: float
    bps: float
    row: int | None
    multiplier: float


def _prepare(options, hedges):
    if (
        not isinstance(options, Sequence)
        or isinstance(options, (str, bytes))
        or not options
    ):
        raise ValidationError("options must contain at least 1 signed position.")
    if (
        not isinstance(hedges, Sequence)
        or isinstance(hedges, (str, bytes))
        or not 1 <= len(hedges) <= MAX_HEDGES
    ):
        raise ValidationError(f"Supply 1 to {MAX_HEDGES} hedge candidates.")
    candidates = []
    lines = list(options)
    names = set()
    for i, h in enumerate(hedges):
        label = f"hedges[{i}]"
        if not isinstance(h, Mapping) or set(h) - _FIELDS:
            raise ValidationError(
                f"{label} must be a candidate with name, underlying, trade limits "
                "and optional contract terms. Remove unknown fields."
            )
        name, symbol = h.get("name"), h.get("underlying")
        if not all(isinstance(x, str) and x and x == x.strip() for x in (name, symbol)):
            raise ValidationError(
                f"{label} needs a nonempty name and underlying without outer spaces."
            )
        if name in names:
            raise ValidationError(
                f"{label}.name duplicates {name!r}. Give each hedge a unique name."
            )
        names.add(name)
        lot = _integer(h.get("lot_size", 1), f"{label}.lot_size", 1)
        buy = _integer(h.get("max_buy_lots", 0), f"{label}.max_buy_lots")
        sell = _integer(h.get("max_sell_lots", 0), f"{label}.max_sell_lots")
        if not (buy or sell):
            raise ValidationError(
                f"{label} needs max_buy_lots or max_sell_lots of at least 1."
            )
        fee = _nonnegative(h.get("cost_per_unit", 0), f"{label}.cost_per_unit")
        bps = _nonnegative(h.get("cost_bps", 0), f"{label}.cost_bps")
        if bps > 10_000:
            raise ValidationError(f"{label}.cost_bps must be at most 10000.")
        kind = h.get("option_type")
        row = None
        multiplier = 1.0
        terms = {k: h[k] for k in _OPTION_FIELDS if h.get(k) is not None}
        if kind is None:
            if terms:
                raise ValidationError(
                    f"{label} has option terms. Supply option_type or remove the terms for stock."
                )
        elif isinstance(kind, str) and kind in ("call", "put"):
            if not {"strike", "volatility", "multiplier"}.issubset(terms) or (
                ("expiry" in terms) == ("time_to_expiry" in terms)
            ):
                raise ValidationError(
                    f"{label} needs strike, volatility, multiplier and exactly 1 of expiry or time_to_expiry."
                )
            for key, value in terms.items():
                if key != "expiry" and _finite(value, f"{label}.{key}") <= 0:
                    raise ValidationError(f"{label}.{key} must be positive.")
            multiplier = float(terms["multiplier"])
            row = len(lines)
            lines.append(
                dict(underlying=symbol, option_type=kind, quantity=lot, **terms)
            )
        else:
            raise ValidationError(
                f"{label}.option_type must be call, put or omitted for stock."
            )
        candidates.append(
            _Candidate(
                name, symbol, kind or "stock", lot, buy, sell, fee, bps, row, multiplier
            )
        )
    return lines, candidates


def _greeks(values, field):
    if not isinstance(values, Mapping) or not values or set(values) - set(GREEKS):
        raise ValidationError(
            f"{field} needs at least 1 Greek from {', '.join(GREEKS)}."
        )
    return {k: _finite(values.get(k, 0), f"{field}.{k}") for k in GREEKS}


def _preferences(names, spots, targets, weights):
    w = _greeks(_DEFAULTS if weights is None else weights, "weights")
    if min(w.values()) < 0 or max(w.values()) == 0:
        raise ValidationError(
            "weights must be nonnegative with at least 1 positive entry."
        )
    if targets is None:
        targets = {}
    if not isinstance(targets, Mapping) or set(targets) - set(names):
        raise ValidationError(
            "targets must map held underlyings to desired Greek values."
        )
    desired = np.zeros((len(names), len(GREEKS)))
    for i, u in enumerate(names):
        if u not in targets:
            continue
        row = targets[u]
        values = _greeks(row, f"targets[{u!r}]")
        if "delta_units" in row:
            cash = _finite(values["delta_units"] * spots[u], "target dollar delta")
            if "dollar_delta" in row and not math.isclose(
                cash, values["dollar_delta"], rel_tol=1e-12
            ):
                raise ValidationError(
                    "Target dollar_delta must equal delta_units times the spot."
                )
            values["dollar_delta"] = cash
        else:
            values["delta_units"] = _finite(
                values["dollar_delta"] / spots[u], "target delta units"
            )
        for key, v in values.items():
            weight = (
                max(w["delta_units"], w["dollar_delta"])
                if key in GREEKS[:2]
                else w[key]
            )
            if v and not weight:
                raise ValidationError(
                    f"Nonzero {key} target has zero weight. Supply a positive weight."
                )
        desired[i] = list(values.values())
    return np.array(list(w.values())), desired


def _exposures(book, candidates, n):
    """Batch the opening book and the extra option lots in a single Greek call."""
    marks = book.opening(("price", "delta", "gamma", "vega", "theta", "rho"))
    scaled = option_book._position_columns(marks, book.s, book.size)
    before = np.zeros((len(book.names), len(GREEKS)))
    per_lot = np.zeros((len(candidates), len(GREEKS)))
    charges = np.zeros((len(candidates), 3))
    slots = {name: i for i, name in enumerate(book.names)}
    if any(h.underlying not in slots for h in candidates):
        raise ValidationError("Every hedge candidate must name 1 held underlying.")
    index = np.array([slots[h.underlying] for h in candidates], dtype=np.intp)
    for i, (u, group) in enumerate(book.groups.items()):
        held = [j for j in group if j < n]
        if not held and u not in book.hedges:
            raise ValidationError(
                f"Hedges must refer to a held underlying. No opening position for {u!r}."
            )
        units = book.hedges.get(u, 0.0)
        stock = (units, units * book.spots[u], 0.0, 0.0, 0.0, 0.0)
        for k, key in enumerate(GREEKS):
            before[i, k] = _sum([stock[k], *(scaled[key][held])])
    seen = set()
    for i, h in enumerate(candidates):
        spot = book.spots[h.underlying]
        j = h.row
        if j is None:
            contract = (h.underlying, h.instrument)
            per_lot[i, :2] = h.lot, spot * h.lot
            gross = price = spot * h.lot
        else:
            contract = (
                h.underlying,
                h.instrument,
                book.k[j],
                book.t[j],
                h.multiplier,
            )
            per_lot[i] = [scaled[key][j] for key in GREEKS]
            price = float(scaled["market_value"][j])
            gross = float(book.size[j]) * spot
        if contract in seen:
            raise ValidationError(
                f"Duplicate hedge instrument {h.name!r}. Combine its limits in 1 candidate."
            )
        seen.add(contract)
        charges[i] = price, gross, price * (h.bps / 10_000.0) + h.fee * h.lot
    if (
        not np.isfinite(charges).all()
        or (charges[:, :2] < 0).any()
        or (charges[:, 1] == 0).any()
    ):
        raise ValidationError(
            "Invalid lot value, notional or cost. Check prices, lot sizes and multipliers."
        )
    return before, index, per_lot, charges


class _Search:
    """Trade limits are integer intervals containing zero.

    Only the Greek rows that can actually change enter the search. Constant
    terms (including risks of unhedged underlyings) are added back on return.
    """

    def __init__(
        self,
        candidates,
        index,
        per_lot,
        before,
        target,
        weights,
        charges,
        penalty,
        caps,
    ):
        self.n = len(candidates)
        self.penalty = penalty
        self.caps = caps
        self.budget = charges[:, [2, 1]]
        self.lo = -np.array([h.sell for h in candidates], dtype=np.int64)
        self.hi = np.array([h.buy for h in candidates], dtype=np.int64)
        # Even the largest permitted ticket must be representable. Keep
        # arithmetic checks outside the inner candidate loop.
        bound = np.maximum(-self.lo, self.hi)
        values = bound @ charges
        impact = np.zeros((self.n, *before.shape))
        impact[np.arange(self.n), index] = per_lot
        abs_bound = (
            np.abs(before)
            + np.abs(target)
            + np.einsum("i,ijk->jk", bound, np.abs(impact))
        )
        _finite(
            float(np.sum(abs_bound * weights)) + penalty * float(values[2]),
            "largest objective",
        )
        if not np.isfinite(values).all():
            raise ValidationError(
                "Reduce lot size or limits to keep trade values finite."
            )
        moving = (weights > 0) & (impact != 0).any(axis=0)
        self.r = ((before - target) * weights)[moving]
        self.a = (impact * weights)[:, moving]
        self.best = np.zeros(self.n, dtype=np.int64)
        self.key = (_sum(abs(self.r)), 0.0, 0.0)
        self.messages = []
        self.blocks = []
        # Without a binding cross-underlying budget the loss separates.
        # A broad book of small independent grids can then avoid a much
        # larger joint mixed-integer search entirely.
        if (
            math.prod(map(int, self.hi - self.lo + 1)) > _ENUM_LIMIT
            and (values[[2, 1]] < caps).all()
            and len(set(index)) > 1
        ):
            for k in np.unique(index):
                cols = np.flatnonzero(index == k)
                block = _Search(
                    [candidates[j] for j in cols],
                    np.zeros(len(cols), dtype=np.intp),
                    per_lot[cols],
                    before[[k]],
                    target[[k]],
                    weights,
                    charges[cols],
                    penalty,
                    caps,
                )
                self.blocks.append((cols, block))

    def _measure(self, lots):
        costs, gross = (_sum(abs(lots) * col) for col in self.budget.T)
        if costs > self.caps[0] or gross > self.caps[1]:
            return None
        residual = self.r + lots @ self.a
        return (_sum(abs(residual)) + costs * self.penalty, costs, gross)

    def _try(self, lots):
        if np.any(lots < self.lo) or np.any(lots > self.hi):
            return
        key = self._measure(lots)
        if key is not None and key < self.key:
            self.key = key
            self.best = lots.copy()

    def _enumerate(self, span, count):
        # Mixed radix enumeration, with bounded peak memory even on a
        # book with many names. Recheck the winning point with fsum at a
        # hard budget boundary before accepting it.
        for start in range(0, count, 2048):
            code = np.arange(start, min(count, start + 2048), dtype=np.int64)
            lots = np.empty((len(code), self.n), dtype=np.int64)
            for j, k in enumerate(span):
                lots[:, j] = self.lo[j] + code % k
                code //= k
            expense = np.einsum("ij,jk->ik", abs(lots), self.budget)
            allowed = (expense <= self.caps * (1 + 1e-14)).all(axis=1)
            if not allowed.any():
                continue
            lots = lots[allowed]
            costs, gross = expense[allowed].T
            abs_r = np.abs(self.r + np.einsum("ij,jk->ik", lots, self.a))
            loss = abs_r.sum(axis=1) + self.penalty * costs
            for j in np.lexsort((gross, costs, loss)):
                key = self._measure(lots[j])
                if key is not None:
                    if key < self.key:
                        self.key = key
                        self.best = lots[j].copy()
                    break

    def _line(self, position, j):
        # With the other quantities fixed, loss is convex piecewise
        # linear. Test integer neighbors of each kink and both limits.
        original = position[j]
        x = position.copy()
        x[j] = 0
        low, high = int(self.lo[j]), int(self.hi[j])
        for col, cap in zip(self.budget.T, self.caps):
            if col[j] and math.isfinite(cap):
                left = cap - _sum(abs(x) * col)
                if left < col[j] * max(-low, high):
                    bound = max(0, math.floor(left / float(col[j])))
                    low, high = max(low, -bound), min(high, bound)
        points = {low, high, 0, int(original)}
        # One neighbor on each side handles rounding at the budget edge.
        points.update((low - 1, low + 1, high - 1, high + 1))
        y = self.r + x @ self.a
        active = self.a[j] != 0
        with np.errstate(over="ignore"):
            zeros = np.clip(-y[active] / self.a[j, active], low, high)
        for zero in zeros:
            points.update((math.floor(zero), math.ceil(zero)))
        for amount in sorted(points):
            x[j] = amount
            self._try(x)

    def _integer_seed(self):
        """Minimize L1 deviations with auxiliary absolute-value variables.

        SciPy 1.8 installations predate milp. They still have the bounded
        least-squares starting point below and the same integer checks.
        """
        try:
            from scipy.optimize import Bounds, LinearConstraint, milp
        except ImportError:
            return None
        n, m = self.n, len(self.r)
        # z = [signed lots, absolute lots, absolute Greek deviations]
        a = np.zeros((2 * m + 2 * n + 2, 2 * n + m))
        b = np.zeros(len(a))
        a[:m, :n] = self.a.T
        a[m : 2 * m, :n] = -self.a.T
        a[:m, 2 * n :] = a[m : 2 * m, 2 * n :] = -np.eye(m)
        b[:m], b[m : 2 * m] = -self.r, self.r
        a[2 * m : 2 * m + n, :n] = np.eye(n)
        a[2 * m + n : -2, :n] = -np.eye(n)
        a[2 * m : 2 * m + n, n : 2 * n] = a[2 * m + n : -2, n : 2 * n] = -np.eye(n)
        a[-2:, n : 2 * n] = self.budget.T
        b[-2:] = self.caps
        keep = np.isfinite(b)
        lo = np.r_[self.lo, np.zeros(n + m)]
        hi = np.r_[self.hi, np.maximum(-self.lo, self.hi), np.full(m, np.inf)]
        costs = np.r_[np.zeros(n), self.penalty * self.budget[:, 0], np.ones(m)]
        # Avoid passing a numerically unsafe model to the native solver.
        if max(np.abs(a).max(), np.abs(b[keep]).max(), costs.max()) > 1e13:
            return None
        try:
            result = milp(
                c=costs,
                integrality=np.r_[np.ones(n), np.zeros(n + m)],
                bounds=Bounds(lo, hi),
                constraints=LinearConstraint(a[keep], -np.inf, b[keep]),
                options={"node_limit": 1024, "time_limit": 1.0, "mip_rel_gap": 1e-7},
            )
        except (RuntimeError, ValueError, OverflowError):
            return None
        if result.x is None or not np.isfinite(result.x[:n]).all():
            return None
        if not result.success:
            self.messages.append(
                "The mixed-integer search stopped early. Its feasible candidate is checked against the same limits as all other plans."
            )
        return np.rint(np.clip(result.x[:n], self.lo, self.hi)).astype(np.int64)

    def solve(self):
        if not self.key[0] or not self.r.size:
            return self.best, "no_movable_risk", False
        if self.blocks:
            for cols, block in self.blocks:
                self.best[cols] = block.solve()[0]
                self.messages.extend(
                    msg for msg in block.messages if msg not in self.messages
                )
            self.messages.append(
                "The budgets cannot bind across underlyings. Each underlying was solved separately."
            )
            return self.best, "independent_underlyings", False
        span = self.hi - self.lo + 1
        count = math.prod(map(int, span))
        if count <= _ENUM_LIMIT:
            self._enumerate(span, count)
            return self.best, "enumeration", True
        if self.n == 1:
            self._line(self.best, 0)
            return self.best, "integer_breakpoints", False
        seed = self._integer_seed()
        solver = "bounded_milp"
        if seed is None:
            solver = "integer_refinement"
            self.messages.append(
                "A mixed-integer solution was unavailable. Used a continuous starting point and integer refinement."
            )
            try:
                from scipy.optimize import lsq_linear

                solution = lsq_linear(
                    self.a.T, -self.r, bounds=(self.lo, self.hi), max_iter=50
                )
                if np.isfinite(solution.x).all():
                    raw = np.clip(solution.x, self.lo, self.hi)
                    use = abs(raw) @ self.budget
                    scale = min(
                        [1.0]
                        + [
                            float(cap) / float(x)
                            for cap, x in zip(self.caps, use)
                            if x > cap
                        ]
                    )
                    seed = np.trunc(raw * scale).astype(np.int64)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                pass
        if seed is not None:
            self._try(seed)
        for _ in range(8):
            key = self.key
            for j in range(self.n):
                self._line(self.best, j)
            if self.key == key:
                break
        self.messages.append(
            "This is a bounded integer search. The plan is feasible and may miss a better combination."
        )
        return self.best, solver, False


def _vector(row):
    return {k: float(v) for k, v in zip(GREEKS, row)}


def _report(book, candidates, index, per_lot, charges, before, target, weights, search):
    lots, solver, exhaustive = search.solve()
    warnings = book.warnings + search.messages

    def recompute(amounts):
        # Report using the original Greek units and independently verify
        # the two hard budgets from the actual integer ticket sizes.
        after = before.copy()
        for j in np.unique(index):
            changes = per_lot[index == j] * amounts[index == j, None]
            for k in range(len(GREEKS)):
                after[j, k] = _sum([before[j, k], *changes[:, k]])
        value = _sum(amounts * charges[:, 0])
        gross = _sum(abs(amounts) * charges[:, 1])
        fees = _sum(abs(amounts) * charges[:, 2])
        return after, value, gross, fees

    def risk(state):
        return _sum((np.abs(state - target) * weights).ravel())

    opening = risk(before)
    after, value, gross, fees = recompute(lots)
    closing = risk(after)
    loss = _sum([closing, fees * search.penalty])
    if (
        fees > search.caps[0]
        or gross > search.caps[1]
        or (loss >= opening and lots.any())
    ):
        warnings.append(
            "The final checks found no strictly better feasible ticket. Retained the original positions."
        )
        lots = np.zeros_like(lots)
        after, value, gross, fees = recompute(lots)
        loss = closing = opening
    orders = []
    for i, h in enumerate(candidates):
        x = int(lots[i])
        price, notional, fee = charges[i]
        orders.append(
            dict(
                name=h.name,
                underlying=h.underlying,
                instrument=h.instrument,
                lots=x,
                quantity=x * h.lot,
                unit_price=float(price / h.lot),
                signed_value=float(price * x),
                gross_notional=float(notional * abs(x)),
                estimated_cost=float(fee * abs(x)),
                at_limit=bool(x and x in (-h.sell, h.buy)),
            )
        )
    rows = [
        dict(
            underlying=name,
            before=_vector(before[i]),
            target=_vector(target[i]),
            after=_vector(after[i]),
            residual=_vector(after[i] - target[i]),
        )
        for i, name in enumerate(book.names)
    ]
    warnings.append(
        "Local Greeks are evaluated at current model marks. Weights scale absolute deviations separately per underlying. Zero-weight Greeks can worsen."
    )
    warnings.append(
        "Signed value uses model premiums. Cash required adds estimated trading costs. Margin, funding, market impact and execution availability are not modeled."
    )
    if closing:
        warnings.append(
            "Weighted exposure remains after the proposed trades. Check each underlying's residuals."
        )
    return dict(
        trades=orders,
        by_underlying=rows,
        weights=_vector(weights),
        risk_before=opening,
        risk_after=closing,
        objective_before=opening,
        objective_after=loss,
        estimated_cost=fees,
        gross_notional=gross,
        signed_value=value,
        net_cash_required=_sum([value, fees]),
        solver=solver,
        exhaustive=exhaustive,
        warnings=warnings,
    )


def plan_option_hedge(
    options: Sequence[Mapping[str, Any]],
    spots: Mapping[str, float],
    hedges: Sequence[Mapping[str, Any]],
    *,
    rates: Mapping[str, float] | None = None,
    dividend_yields: Mapping[str, float] | None = None,
    valuation_date: str | None = None,
    underlying_units: Mapping[str, float] | None = None,
    targets: Mapping[str, Mapping[str, float]] | None = None,
    weights: Mapping[str, float] | None = None,
    cost_weight: float = 1.0,
    max_cost: float | None = None,
    max_gross_notional: float | None = None,
) -> dict[str, Any]:
    """Size trades against current per-underlying European option exposures.

    Each candidate has a unique name, a held underlying and nonnegative
    max_buy_lots and max_sell_lots (default zero). Each lot contains lot_size
    shares or contracts, default 1. For options supply option_type, strike,
    volatility, multiplier and time_to_expiry or expiry as on the held book.
    Omit option terms for stock. One candidate per distinct instrument.

    The score adds cost_weight times estimated cost to a weighted sum of
    absolute deviations from per-underlying targets. Defaults price the
    independent delta and gamma terms of a 1% spot shock and vega for one
    volatility point. Supplying weights replaces these defaults entirely.
    Omitted targets are zero. Delta in units and dollars expresses one
    target, converted at spot. Theta is per day and rho per 100 bp.

    cost_per_unit applies per share or contract. cost_bps applies to gross
    market value including multipliers. max_cost caps their sum. The gross
    notional cap uses spot times absolute units controlled, including the
    option multipliers. Neither budget nets buys against sells. The no-trade
    plan is always available. Limits constrain orders, not final holdings.
    """
    lines, candidates = _prepare(options, hedges)
    penalty = _nonnegative(cost_weight, "cost_weight")
    caps = np.array(
        [
            np.inf if v is None else _nonnegative(v, k)
            for k, v in (
                ("max_cost", max_cost),
                ("max_gross_notional", max_gross_notional),
            )
        ]
    )
    try:
        book = _Book(
            lines, spots, rates, dividend_yields, valuation_date, underlying_units
        )
        w, target = _preferences(book.names, book.spots, targets, weights)
        before, index, per_lot, charges = _exposures(book, candidates, len(options))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            search = _Search(
                candidates, index, per_lot, before, target, w, charges, penalty, caps
            )
            return _report(
                book, candidates, index, per_lot, charges, before, target, w, search
            )
    except (FloatingPointError, OverflowError) as exc:
        raise ValidationError(
            "Hedge arithmetic overflowed. Check positions, lot limits and Greek weights."
        ) from exc
