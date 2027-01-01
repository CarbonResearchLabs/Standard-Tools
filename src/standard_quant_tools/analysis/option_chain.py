"""Build one decision-time option chain from published quotes and terms."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from . import options_batch
from .options import MAX_RATE

__all__ = ["build_option_chain"]

_QUOTE = ("contract_id", "quote_time", "available_time", "bid", "ask")
_TERMS = (
    "underlying",
    "expiry_time",
    "option_type",
    "strike",
    "exercise_style",
    "multiplier",
)
_GREEKS = ("delta", "gamma", "vega", "theta")
_SIDES = ("bid", "mid", "ask")
_SECONDS_PER_YEAR = 365.0 * 86400.0


def _number(value: Any, name: str, low: float, high: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not low <= value <= high
    ):
        raise ValidationError(f"{name} must be a finite number in [{low}, {high}].")
    return float(value)


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value.strip() == value


def _numeric(series: pd.Series) -> np.ndarray:
    """Preserve malformed prices as missing so they can be counted by contract."""
    if (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_complex_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
        or pd.api.types.is_timedelta64_dtype(series)
    ):
        return np.full(len(series), np.nan)
    if not pd.api.types.is_numeric_dtype(series):
        series = series.astype(object)
        # A single complex object promotes an entire mixed column during
        # to_numeric. Mask it first so no imaginary part is silently dropped
        # and valid real quotes in the same column remain usable.
        invalid_types = (bool, np.bool_, complex, np.complexfloating)
        series = series.mask(series.map(lambda x: isinstance(x, invalid_types)))
    values = pd.to_numeric(series, errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    return np.where(np.isfinite(values), values, np.nan)


def _visible(
    data: pd.DataFrame,
    columns: tuple[str, ...],
    cutoff: pd.Timestamp,
    name: str,
) -> pd.DataFrame:
    # The maturity-matched variance panel uses the same explicit-zone rule.
    from standard_quant_tools.modeling.derivative_variance import _required, _utc

    _required(data, columns, name)
    available = _utc(data["available_time"], f"{name}.available_time")
    visible = available <= cutoff
    frame = data.loc[visible, list(columns)].reset_index(drop=True)
    frame["available_time"] = available[visible]
    # Parquet dictionary encoding can arrive as an ordered categorical.
    # Compare and order identifiers by value, independent of file encoding.
    ids = frame["contract_id"]
    # A large tape repeats the same identifiers many thousands of times.
    # Native string columns are homogeneous. Validate their dictionary once.
    # Materialize distinct extension strings in bulk. Iterating an Arrow
    # array one scalar at a time dominates validation for large chains.
    distinct = (
        ids.unique().to_numpy(dtype=object)
        if isinstance(ids.dtype, pd.StringDtype)
        else ids
    )
    if not all(map(_identifier, distinct)):
        raise ValidationError(
            f"{name}.contract_id must contain nonempty strings without surrounding whitespace."
        )
    frame["contract_id"] = ids.astype("string")
    return frame


def _snapshot(
    quotes: pd.DataFrame,
    definitions: pd.DataFrame | None,
    cutoff: pd.Timestamp,
    underlying: str,
) -> tuple[pd.DataFrame, int]:
    from standard_quant_tools.modeling.derivative_variance import _utc

    embedded = definitions is None
    fields = _QUOTE + _TERMS if embedded else _QUOTE
    sequence = isinstance(quotes, pd.DataFrame) and "quote_sequence" in quotes
    if sequence:
        fields += ("quote_sequence",)
    tape = _visible(quotes, fields, cutoff, "quotes")
    if tape.empty:
        raise ValidationError("No quotes were available by as_of.")
    tape["quote_time"] = _utc(tape["quote_time"], "quotes.quote_time")
    if (tape["available_time"] < tape["quote_time"]).any():
        raise ValidationError("quotes.available_time cannot precede quote_time.")
    key = ["contract_id", "quote_time", "available_time"]
    unique_sequence = False
    if sequence:
        ordering = tape["quote_sequence"]
        if (
            not pd.api.types.is_integer_dtype(ordering)
            or ordering.isna().any()
            or (ordering < 0).any()
        ):
            raise ValidationError("quote_sequence must contain nonnegative integers.")
        key.append("quote_sequence")
        # Strictly increasing sequence numbers prove full-key uniqueness.
        # Compare adjacent values directly to avoid unsigned diff wrapping.
        # Replayed or per-channel sequences still need the composite check.
        seq = ordering.to_numpy()
        unique_sequence = bool(np.all(seq[1:] > seq[:-1]))
    if not unique_sequence and tape.duplicated(key).any():
        raise ValidationError(
            "Ambiguous quotes with the same contract_id, quote_time and available_time. "
            "Preserve the feed's original order with a distinct integer quote_sequence for each tie."
        )
    if embedded:
        # A late replay of an older quote cannot change a contract's terms.
        # Corrections to those terms need an independently versioned table.
        tape["expiry_time"] = _utc(tape["expiry_time"], "quotes.expiry_time")
        versions = tape.drop_duplicates(["contract_id", *_TERMS])
        if versions["contract_id"].duplicated().any():
            raise ValidationError(
                "Inconsistent embedded terms for a contract_id. Supply a versioned definitions tape."
            )
    elif set(_TERMS).intersection(quotes.columns):
        raise ValidationError(
            "Supply contract terms on either quotes or definitions, never both."
        )

    # Last event time wins. Publication time resolves a revision to that
    # event. Pick the row before any quality screen so a new bad quote
    # cannot silently resurrect an older good one.
    # Select the last exchange event per contract in one linear pass.
    # Only the surviving candidates need sorting for corrections and ties.
    latest = tape.groupby("contract_id", sort=False, observed=True)[
        "quote_time"
    ].transform("max")
    panel = (
        tape.loc[tape["quote_time"].eq(latest)]
        .sort_values(key)
        .drop_duplicates("contract_id", keep="last")
        .reset_index(drop=True)
    )
    if embedded:
        panel["definition_available_time"] = panel["available_time"]
    else:
        terms = _visible(
            definitions,
            ("contract_id", "available_time", *_TERMS),
            cutoff,
            "definitions",
        )
        # The snapshot has one row per contract. Probe that index in bulk
        # instead of constructing an Arrow scalar per identifier for isin.
        included = pd.Index(panel["contract_id"]).get_indexer(terms["contract_id"])
        terms = terms.loc[included >= 0]
        if terms.duplicated(["contract_id", "available_time"]).any():
            raise ValidationError(
                "Ambiguous definitions with the same contract_id and available_time."
            )
        terms = (
            terms.sort_values("available_time")
            .drop_duplicates("contract_id", keep="last")
            .copy()
        )
        terms["expiry_time"] = _utc(terms["expiry_time"], "definitions.expiry_time")
        panel = panel.merge(
            terms.rename(columns={"available_time": "definition_available_time"}),
            on="contract_id",
            how="left",
            validate="one_to_one",
        )
    known = panel["definition_available_time"].notna()
    if not panel.loc[known, "underlying"].eq(underlying).fillna(False).all():
        raise ValidationError(
            "Every visible contract must match the supplied underlying. Use one chain per underlying."
        )
    panel["underlying"] = underlying
    return panel.rename(columns={"expiry_time": "expiry"}), len(tape)


def _price(panel: pd.DataFrame, spot: float, rate: float, dividend: float) -> None:
    """Invert all three prices in one batch, then price the selected Greeks."""
    for side in _SIDES:
        panel[f"{side}_iv"] = np.nan
        panel[f"{side}_iv_reason"] = "not_attempted"
    for name in ("forward", "log_moneyness", *_GREEKS):
        panel[name] = np.nan

    selected = panel.index[panel["status"].eq("ok")]
    if selected.empty:
        return
    inputs = panel.loc[selected]
    years = inputs["time_to_expiry"].to_numpy(dtype=float)
    strike = inputs["strike"].to_numpy(dtype=float)
    calls = inputs["is_call"].to_numpy(dtype=bool)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        forward = spot * np.exp((rate - dividend) * years)
    if not np.all(np.isfinite(forward) & (forward > 0)):
        raise ValidationError(
            "The forward is unrepresentable. Check rates, yield and expiries."
        )
    panel.loc[selected, "forward"] = forward
    panel.loc[selected, "log_moneyness"] = np.log(strike) - np.log(forward)
    # Each row of the price matrix is one side of the same contract vector.
    prices = inputs[list(_SIDES)].to_numpy(dtype=float).T
    result = options_batch.implied_volatility_batch(
        prices, spot, strike, years, rate, dividend, calls
    )
    # At the lower bound the solver returns the largest volatility still
    # consistent with intrinsic value. Treating it as an observed IV would
    # manufacture a point on the smile and spurious Greek exposures.
    vols = result["implied_volatility"]
    estimated = (
        result["converged"] & ~result["at_bound"] & np.isfinite(vols) & (vols > 0)
    )
    reasons = np.where(result["at_bound"], "at_lower_bound", result["reason"])
    reasons = np.where((reasons == "solved") & ~estimated, "did_not_converge", reasons)
    for j, side in enumerate(_SIDES):
        panel.loc[selected, f"{side}_iv_reason"] = reasons[j]
        panel.loc[selected, f"{side}_iv"] = np.where(estimated[j], vols[j], np.nan)

    solved = np.all(estimated, axis=0)
    panel.loc[selected[~solved], "status"] = "iv_unavailable"
    if not solved.any():
        return
    greeks = options_batch.black_scholes_greeks_batch(
        spot,
        strike[solved],
        years[solved],
        vols[1, solved],
        rate,
        dividend,
        calls[solved],
        greeks=_GREEKS,
    )
    values = np.column_stack([greeks[name] for name in _GREEKS])
    valid = np.isfinite(values).all(axis=1)
    priced = selected[solved]
    panel.loc[priced[~valid], "status"] = "greeks_unavailable"
    panel.loc[priced[valid], list(_GREEKS)] = values[valid]


def build_option_chain(
    quotes: pd.DataFrame,
    *,
    as_of: Any,
    max_quote_age: Any,
    underlying: str,
    spot: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    definitions: pd.DataFrame | None = None,
    max_relative_spread: float | None = None,
    approximate_american: bool = False,
    min_contracts: int = 1,
) -> dict[str, Any]:
    """One quote per contract known by a timezone-aware decision instant.

    Quotes carry contract_id, quote_time, available_time, bid and ask. Supply
    underlying, expiry_time, option_type (call or put), strike, exercise_style
    (european or american) and multiplier on each row or in a separate
    definitions table keyed by contract_id and available_time. Identifiers
    are exact strings. Timestamps require explicit zones. A definition takes
    effect when published. A change requires a fresh quote. If both clocks
    tie for a contract, supply an integer quote_sequence preserving feed
    order. Larger values win within a tie, never across distinct times.

    Supply spot and continuously compounded annual decimal rates known at
    as_of. Prices and Greeks are per unit of underlying. Expiries use ACT/365F
    from the decision clock. Relative spread is (ask - bid) / mid. The
    European model assumes continuous yield and a standard payoff. Opting
    into the approximation for American options omits early exercise.

    The panel keeps rejected contracts with a status for diagnosis. Use
    status == "ok" for analysis. All three prices must identify volatility.
    A lower-bound IV ceiling cannot serve as a smile observation. Future
    publications are excluded entirely.
    """
    from standard_quant_tools.modeling.derivative_variance import _utc
    from standard_quant_tools.modeling.execution_labels import _duration

    if not _identifier(underlying):
        raise ValidationError(
            "underlying must be a nonempty string without surrounding whitespace."
        )
    if type(approximate_american) is not bool:
        raise ValidationError("approximate_american must be a boolean.")
    if (
        isinstance(min_contracts, bool)
        or not isinstance(min_contracts, Integral)
        or min_contracts < 1
    ):
        raise ValidationError("min_contracts must be a positive integer.")
    spot = _number(spot, "spot", 0.0, 1e12)
    if spot <= 0:
        raise ValidationError("spot must be positive.")
    rate = _number(risk_free_rate, "risk_free_rate", -MAX_RATE, MAX_RATE)
    dividend = _number(dividend_yield, "dividend_yield", -MAX_RATE, MAX_RATE)
    if max_relative_spread is not None:
        max_relative_spread = _number(
            max_relative_spread, "max_relative_spread", 0.0, 2.0
        )
    cutoff = _utc([as_of], "as_of")[0]
    max_age = _duration(max_quote_age, "max_quote_age")
    panel, available = _snapshot(quotes, definitions, cutoff, underlying)
    panel["as_of"] = cutoff
    panel["spot"] = spot
    panel["risk_free_rate"] = rate
    panel["dividend_yield"] = dividend
    try:
        age = cutoff - panel["quote_time"]
        years = (panel["expiry"] - cutoff).dt.total_seconds() / _SECONDS_PER_YEAR
    except (ValueError, OverflowError) as exc:
        raise ValidationError("Quote or expiry too far from as_of.") from exc
    panel["quote_age_seconds"] = age.dt.total_seconds()
    panel["time_to_expiry"] = years
    for field in ("strike", "multiplier", "bid", "ask"):
        panel[field] = _numeric(panel[field])
    for field in ("option_type", "exercise_style"):
        panel[field] = panel[field].astype("string").str.strip().str.lower()
    # An unclassified contract must not look like a put on inspection.
    known_side = panel["option_type"].isin(["call", "put"])
    panel["is_call"] = panel["option_type"].eq("call").where(known_side)
    american = panel["exercise_style"].eq("american").fillna(False).astype(bool)
    panel["european_approximation"] = american & approximate_american
    bid, ask = panel["bid"], panel["ask"]
    positive = (bid > 0) & (ask > 0)
    uncrossed = positive & (bid <= ask)
    panel["mid"] = (bid + (ask - bid) / 2).where(uncrossed)
    panel["relative_spread"] = (ask - bid) / panel["mid"]
    invalid_terms = (
        ~panel["strike"].between(0.0, 1e12, inclusive="right")
        # The DBN int32 maximum denotes an unspecified contract multiplier.
        # Multiplying exposure by that sentinel would dwarf the entire book.
        | ~panel["multiplier"].between(0, np.iinfo(np.int32).max, inclusive="neither")
        | ~known_side
        | ~panel["exercise_style"].isin(["european", "american"])
        | (years > 100)
    )
    panel["status"] = "ok"

    def exclude(mask: pd.Series, reason: str) -> None:
        panel.loc[panel["status"].eq("ok") & mask, "status"] = reason

    exclude(panel["definition_available_time"].isna(), "missing_definition")
    exclude(invalid_terms, "invalid_terms")
    exclude(years <= 0, "expired")
    if definitions is not None:
        exclude(
            panel["definition_available_time"] > panel["quote_time"],
            "terms_after_quote",
        )
    if not approximate_american:
        exclude(american, "american_requires_opt_in")
    exclude(age > pd.Timedelta(max_age, unit="ns"), "stale")
    exclude(~positive, "invalid_quote")
    exclude(positive & (bid > ask), "crossed")
    if max_relative_spread is not None:
        exclude(panel["relative_spread"] > max_relative_spread, "wide_spread")
    _price(panel, spot, rate, dividend)
    counts = {k: int(n) for k, n in panel["status"].value_counts().items()}
    usable = panel["status"].eq("ok")
    n_ok = int(usable.sum())
    if n_ok < min_contracts:
        raise ValidationError(
            f"Only {n_ok} usable contracts, below min_contracts={min_contracts}. "
            f"Latest quote status counts: {counts}."
        )
    approximated = int((usable & american).sum())
    warnings = []
    if approximated:
        warnings.append(
            f"{approximated} American contracts use European BSM. Early exercise "
            "and discrete dividend effects are omitted."
        )
    if n_ok < len(panel):
        warnings.append(
            f"Excluded {len(panel) - n_ok} contracts. Filter to status='ok' before analysis."
        )
    return {
        "panel": panel,
        "diagnostics": {
            "underlying": underlying,
            "as_of": cutoff.isoformat(),
            "available_quotes": available,
            "usable_contracts": n_ok,
            "usable_expiries": int(panel.loc[usable, "expiry"].nunique()),
            "american_approximations": approximated,
            "status_counts": counts,
        },
        "warnings": warnings,
    }
