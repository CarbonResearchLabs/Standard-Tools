"""Point-in-time predictors from published market panels."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from ..features.base import require_predictor_columns
from .point_in_time import AVAILABLE_TIME, ENTITY, EVENT_TIME

_EQUITY_FIELDS = (
    "close",
    "dollar_volume",
    "adv",
    "amihud",
    "zero_return_fraction",
    "zero_volume_fraction",
    "coverage",
    "observed_sessions",
    "return_sessions",
    "amihud_sessions",
    "available",
    "eligible",
)
_SURFACE_PREFIXES = (
    "atm_iv_",
    "skew_",
    "curvature_",
    "left_iv_",
    "right_iv_",
    "atm_total_variance_",
    "atm_term_slope_",
)


def market_feature_records(
    refs: Sequence[str], *, fields: Optional[Sequence[str]] = None
) -> pd.DataFrame:
    """Project immutable market references onto the event record contract.

    Use the returned frame with asof_join. Its default next-day policy
    protects daily equity closes. Surfaces have precise observation times
    and should use date_stamps="same_day" to include exact midnight quotes.
    One call accepts one kind so different publication clocks can never
    replace each other's rows.
    """
    from standard_quant_tools.agent.runtimes import handoff

    if isinstance(refs, str) or not refs or not all(isinstance(r, str) for r in refs):
        raise ValidationError("Pass a nonempty list of market references.")
    if len(set(refs)) != len(refs):
        raise ValidationError("Duplicate market references would repeat observations.")
    kinds = {handoff.parse(ref).kind for ref in refs}
    if kinds not in ({"equity_liquidity"}, {"option_surface"}):
        raise ValidationError(
            "Use one kind per join, equity_liquidity or option_surface. "
            "Convert option_chain to a surface first. Join different kinds separately."
        )
    equity = "equity_liquidity" in kinds
    kind = next(iter(kinds))
    key, clock = ("entity", "date") if equity else ("underlying", "as_of")
    selected = None if fields is None else list(fields)
    if fields is not None and (
        isinstance(fields, str) or not selected or len(set(selected)) != len(selected)
    ):
        raise ValidationError("fields must contain distinct market measurements.")
    pieces = []
    wing_step = None
    for ref in refs:
        frame = handoff.resolve(ref, expect=kind)
        if (
            not isinstance(frame, pd.DataFrame)
            or frame.empty
            or not frame.columns.is_unique
            or key not in frame
            or clock not in frame
        ):
            raise ValidationError(f"{ref} needs unique columns, {key} and {clock}.")
        allowed = (
            [field for field in _EQUITY_FIELDS if field in frame]
            if equity
            else sorted(
                c
                for c in frame
                if isinstance(c, str) and c.startswith(_SURFACE_PREFIXES)
            )
        )
        if selected is None:
            selected = allowed
        if not selected or not set(selected).issubset(allowed):
            raise ValidationError(
                f"Requested fields must be measurements present in every {kind} "
                f"reference. Available on {ref}: {allowed}."
            )
        if fields is None and set(allowed) != set(selected):
            raise ValidationError(
                "Different market feature grids require explicit common fields."
            )
        require_predictor_columns(selected, "market_feature_records")
        if not equity and any(
            name.startswith(("skew_", "curvature_", "left_iv_", "right_iv_"))
            for name in selected
        ):
            if "log_moneyness_step" not in frame:
                raise ValidationError(
                    "Surface wing features require log_moneyness_step."
                )
            steps = pd.to_numeric(frame["log_moneyness_step"], errors="coerce")
            if steps.isna().any() or not np.isfinite(steps).all() or (steps <= 0).any():
                raise ValidationError("Invalid surface log_moneyness_step.")
            if wing_step is None:
                wing_step = float(steps.iloc[0])
            if not steps.eq(wing_step).all():
                raise ValidationError(
                    "Cannot combine surface wings with different log_moneyness_step."
                )

        entities = frame[key]
        if not all(
            isinstance(x, str) and x.strip() and x.strip() == x
            for x in entities.unique()
        ):
            raise ValidationError(f"{ref} contains a missing or invalid {key}.")
        try:
            time = pd.DatetimeIndex(pd.to_datetime(frame[clock], errors="raise"))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValidationError(f"{ref} contains invalid {clock} values.") from exc
        if time.hasnans:
            raise ValidationError(f"{ref} contains a missing {clock}.")
        if equity:
            if not time.equals(time.normalize()):
                raise ValidationError(
                    "Equity liquidity dates must be daily session labels."
                )
            time = time.tz_localize(None)
        else:
            if time.tz is None:
                raise ValidationError(
                    "An option surface must have a timezone-aware as_of."
                )
            time = time.tz_convert("UTC")
        piece = pd.DataFrame(
            {ENTITY: entities.to_numpy(), EVENT_TIME: time, AVAILABLE_TIME: time}
        )
        for col in selected:
            try:
                values = pd.to_numeric(frame[col], errors="raise").to_numpy(
                    dtype=float, na_value=np.nan
                )
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValidationError(f"{ref} contains a nonnumeric {col}.") from exc
            if np.isinf(values).any():
                raise ValidationError(f"{ref} contains an infinite {col}.")
            piece[col] = values
        pieces.append(piece)
    records = pd.concat(pieces, ignore_index=True)
    if records.duplicated([ENTITY, AVAILABLE_TIME]).any():
        raise ValidationError(
            "Repeated entity and availability time in market references. "
            "Choose one version of each observation explicitly."
        )
    return records
