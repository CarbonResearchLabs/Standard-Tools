"""Earnings events on vintage clocks, with no use of final revised history."""

from __future__ import annotations

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from .base import FeatureContext, FeatureDefinition, FeatureScope, TemporalSupport
from .fundamental import (
    AVAILABLE_TIME,
    DILUTED_EPS,
    ENTITY,
    EVENT_TIME,
    VALUE,
    _require,
)
from .registry import register_feature

PERIOD_END = "period_end"
CONSENSUS = "consensus_eps"
_KEYS = [ENTITY, "_period"]
_COLUMNS = [ENTITY, EVENT_TIME, AVAILABLE_TIME]


def _utc(values: pd.Series) -> pd.Series:
    if values.dt.tz is not None:
        values = values.dt.tz_convert(None)
    return values.dt.as_unit("ns")


def _numeric(frame: pd.DataFrame, field: str) -> pd.Series:
    numbers = pd.to_numeric(frame[field], errors="coerce").astype(float)
    if not np.isfinite(numbers.to_numpy()).all() or pd.api.types.is_bool_dtype(
        frame[field]
    ):
        raise ValidationError(f"EPS history requires finite numeric {field!r} values.")
    return numbers


def _versions(
    records: pd.DataFrame, context: FeatureContext, *, estimates: bool = False
) -> pd.DataFrame:
    """Order versions by their actionable timestamp, not by file position."""
    # Imported lazily because the dataset package itself loads the registry.
    from ..dataset.point_in_time import actionable_times, validate_pit_frame

    field = CONSENSUS if estimates else DILUTED_EPS
    required = [PERIOD_END, field] if estimates else [field]
    _require(records, required, "earnings history")
    records = validate_pit_frame(
        records, name="EPS estimate" if estimates else "EPS filing"
    )
    frame = records[_COLUMNS].copy()
    if frame[ENTITY].isna().any() or frame[ENTITY].astype(str).str.strip().eq("").any():
        raise ValidationError("EPS records require a nonempty entity.")
    frame[field] = _numeric(records, field)
    period = records[EVENT_TIME]
    if estimates:
        period = pd.to_datetime(records[PERIOD_END], errors="coerce", format="mixed")
        if period.isna().any():
            raise ValidationError("Each EPS estimate needs a valid fiscal period_end.")
    # A fiscal period is a calendar key. Keep its own local date, not the
    # day it might fall on when shifted to the UTC comparison clock.
    frame["_period"] = period.dt.tz_localize(None).dt.normalize().dt.as_unit("ns")
    frame["_raw"] = _utc(records[AVAILABLE_TIME])
    frame["_known"] = _utc(
        actionable_times(records[AVAILABLE_TIME], context.pit_date_stamps)
    )
    if frame.duplicated([*_KEYS, "_known"]).any():
        raise ValidationError(
            f"Ambiguous {field} versions for one entity, period and availability "
            "time. Supply distinct disclosure times or remove duplicates."
        )
    return frame.sort_values(["_known", ENTITY, "_period"], kind="stable").reset_index(
        drop=True
    )


def release_age_days(records: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
    # The as-of join has both clocks. Carry the EPS filing marker there so
    # the age runs on each decision row, including fractional intraday days.
    frame = _versions(records, context)
    return frame[_COLUMNS].assign(value=frame[DILUTED_EPS])


def eps_revision(records: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
    frame = _versions(records, context)
    change = frame.groupby(_KEYS, sort=False)[DILUTED_EPS].diff()
    return frame[_COLUMNS].assign(value=change)


def _estimate_cutoff(first: pd.DataFrame) -> pd.Series:
    """Exclusive end of the forecast history for each first disclosure.

    With no release time the whole filing date is ambiguous. A prior
    date's forecast may become actionable exactly at the start of this
    date under next_day. Include that instant, never a later update.
    Timed disclosures exclude any simultaneous forecast.
    """
    cutoff = first["_raw"].copy()
    cutoff.loc[first["_known"] > first["_raw"]] += pd.Timedelta(nanoseconds=1)
    return cutoff


def _inputs(records: pd.DataFrame, context: FeatureContext):
    estimates = context.estimate_records
    if estimates is None:
        raise ValidationError(
            "Dated EPS estimates are required via DatasetSpec.estimate_source."
        )
    filings = _versions(records, context)
    first = filings.drop_duplicates(_KEYS, keep="first").copy()
    first["_cutoff"] = _estimate_cutoff(first)
    forecasts = _versions(estimates, context, estimates=True)
    return first, forecasts


def _resolved(records: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    """Records from two sources already on a single actionable UTC clock."""
    out = records[_COLUMNS].copy()
    out[EVENT_TIME] = _utc(records[EVENT_TIME])
    out[AVAILABLE_TIME] = records["_known"]
    out[VALUE] = values
    return out


def eps_surprise(
    records: pd.DataFrame, context: FeatureContext, max_estimate_age_days: int = 90
) -> pd.DataFrame:
    """First-reported EPS less the latest strictly prior consensus for that period."""
    first, forecasts = _inputs(records, context)
    matched = pd.merge_asof(
        first.sort_values("_cutoff", kind="stable"),
        forecasts[[*_KEYS, "_known", CONSENSUS]].rename(
            columns={"_known": "_estimate"}
        ),
        left_on="_cutoff",
        right_on="_estimate",
        by=_KEYS,
        direction="backward",
        allow_exact_matches=False,
    )
    current = matched["_raw"] - matched["_estimate"] <= pd.Timedelta(
        days=max_estimate_age_days
    )
    surprise = (matched[DILUTED_EPS] - matched[CONSENSUS]).where(current)
    return _resolved(matched, surprise)


def eps_estimate_revision(
    records: pd.DataFrame, context: FeatureContext, max_estimate_age_days: int = 90
) -> pd.DataFrame:
    """Last pre-disclosure forecast change, measured within a single period."""
    first, forecasts = _inputs(records, context)
    forecasts = forecasts.join(first.set_index(_KEYS)["_cutoff"], on=_KEYS)
    forecasts = forecasts.loc[
        forecasts["_cutoff"].isna() | (forecasts["_known"] < forecasts["_cutoff"])
    ]
    periods = forecasts.groupby(_KEYS, sort=False)
    current = periods["_known"].diff() <= pd.Timedelta(days=max_estimate_age_days)
    changes = periods[CONSENSUS].diff().where(current)
    # Concurrent updates for several fiscal periods use the nearest
    # period. Older changes remain observable until superseded or stale.
    return _resolved(forecasts, changes).drop_duplicates(
        [ENTITY, AVAILABLE_TIME], keep="first"
    )


for _name, _fn, _estimates, _description in (
    (
        "release_age_days",
        release_age_days,
        False,
        "Elapsed fractional days since the latest actionable diluted EPS filing or restatement.",
    ),
    (
        "eps_revision",
        eps_revision,
        False,
        "Reported diluted EPS minus the preceding version for that fiscal period. Missing at a first filing.",
    ),
    (
        "eps_surprise",
        eps_surprise,
        True,
        "First-reported diluted EPS less the latest strictly pre-disclosure consensus for the same period. Restatements leave the surprise unchanged.",
    ),
    (
        "eps_estimate_revision",
        eps_estimate_revision,
        True,
        "Most recent pre-disclosure change in dated EPS consensus within one fiscal period. Missing on its first estimate.",
    ),
):
    register_feature(
        FeatureDefinition(
            id=f"fundamental.{_name}",
            description=_description,
            fn=_fn,
            scope=FeatureScope.POINT_IN_TIME,
            temporal_support=TemporalSupport.PIT_SAFE,
            default_params={
                "max_staleness_days": 120,
                **({"max_estimate_age_days": 90} if _estimates else {}),
            },
            lookback=0,
            frame_kind="fundamentals",
            fields=[DILUTED_EPS],
            estimate_fields=[PERIOD_END, CONSENSUS] if _estimates else [],
            release_age=_name == "release_age_days",
        )
    )
