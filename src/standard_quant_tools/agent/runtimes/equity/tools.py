"""
The equity runtime's tools: which stocks, and why.

- `map_ticker_sectors` -- the provider's sector or industry for each name,
  as the map every group-aware tool here takes; unclassified names are left
  out rather than pooled.
- `compute_price_factors` -- momentum, reversal, low volatility, low beta,
  residual momentum and 52-week-high proximity per date, each published as a
  score panel.
- `rank_relative_strength` -- return against a benchmark and against the
  name's group over several windows, ranked across the universe.
- `normalize_score_panel` -- winsorize, z-score, rank, demean within groups
  or residualize on exposures, per date, in the order given.
- `combine_factor_scores` -- a weighted composite of score panels with each
  name's contribution from each factor, so a rank can be explained.
- `evaluate_factor_panel` -- IC, ICIR, quantile returns, long-short spread,
  turnover and IC per group of any score panel against forward returns, with
  a test against the null rather than a point comparison.
- `run_fama_macbeth` -- per-date cross-sectional regressions and the
  Newey-West t-statistics of the average premia.
- `run_event_study` -- abnormal returns around caller-supplied dates.

THE LIBRARY FUNCTIONS ARE IN `standard_quant_tools.equity`; this module
resolves references, calls them, publishes what they produce and types the
result. Every panel published here is a `score_panel`, so the next step --
`construct_weights_from_scores`, `optimize_portfolio`, a signal backtest --
reads it without conversion.

NOTHING HERE IS POINT-IN-TIME ABOUT THE UNIVERSE. The tickers are the
caller's list of today's names and the sectors are today's classification,
and every result that depends on either says so in `warnings`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from standard_quant_tools.equity.composite import combine_scores
from standard_quant_tools.equity.event_study import event_study
from standard_quant_tools.equity.factor_evaluation import evaluate_factor, fama_macbeth
from standard_quant_tools.equity.normalize import normalize_scores
from standard_quant_tools.equity.price_factors import compute_price_factors as _factors
from standard_quant_tools.equity.relative_strength import relative_strength
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.features.sectors import (
    group_sizes,
    sector_groups,
    singleton_warning,
)

from .._optional_ref import publish_if_requested
from ..handoff import parse, publish, resolve
from .models import (
    CombineScoresInput,
    CombineScoresResult,
    CompositeRow,
    DayStat,
    EvaluateFactorInput,
    EvaluateFactorResult,
    EventCar,
    EventStudyInput,
    EventStudyResult,
    FactorSummary,
    FamaMacBethInput,
    FamaMacBethResult,
    MapTickerSectorsInput,
    MapTickerSectorsResult,
    NormalizeScoresInput,
    NormalizeScoresResult,
    PriceFactorsInput,
    PriceFactorsResult,
    QuantileReturn,
    RelativeStrengthInput,
    RelativeStrengthResult,
    RelativeStrengthRow,
    SkippedEvent,
)

# ── references in and out ────────────────────────────────────────────────

_PRODUCED_BY = {
    "returns_panel": "fetch_returns_panel publishes one.",
    "score_panel": (
        "compute_price_factors, rank_relative_strength, normalize_score_panel "
        "and combine_factor_scores publish one; convert_reference turns model "
        "predictions into one."
    ),
}


def _read_panel(ref: str, expect: str, field: str) -> pd.DataFrame:
    """The date-by-ticker frame `ref` names, which must be an `expect`.

    Resolved against the expected kind, so a weight panel passed as scores
    or a price panel passed as returns is refused by name rather than read
    as numbers that happen to fit.
    """
    try:
        kind: Optional[str] = parse(str(ref).strip()).kind
    except ValidationError:
        kind = None
    if expect == "score_panel" and kind == "predictions":
        raise ValidationError(
            f"{field}={ref!r} is a 'predictions' reference. Convert it with "
            "convert_reference(ref=..., to_kind='score_panel', task=...) and "
            "pass the score_panel it publishes."
        )
    if not str(ref).strip().startswith("sqt://"):
        raise ValidationError(
            f"{field}={ref!r} is not a reference. A reference has 3 parts "
            f"after the scheme, sqt://{expect}/<run_id>/<name>, and is what "
            f"the tool that published the panel returned. "
            f"{_PRODUCED_BY.get(expect, '')}"
        )
    try:
        data = resolve(ref, expect=expect)
    except Exception as exc:  # noqa: BLE001 -- one refusal, not a traceback
        raise ValidationError(
            f"{field}={ref!r} could not be resolved as a {expect!r}: {exc} "
            f"{_PRODUCED_BY.get(expect, '')}"
        ) from exc
    if isinstance(data, dict):
        data = pd.DataFrame(data)
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValidationError(
            f"{field}={ref!r} did not resolve to a non-empty date-by-ticker frame."
        )
    frame = data.copy()
    try:
        frame.index = pd.to_datetime(frame.index)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field}={ref!r} is not indexed by date: {exc}") from exc
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_localize(None)
    frame.columns = [str(c) for c in frame.columns]
    frame = frame.apply(pd.to_numeric, errors="coerce").astype(float)
    return frame.sort_index()


def _panels(refs: Dict[str, str], field: str) -> Dict[str, pd.DataFrame]:
    return {
        key: _read_panel(ref, "score_panel", f"{field}[{key!r}]")
        for key, ref in refs.items()
    }


def _dated(frame: pd.DataFrame) -> pd.DataFrame:
    """The same frame keyed by YYYY-MM-DD, the keys every panel here uses."""
    out = frame.copy()
    out.index = pd.DatetimeIndex(out.index).strftime("%Y-%m-%d")
    return out


def _publish_scores(frame: pd.DataFrame, run_id: str, name: str, producer: str) -> str:
    dated = _dated(frame).dropna(axis=1, how="all")
    if dated.empty or dated.notna().sum().sum() == 0:
        raise ValidationError(
            f"{producer}: every score is undefined, so there is no panel to "
            "publish. The returns are probably shorter than the longest "
            "lookback, or the names share no dates."
        )
    return publish(
        dated, kind="score_panel", run_id=run_id, name=name, producer=producer
    )


def _day(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return str(value)


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _provider(source: Optional[str]) -> Any:
    """The named data provider, or the default; an unknown name is refused
    by `DataFactory` with the providers it serves."""
    from standard_quant_tools.data.factory import DataFactory

    return DataFactory.get_provider(source) if source else DataFactory.get_provider()


# ── map_ticker_sectors ───────────────────────────────────────────────────


def map_ticker_sectors(input_data: MapTickerSectorsInput) -> MapTickerSectorsResult:
    groups, warnings = sector_groups(
        input_data.tickers,
        provider=_provider(input_data.source),
        level=input_data.level,
    )
    singletons = singleton_warning(groups) if groups else None
    if singletons:
        warnings.append(singletons)
    return MapTickerSectorsResult(
        level=input_data.level,
        groups=groups,
        group_sizes=group_sizes(groups),
        unmapped=[t for t in input_data.tickers if t not in groups],
        warnings=warnings,
    )


# ── compute_price_factors ────────────────────────────────────────────────


def compute_price_factors(input_data: PriceFactorsInput) -> PriceFactorsResult:
    returns = _read_panel(input_data.returns_ref, "returns_panel", "returns_ref")
    out = _factors(returns, factors=input_data.factors, benchmark=input_data.benchmark)
    summaries: Dict[str, FactorSummary] = {}
    as_of: Optional[str] = None
    n_names = 0
    for factor, frame in out["factors"].items():
        ref = _publish_scores(
            frame,
            input_data.run_id,
            f"{input_data.name}_{factor}",
            "compute_price_factors",
        )
        valid = frame.dropna(how="all")
        last = (
            valid.iloc[-1].dropna().sort_values(ascending=False) if len(valid) else None
        )
        if last is not None:
            as_of = max(as_of or "", _day(valid.index[-1]) or "") or None
            n_names = max(n_names, int(last.size))
        summaries[factor] = FactorSummary(
            ref=ref,
            lookback=int(out["lookbacks"][factor]),
            first_date=_day(valid.index[0]) if len(valid) else None,
            leaders=[str(t) for t in last.index[:5]] if last is not None else [],
            laggards=[str(t) for t in last.index[::-1][:5]] if last is not None else [],
        )
    return PriceFactorsResult(
        refs={factor: summary.ref for factor, summary in summaries.items()},
        factors=summaries,
        benchmark=str(out["benchmark"]),
        as_of=as_of,
        n_dates=int(len(returns)),
        n_names=n_names,
        warnings=list(out["warnings"]),
    )


# ── rank_relative_strength ───────────────────────────────────────────────


def rank_relative_strength(input_data: RelativeStrengthInput) -> RelativeStrengthResult:
    returns = _read_panel(input_data.returns_ref, "returns_panel", "returns_ref")
    out = relative_strength(
        returns,
        windows=input_data.windows,
        benchmark=input_data.benchmark,
        groups=input_data.groups,
    )
    score_ref = (
        publish_if_requested(
            _dated(out["score"]),
            kind="score_panel",
            run_id=input_data.run_id,
            name=input_data.name,
            producer="rank_relative_strength",
        )
        if input_data.run_id is not None or input_data.name is not None
        else None
    )
    rows: List[RelativeStrengthRow] = []
    for row in out["latest"][: input_data.top_n]:
        rows.append(
            RelativeStrengthRow(
                ticker=str(row["ticker"]),
                rank=None if row.get("rank") is None else int(row["rank"]),
                score=row.get("score"),
                group=row.get("group"),
                excess={str(w): row.get(f"excess_{w}") for w in input_data.windows},
                excess_vs_group={
                    str(w): row.get(f"excess_vs_group_{w}") for w in input_data.windows
                },
            )
        )
    score = out["score"].dropna(how="all")
    return RelativeStrengthResult(
        benchmark=str(out["benchmark"]),
        as_of=_day(score.index[-1]) if len(score) else None,
        n_names=len(out["latest"]),
        rows=rows,
        score_ref=score_ref,
        warnings=list(out["warnings"]),
    )


# ── normalize_score_panel ────────────────────────────────────────────────


def normalize_score_panel(input_data: NormalizeScoresInput) -> NormalizeScoresResult:
    scores = _read_panel(input_data.scores_ref, "score_panel", "scores_ref")
    exposures = (
        _panels(input_data.exposure_refs, "exposure_refs")
        if input_data.exposure_refs
        else None
    )
    out = normalize_scores(
        scores,
        steps=input_data.steps,
        groups=input_data.groups,
        exposures=exposures,
        winsor_limits=(input_data.winsor_lower, input_data.winsor_upper),
    )
    ref = _publish_scores(
        out["scores"], input_data.run_id, input_data.name, "normalize_score_panel"
    )
    diagnostics = out.get("diagnostics", {}) or {}
    result = out["scores"]
    return NormalizeScoresResult(
        ref=ref,
        steps=list(out["steps"]),
        n_dates=int(result.dropna(how="all").shape[0]),
        n_names=int(result.dropna(axis=1, how="all").shape[1]),
        exposure_correlation={
            str(k): _num(v)
            for k, v in (diagnostics.get("exposure_correlation") or {}).items()
        },
        group_r2=_num(diagnostics.get("group_r2")),
        n_nan_introduced=int(diagnostics.get("n_nan_introduced", 0) or 0),
        warnings=list(out["warnings"]),
    )


# ── combine_factor_scores ────────────────────────────────────────────────


def combine_factor_scores(input_data: CombineScoresInput) -> CombineScoresResult:
    panels = _panels(input_data.factors, "factors")
    out = combine_scores(
        panels,
        weights=input_data.weights,
        standardize=input_data.standardize,
        missing=input_data.missing,
        explain_date=input_data.explain_date,
        top_n=input_data.top_n,
    )
    ref = _publish_scores(
        out["composite"], input_data.run_id, input_data.name, "combine_factor_scores"
    )
    breakdown = out.get("breakdown") or {}
    return CombineScoresResult(
        ref=ref,
        weights={str(k): float(v) for k, v in out["weights"].items()},
        explain_date=_day(breakdown.get("date")),
        rows=[
            CompositeRow(
                ticker=str(row["ticker"]),
                rank=int(row["rank"]),
                composite=row.get("composite"),
                contributions={
                    str(k): v for k, v in (row.get("contributions") or {}).items()
                },
            )
            for row in breakdown.get("rows", [])
        ],
        factor_correlations={
            str(k): _num(v) for k, v in (out.get("factor_correlations") or {}).items()
        },
        warnings=list(out["warnings"]),
    )


# ── evaluate_factor_panel ────────────────────────────────────────────────


def evaluate_factor_panel(input_data: EvaluateFactorInput) -> EvaluateFactorResult:
    scores = _read_panel(input_data.scores_ref, "score_panel", "scores_ref")
    returns = _read_panel(input_data.returns_ref, "returns_panel", "returns_ref")
    out = evaluate_factor(
        scores,
        returns,
        horizon=input_data.horizon,
        n_quantiles=input_data.n_quantiles,
        method=input_data.method,
        groups=input_data.groups,
        min_names=input_data.min_names,
        alpha=input_data.alpha,
    )
    series_ref = None
    if input_data.run_id is not None or input_data.name is not None:
        series = out.get("ic_series")
        if series is None or len(series) == 0:
            raise ValidationError(
                "evaluate_factor_panel: no date had enough names to compute an "
                "IC, so there is no series to publish. Lower min_names or "
                "widen the universe."
            )
        series = series.copy()
        series.index = pd.DatetimeIndex(series.index)
        series.name = "ic"
        series_ref = publish_if_requested(
            series,
            kind="analytic_series",
            run_id=input_data.run_id,
            name=input_data.name,
            producer="evaluate_factor_panel",
        )
    return EvaluateFactorResult(
        n_dates=int(out.get("n_dates", 0) or 0),
        n_names=_num(out.get("n_names")),
        ic_mean=out.get("ic_mean"),
        ic_std=out.get("ic_std"),
        icir=out.get("icir"),
        icir_annualized=out.get("icir_annualized"),
        ic_t_stat=out.get("ic_t_stat"),
        ic_p_value=out.get("ic_p_value"),
        hit_rate=out.get("hit_rate"),
        beats_null=out.get("beats_null"),
        quantile_returns=[
            QuantileReturn(
                quantile=int(q["quantile"]),
                mean_forward_return=q.get("mean_forward_return"),
            )
            for q in out.get("quantile_returns", [])
        ],
        long_short_mean=out.get("long_short_mean"),
        long_short_t_stat=out.get("long_short_t_stat"),
        monotonicity=out.get("monotonicity"),
        top_quantile_turnover=out.get("top_quantile_turnover"),
        ic_by_group=(
            {str(k): _num(v) for k, v in out["ic_by_group"].items()}
            if out.get("ic_by_group") is not None
            else None
        ),
        ic_series_ref=series_ref,
        warnings=list(out["warnings"]),
    )


# ── run_fama_macbeth ─────────────────────────────────────────────────────


def run_fama_macbeth(input_data: FamaMacBethInput) -> FamaMacBethResult:
    characteristics = _panels(input_data.characteristics, "characteristics")
    returns = _read_panel(input_data.returns_ref, "returns_panel", "returns_ref")
    out = fama_macbeth(
        characteristics,
        returns,
        horizon=input_data.horizon,
        standardize=input_data.standardize,
        nw_lag=input_data.nw_lag,
        min_names=input_data.min_names,
    )
    return FamaMacBethResult(
        premia=[
            {
                "name": str(p["name"]),
                "mean": p.get("mean"),
                "t_stat": p.get("t_stat"),
                "p_value": p.get("p_value"),
                "n_dates": int(p.get("n_dates", 0) or 0),
            }
            for p in out.get("premia", [])
        ],
        mean_r2=out.get("mean_r2"),
        n_dates=int(out.get("n_dates", 0) or 0),
        median_names=_num(out.get("median_names")),
        warnings=list(out["warnings"]),
    )


# ── run_event_study ──────────────────────────────────────────────────────


def run_event_study(input_data: EventStudyInput) -> EventStudyResult:
    returns = _read_panel(input_data.returns_ref, "returns_panel", "returns_ref")
    out = event_study(
        returns,
        events=[(e.ticker, e.date) for e in input_data.events],
        benchmark=input_data.benchmark,
        model=input_data.model,
        estimation_window=(input_data.estimation_start, input_data.estimation_end),
        event_window=(input_data.event_start, input_data.event_end),
        min_estimation=input_data.min_estimation,
    )
    caar = {int(c["day"]): c.get("value") for c in out.get("caar", [])}
    return EventStudyResult(
        model=input_data.model,
        benchmark=str(out.get("benchmark", input_data.benchmark or "equal_weight")),
        n_events=int(out.get("n_events", 0) or 0),
        n_used=int(out.get("n_used", 0) or 0),
        car_mean=out.get("car_mean"),
        car_t_stat=out.get("car_t_stat"),
        car_bmp_t_stat=out.get("car_bmp_t_stat"),
        car_sign_test_p=out.get("car_sign_test_p"),
        days=[
            DayStat(
                day=int(a["day"]),
                mean_ar=a.get("mean_ar"),
                t_stat=a.get("t_stat"),
                caar=caar.get(int(a["day"])),
            )
            for a in out.get("aar", [])
        ],
        per_event=[
            EventCar(
                ticker=str(e["ticker"]), date=_day(e["date"]) or "", car=e.get("car")
            )
            for e in out.get("per_event", [])
        ],
        skipped=[
            SkippedEvent(
                ticker=str(s["ticker"]), date=str(s["date"]), reason=str(s["reason"])
            )
            for s in out.get("skipped", [])
        ],
        warnings=list(out["warnings"]),
    )


# ── the registry ─────────────────────────────────────────────────────────

TOOL_DEFS = [
    (
        "map_ticker_sectors",
        "Sector or industry of each ticker from the data provider, as the "
        "ticker -> group map the group-aware tools here take. It is today's "
        "classification, not point-in-time; unclassified names are left out, "
        "never pooled into 'Unknown', and taxonomies differ by provider.",
        MapTickerSectorsInput,
    ),
    (
        "compute_price_factors",
        "Price factors for every stock and date in a returns panel, each "
        "published as a score panel where higher is more attractive. The "
        "factors are 12-1 momentum, 1-month reversal, low volatility, low "
        "beta, residual momentum and 52-week-high proximity, and a date's "
        "score uses only returns up to that date.",
        PriceFactorsInput,
    ),
    (
        "rank_relative_strength",
        "Ranks a universe by return against a benchmark over several windows, "
        "and against each name's sector median when given a group map. "
        "Returns the excess per window for the top names and can publish the "
        "per-date score panel.",
        RelativeStrengthInput,
    ),
    (
        "normalize_score_panel",
        "Cleans a score panel within each date, publishing the result. The "
        "steps run in the order given: winsorize, z-score, rank, demean within "
        "sectors, or residualize on exposures such as beta; the result says "
        "how correlated it still is with each exposure and the groups.",
        NormalizeScoresInput,
    ),
    (
        "combine_factor_scores",
        "Weighted composite of several score panels, published as one score "
        "panel, with each top name's contribution from every factor. Each "
        "panel is standardized per date first, the contributions add up to "
        "the composite, and two factors close enough to double-count are "
        "flagged.",
        CombineScoresInput,
    ),
    (
        "evaluate_factor_panel",
        "Tests whether a score panel predicted forward stock returns, with a "
        "verdict against the null. Reports mean IC, ICIR, the Newey-West t "
        "and beats_null, quantile returns, the long-short spread, "
        "monotonicity, top-quantile turnover and IC by group, without "
        "building a dataset.",
        EvaluateFactorInput,
    ),
    (
        "run_fama_macbeth",
        "Fama-MacBeth regressions of forward stock returns on several "
        "characteristics at once. One cross-sectional regression per date, "
        "then each premium's average with its Newey-West t-statistic and the "
        "mean cross-sectional R^2.",
        FamaMacBethInput,
    ),
    (
        "run_event_study",
        "Abnormal stock returns around dates the caller supplies, such as "
        "earnings announcements. Reports the average abnormal return per "
        "day, the cumulative average, the CAR with cross-sectional, BMP and "
        "sign tests, each event's CAR and why any event was skipped.",
        EventStudyInput,
    ),
]

TOOL_DISPATCH = {
    "map_ticker_sectors": (map_ticker_sectors, MapTickerSectorsInput),
    "compute_price_factors": (compute_price_factors, PriceFactorsInput),
    "rank_relative_strength": (rank_relative_strength, RelativeStrengthInput),
    "normalize_score_panel": (normalize_score_panel, NormalizeScoresInput),
    "combine_factor_scores": (combine_factor_scores, CombineScoresInput),
    "evaluate_factor_panel": (evaluate_factor_panel, EvaluateFactorInput),
    "run_fama_macbeth": (run_fama_macbeth, FamaMacBethInput),
    "run_event_study": (run_event_study, EventStudyInput),
}

__all__ = [
    "TOOL_DEFS",
    "TOOL_DISPATCH",
    "combine_factor_scores",
    "compute_price_factors",
    "evaluate_factor_panel",
    "map_ticker_sectors",
    "normalize_score_panel",
    "rank_relative_strength",
    "run_event_study",
    "run_fama_macbeth",
]
