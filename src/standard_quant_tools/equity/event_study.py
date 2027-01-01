"""
A short-horizon event study on daily returns: abnormal returns around each
event, their average by event day, cumulative abnormal returns, and the
tests that say whether the average is distinguishable from zero.

EVENT TIME. Day 0 is the first trading day of the returns panel on or after
the event's date, so an announcement on a Saturday is day 0 on Monday.
The dates are local calendar labels. Map timed announcements to their
intended sessions before calling this daily study. The
estimation window `(e0, e1)` and the event window `(w0, w1)` are trading-day
offsets from day 0, both ends inclusive, and the estimation window must end
before the event window starts -- an estimation window that overlaps the
event lets the event shape its own "normal" return.

NORMAL RETURN, by `model`, fitted on the estimation window's days with both
the name's and the benchmark's return present:

    market           AR_t = r_t - (a + b m_t),   a, b the OLS fit of r on m
    mean_adjusted    AR_t = r_t - mean(r over the estimation window)
    market_adjusted  AR_t = r_t - m_t            (nothing estimated)

with s the estimation residual standard deviation (ddof = 2 for the market
model, 1 otherwise). The benchmark is a column of `returns` (left out of the
names an event may name), or with None the equal-weight mean of every
column -- which includes the event firms themselves, and is warned about.

THE STATISTICS. With N events used, L = w1 - w0 + 1 event days and
CAR_i = sum of AR_i over the event window:

    AAR_t        mean_i AR_i,t,   t = AAR_t / (sd_i(AR_i,t) / sqrt N)
    CAAR_t       running sum of AAR up to day t
    car_t_stat   mean(CAR) / (sd(CAR) / sqrt N)             (cross-sectional)
    BMP          SCAR_i = CAR_i / (s_i sqrt(V_i)),
                 t = mean(SCAR) / (sd(SCAR) / sqrt N)
    sign test    two-sided binomial p of #(CAR > 0) out of #(CAR != 0) vs 1/2

Boehmer, Musumeci and Poulsen (1991) standardize each CAR by its own
estimation-period standard deviation and then use the CROSS-SECTIONAL
dispersion of the standardized CARs, so an event that raises volatility
does not inflate the test the way a time-series variance would. V_i carries
the forecast-error adjustment for the parameters that were estimated (the
Campbell-Lo-MacKinlay form, always applied, not optional):

    market           V = L + L^2 / T + (sum_event m - L mean_est m)^2 / sum_est (m - mean_est m)^2
    mean_adjusted    V = L + L^2 / T
    market_adjusted  V = L

T the estimation days used. With a 200-day estimation window the adjustment
moves the BMP statistic by about 1-3%.

THE LIMITS, IN THE WARNINGS. Events that share a calendar day 0 have
cross-correlated abnormal returns (the same day's market news is in all of
them), and every t-statistic here assumes they are independent, so
clustered events overstate significance; the count is given. And the panel
holds the names that are in it: a firm that was delisted after its event,
or never made it into the panel, is not in the sample, which is
survivorship and biases the average towards survivors.

An event is SKIPPED, with its reason, never dropped silently: an unknown
ticker, a date outside the panel, an event window that runs off the panel,
a missing return inside the event window, too few estimation days, or a
repeat of an event already in the list.

Refused, naming the argument: a panel that is not a wide frame on an
ascending DatetimeIndex, a benchmark that is not a column, an unknown
model, windows that are not (start <= end), an estimation window that does
not end before the event window starts, and a `min_estimation` below 3 or
longer than the estimation window.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from standard_quant_tools._blas import single_threaded_blas
from standard_quant_tools.equity.normalize import _check_panel
from standard_quant_tools.error import ValidationError

__all__ = ["event_study"]

_MODELS = ("market", "mean_adjusted", "market_adjusted")


def _window(value: Any, name: str) -> Tuple[int, int]:
    try:
        start, end = value
        start_i, end_i = int(start), int(end)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"{name}={value!r} is not a (start, end) pair of trading-day offsets."
        ) from exc
    if start_i != start or end_i != end:
        raise ValidationError(f"{name}={value!r} must hold whole numbers of days.")
    if start_i > end_i:
        raise ValidationError(
            f"{name}={value!r} starts after it ends. Pass (start, end) with "
            "start <= end, e.g. (-5, 5)."
        )
    return start_i, end_i


def _t(values: np.ndarray) -> Optional[float]:
    n = values.size
    if n < 2:
        return None
    sd = float(np.std(values, ddof=1))
    if not sd > 0.0:
        return None
    return float(np.mean(values)) / (sd / math.sqrt(n))


def _event_day(ticker: str, date: Any) -> pd.Timestamp:
    """Read a local date label without shifting it across a UTC boundary."""
    try:
        when = pd.Timestamp(date)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(
            f"Invalid event date {date!r} for {ticker!r}. Pass YYYY-MM-DD."
        ) from exc
    if pd.isna(when) or isinstance(date, (int, float, np.number)):
        raise ValidationError(
            f"Invalid event date {date!r} for {ticker!r}. Pass YYYY-MM-DD."
        )
    local = when.tz_localize(None)
    if local != local.normalize():
        raise ValidationError(
            f"Event date {date!r} for {ticker!r} includes a time. Choose the "
            "appropriate trading session for the announcement and pass YYYY-MM-DD."
        )
    return local


def event_study(
    returns: pd.DataFrame,
    events: Sequence[Tuple[str, str]],
    benchmark: Optional[str] = None,
    model: Literal["market", "mean_adjusted", "market_adjusted"] = "market",
    estimation_window: Tuple[int, int] = (-250, -30),
    event_window: Tuple[int, int] = (-5, 5),
    min_estimation: int = 100,
    *,
    include_paths: bool = False,
) -> Dict[str, Any]:
    """
    Abnormal returns around `events` ((ticker, date) pairs) in a wide
    panel of simple daily `returns` (ascending DatetimeIndex, a column per
    ticker, decimals).

    Returns `n_events`, `n_used`, `skipped` ([{ticker, date, reason}]),
    `aar` ([{day, mean_ar, t_stat}]), `caar` ([{day, value}]), `car_mean`,
    `car_t_stat`, `car_bmp_t_stat`, `car_sign_test_p`, `per_event`
    ([{ticker, date, day0, car, beta}], beta the
    market model's estimate, None for the other models), `model`, `benchmark` and `warnings`. A
    statistic that needs two or more events, or dispersion, is None
    without them. Set include_paths to retain individual daily abnormal
    returns for studies of several subwindows of the same event.
    """
    frame = _check_panel(returns, "returns")
    if model not in _MODELS:
        raise ValidationError(f"model={model!r} is not one of {list(_MODELS)}.")
    e0, e1 = _window(estimation_window, "estimation_window")
    w0, w1 = _window(event_window, "event_window")
    if e1 >= w0:
        raise ValidationError(
            f"estimation_window={estimation_window!r} does not end before "
            f"event_window={event_window!r} starts. The normal return must be "
            "estimated on days the event cannot have touched; end the "
            f"estimation window at {w0 - 1} or earlier."
        )
    if isinstance(min_estimation, bool) or not isinstance(
        min_estimation, (int, np.integer)
    ):
        raise ValidationError(
            f"min_estimation={min_estimation!r} is not a whole number."
        )
    if min_estimation < 3:
        raise ValidationError(
            f"min_estimation={min_estimation!r} is below 3: a market model "
            "needs at least three days to leave a residual to measure."
        )
    if min_estimation > e1 - e0 + 1:
        raise ValidationError(
            f"min_estimation={min_estimation} is longer than the estimation "
            f"window {estimation_window!r} ({e1 - e0 + 1} days), so no event "
            "could ever be used. Lower it or widen the window."
        )
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise ValidationError(
            "events must be a list of (ticker, date) pairs, e.g. "
            "[('AAPL', '2024-02-01')]."
        )

    warnings: List[str] = []
    if benchmark is not None:
        if benchmark not in frame.columns:
            raise ValidationError(
                f"benchmark={benchmark!r} is not a column of returns. Pass the "
                "name of the benchmark's return column, or None for the "
                "equal-weight mean of every column."
            )
        market = frame[benchmark].to_numpy(dtype=np.float64)
        names = frame.drop(columns=[benchmark])
    else:
        market = frame.mean(axis=1, skipna=True).to_numpy(dtype=np.float64)
        names = frame
        warnings.append(
            "No benchmark was given, so the market return is the equal-weight "
            "mean of every column -- the event firms included. Each event "
            f"firm is 1/{frame.shape[1]} of its own benchmark, which shrinks "
            "its abnormal return by about that share; pass a benchmark column "
            "for a market the events cannot move."
        )

    # Use the same local calendar as the published returns. A UTC conversion
    # can put a session in the preceding day, and a timestamp at the close
    # still labels that day's return.
    index = frame.index.tz_localize(None).normalize()
    if index.has_duplicates:
        raise ValidationError(
            "event_study requires one daily return per date. Aggregate intraday "
            "returns to trading sessions before choosing event windows."
        )
    n_days = len(index)
    L = w1 - w0 + 1
    days = list(range(w0, w1 + 1))

    skipped: List[Dict[str, Any]] = []
    used: List[Dict[str, Any]] = []
    seen = set()

    for raw in events:
        try:
            ticker, date = raw
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"events contains {raw!r}, which is not a (ticker, date) pair."
            ) from exc
        when = _event_day(ticker, date)
        record = {"ticker": str(ticker), "date": str(when.date())}

        def skip(reason: str) -> None:
            skipped.append({**record, "reason": reason})

        if ticker not in names.columns:
            skip(
                "unknown ticker: not a column of returns"
                + (" (it is the benchmark)" if ticker == benchmark else "")
            )
            continue
        if n_days == 0 or when < index[0] or when > index[-1]:
            skip("date outside panel")
            continue
        t0 = int(index.searchsorted(when, side="left"))
        key = (str(ticker), t0)
        if key in seen:
            skip("duplicate event: same ticker and day 0 as an earlier event")
            continue
        if t0 + w0 < 0 or t0 + w1 >= n_days:
            skip("event window runs off the panel")
            continue
        r = names[ticker].to_numpy(dtype=np.float64)
        r_event = r[t0 + w0 : t0 + w1 + 1]
        m_event = market[t0 + w0 : t0 + w1 + 1]
        if np.isnan(r_event).any() or (
            model != "mean_adjusted" and np.isnan(m_event).any()
        ):
            skip("missing return inside the event window")
            continue
        lo = max(0, t0 + e0)
        hi = t0 + e1 + 1
        if hi <= lo:
            skip(
                f"insufficient estimation data: the estimation window lies wholly "
                f"before the panel starts (need {min_estimation} days)"
            )
            continue
        r_est = r[lo:hi]
        m_est = market[lo:hi]
        ok = ~np.isnan(r_est)
        if model != "mean_adjusted":
            ok &= ~np.isnan(m_est)
        T = int(ok.sum())
        if T < min_estimation:
            skip(
                f"insufficient estimation data: {T} usable day(s), need "
                f"{min_estimation}"
            )
            continue
        r_est, m_est = r_est[ok], m_est[ok]

        if model == "market":
            m_mean = float(m_est.mean())
            m_dev = m_est - m_mean
            sxx = float(np.sum(m_dev * m_dev))
            if not sxx > 0.0:
                skip("insufficient estimation data: the benchmark did not move")
                continue
            with single_threaded_blas():
                beta = float(np.dot(m_dev, r_est - r_est.mean())) / sxx
            alpha = float(r_est.mean()) - beta * m_mean
            resid = r_est - alpha - beta * m_est
            s = math.sqrt(float(np.sum(resid * resid)) / (T - 2))
            ar = r_event - alpha - beta * m_event
            V = L + L * L / T + (float(m_event.sum()) - L * m_mean) ** 2 / sxx
        elif model == "mean_adjusted":
            mu = float(r_est.mean())
            s = float(np.std(r_est, ddof=1))
            ar = r_event - mu
            V = L + L * L / T
            beta = None
        else:
            s = float(np.std(r_est - m_est, ddof=1))
            ar = r_event - m_event
            V = float(L)
            beta = None
        seen.add(key)
        used.append(
            {
                **record,
                "day0": str(index[t0].date()),
                "ar": ar,
                "car": float(ar.sum()),
                "scar": (float(ar.sum()) / (s * math.sqrt(V))) if s > 0 else np.nan,
                "beta": beta,
            }
        )

    n_used = len(used)
    result: Dict[str, Any] = {
        "n_events": len(events),
        "n_used": n_used,
        "skipped": skipped,
        "aar": [],
        "caar": [],
        "car_mean": None,
        "car_t_stat": None,
        "car_bmp_t_stat": None,
        "car_sign_test_p": None,
        "per_event": [
            {
                "ticker": u["ticker"],
                "date": u["date"],
                "day0": u["day0"],
                "car": u["car"],
                "beta": u["beta"],
                **({"abnormal_returns": u["ar"].tolist()} if include_paths else {}),
            }
            for u in used
        ],
        "model": model,
        "benchmark": benchmark,
        "warnings": warnings,
    }
    if skipped:
        reasons: Dict[str, int] = {}
        for s_ in skipped:
            head = s_["reason"].split(":")[0]
            reasons[head] = reasons.get(head, 0) + 1
        warnings.append(
            f"{len(skipped)} of {len(events)} event(s) were skipped: "
            + ", ".join(f"{k} ({v})" for k, v in sorted(reasons.items()))
            + ". Each is listed in `skipped` with its reason."
        )
    warnings.append(
        "SURVIVORSHIP: only names that are columns of this panel can be "
        "studied, and only events whose windows the panel covers. A firm "
        "delisted after its event (often the worst outcomes) or missing from "
        "the panel is not in the sample, so the averages lean towards "
        "survivors."
    )
    if n_used == 0:
        warnings.append("No event could be used, so there are no statistics.")
        return result

    ar_matrix = np.vstack([u["ar"] for u in used])
    aar = ar_matrix.mean(axis=0)
    result["aar"] = [
        {"day": d, "mean_ar": float(aar[j]), "t_stat": _t(ar_matrix[:, j])}
        for j, d in enumerate(days)
    ]
    caar = np.cumsum(aar)
    result["caar"] = [{"day": d, "value": float(caar[j])} for j, d in enumerate(days)]
    cars = np.array([u["car"] for u in used])
    result["car_mean"] = float(cars.mean())
    result["car_t_stat"] = _t(cars)
    scars = np.array([u["scar"] for u in used])
    scars = scars[~np.isnan(scars)]
    result["car_bmp_t_stat"] = _t(scars)
    nonzero = cars[cars != 0.0]
    if nonzero.size:
        result["car_sign_test_p"] = float(
            stats.binomtest(int((nonzero > 0).sum()), int(nonzero.size), 0.5).pvalue
        )
    if n_used < 2:
        warnings.append(
            "Only one event was used: a cross-sectional t-statistic needs two "
            "or more, so the t-statistics are None."
        )

    day0_counts: Dict[str, int] = {}
    for u in used:
        day0_counts[u["day0"]] = day0_counts.get(u["day0"], 0) + 1
    clustered = {d: c for d, c in day0_counts.items() if c > 1}
    if clustered:
        n_clustered = sum(clustered.values())
        worst = max(clustered.items(), key=lambda kv: (kv[1], kv[0]))
        warnings.append(
            f"EVENT-DATE CLUSTERING: {n_clustered} of {n_used} used event(s) "
            f"share a day 0 with another event, on {len(clustered)} date(s) "
            f"(most: {worst[1]} on {worst[0]}). Their abnormal returns carry "
            "the same day's news and are cross-correlated, while every "
            "t-statistic here treats them as independent, so significance is "
            "overstated. Consider a calendar-time portfolio for those dates."
        )
    return result
