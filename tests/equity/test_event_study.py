"""Event studies on planted returns: a real jump is found, a placebo is not, a
market-driven move is not abnormal under the market model, skipped events
carry their reasons, clustering is warned about, bad inputs are refused."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.equity.event_study import event_study
from standard_quant_tools.error import ValidationError

N_DAYS = 700
N_NAMES = 40


def _returns(seed=0, noise=0.01):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=N_DAYS)
    market = rng.normal(0.0003, 0.01, N_DAYS)
    betas = np.linspace(0.5, 1.5, N_NAMES)
    eps = rng.normal(0.0, noise, (N_DAYS, N_NAMES))
    names = 0.0001 + market[:, None] * betas[None, :] + eps
    cols = [f"S{i:02d}" for i in range(N_NAMES)]
    frame = pd.DataFrame(names, index=idx, columns=cols)
    frame["MKT"] = market
    return frame, dict(zip(cols, betas)), rng


def _distinct_events(frame, rng, n=40):
    positions = rng.choice(np.arange(300, N_DAYS - 20), size=n, replace=False)
    tickers = rng.choice([c for c in frame.columns if c != "MKT"], size=n)
    return [(t, str(frame.index[p].date())) for t, p in zip(tickers, positions)]


def test_planted_jump_on_day_zero_is_found():
    frame, _, rng = _returns(1)
    events = _distinct_events(frame, rng)
    for t, d in events:
        frame.loc[pd.Timestamp(d), t] += 0.05
    out = event_study(frame, events, benchmark="MKT")
    assert out["n_events"] == 40 and out["n_used"] == 40 and not out["skipped"]
    assert out["car_mean"] == pytest.approx(0.05, abs=0.015)
    assert out["car_t_stat"] > 4 and out["car_bmp_t_stat"] > 4
    assert out["car_sign_test_p"] < 0.01
    day0 = next(a for a in out["aar"] if a["day"] == 0)
    assert day0["mean_ar"] == pytest.approx(0.05, abs=0.005)
    assert day0["t_stat"] > 10
    assert [a["day"] for a in out["aar"]] == list(range(-5, 6))
    assert out["caar"][-1]["value"] == pytest.approx(out["car_mean"], abs=1e-12)
    assert len(out["per_event"]) == 40
    assert not any("CLUSTERING" in w for w in out["warnings"])
    assert any("SURVIVORSHIP" in w for w in out["warnings"])


def test_placebo_dates_are_mostly_not_significant():
    significant = 0
    for seed in range(10):
        frame, _, rng = _returns(100 + seed)
        out = event_study(frame, _distinct_events(frame, rng), benchmark="MKT")
        if abs(out["car_t_stat"]) > 1.96:
            significant += 1
    assert significant <= 3


def test_market_model_recovers_beta_and_a_market_move_is_not_abnormal():
    frame, betas, rng = _returns(2)
    events = _distinct_events(frame, rng)
    for t, d in events:
        when = pd.Timestamp(d)
        frame.loc[when, "MKT"] += 0.05
        frame.loc[when, [c for c in betas]] += 0.05 * np.array(list(betas.values()))
    out = event_study(frame, events, benchmark="MKT", model="market")
    for e in out["per_event"]:
        assert e["beta"] == pytest.approx(betas[e["ticker"]], abs=0.1)
    day0 = next(a for a in out["aar"] if a["day"] == 0)
    assert abs(day0["mean_ar"]) < 0.005
    assert abs(out["car_mean"]) < 0.01
    # market-adjusted assumes beta = 1, so high-beta names look abnormal
    adj = event_study(frame, events, benchmark="MKT", model="market_adjusted")
    planted_excess = np.mean([0.05 * (betas[t] - 1.0) for t, _ in events])
    day0_adj = next(a for a in adj["aar"] if a["day"] == 0)
    assert day0_adj["mean_ar"] == pytest.approx(planted_excess, abs=0.005)
    assert adj["per_event"][0]["beta"] is None


def test_mean_adjusted_and_no_benchmark_warning():
    frame, _, rng = _returns(3)
    events = _distinct_events(frame, rng, n=10)
    out = event_study(frame.drop(columns="MKT"), events, model="mean_adjusted")
    assert out["n_used"] == 10
    assert any("equal-weight mean" in w for w in out["warnings"])


def test_skipped_events_carry_their_reasons():
    frame, _, _ = _returns(4)
    idx = frame.index
    frame.loc[idx[400], "S05"] = np.nan
    events = [
        ("NOPE", str(idx[400].date())),
        ("MKT", str(idx[400].date())),
        ("S01", "2010-01-01"),
        ("S01", "2040-01-01"),
        ("S02", str(idx[-3].date())),
        ("S03", str(idx[60].date())),
        ("S05", str(idx[402].date())),
        ("S06", str(idx[500].date())),
        ("S06", str(idx[500].date())),
    ]
    out = event_study(frame, events, benchmark="MKT")
    reasons = [s["reason"] for s in out["skipped"]]
    assert reasons[0].startswith("unknown ticker")
    assert reasons[1].startswith("unknown ticker") and "benchmark" in reasons[1]
    assert reasons[2] == "date outside panel"
    assert reasons[3] == "date outside panel"
    assert reasons[4] == "event window runs off the panel"
    assert reasons[5].startswith("insufficient estimation data")
    assert reasons[6] == "missing return inside the event window"
    assert reasons[7].startswith("duplicate event")
    assert out["n_used"] == 1 and out["n_events"] == 9
    assert out["car_t_stat"] is None
    assert [s["ticker"] for s in out["skipped"]][:3] == ["NOPE", "MKT", "S01"]


def test_weekend_event_maps_to_next_trading_day():
    frame, _, _ = _returns(5)
    saturday = pd.Timestamp("2022-06-04")
    assert saturday.day_of_week == 5
    out = event_study(frame, [("S01", "2022-06-04")], benchmark="MKT")
    assert out["per_event"][0]["day0"] == "2022-06-06"


@pytest.mark.parametrize("zone", ["UTC", "America/New_York", "Asia/Tokyo"])
def test_calendar_labels_preserve_local_days_on_zoned_panels(zone):
    frame, _, _ = _returns(5)
    events = [("S01", "2022-06-04"), ("S02", "2022-06-06")]
    expected = event_study(frame, events, benchmark="MKT")
    zoned = frame.tz_localize(zone)
    assert event_study(zoned, events, benchmark="MKT") == expected
    zoned.index += pd.Timedelta(hours=16)
    assert event_study(zoned, events, benchmark="MKT") == expected


@pytest.mark.parametrize("date", ["NaT", "", None, pd.NaT, "2022-06-06T16:35-04:00"])
def test_missing_or_intraday_events_are_refused_before_window_lookup(date):
    frame, _, _ = _returns()
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        event_study(frame, [("S01", date)], benchmark="MKT", event_window=(-3, -1))


def test_two_bars_on_one_day_cannot_be_two_sessions():
    frame, _, _ = _returns()
    extra = frame.iloc[[357]].copy()
    extra.index += pd.Timedelta(minutes=30)
    with pytest.raises(ValidationError, match="one daily return"):
        event_study(pd.concat([frame, extra]).sort_index(), [("S01", "2022-06-06")])


@pytest.mark.parametrize(
    "model,benchmark", [("market", "MKT"), ("market_adjusted", None)]
)
def test_runtime_reports_resolved_day_and_fitted_beta(
    tmp_path, monkeypatch, model, benchmark
):
    from standard_quant_tools.agent.runtimes import handoff, resolve

    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    frame, _, _ = _returns(5)
    events = [("S01", "2022-06-04")]
    expected = event_study(frame, events, benchmark=benchmark, model=model)[
        "per_event"
    ][0]
    ref = handoff.publish(
        frame, kind="returns_panel", run_id="study_calendar", name="returns"
    )
    result = resolve("equity").dispatch(
        "run_event_study",
        {
            "returns_ref": ref,
            "events": [{"ticker": "S01", "date": "2022-06-04"}],
            "benchmark": benchmark,
            "model": model,
        },
    )
    assert result["benchmark"] == (benchmark or "equal_weight")
    [row] = result["per_event"]
    assert row["date"] == "2022-06-04"
    assert row["day0"] == "2022-06-06"
    assert row["car"] == pytest.approx(expected["car"])
    assert row["beta"] == pytest.approx(expected["beta"])


def test_clustering_warning_counts_shared_dates():
    frame, _, rng = _returns(6)
    d1, d2 = str(frame.index[450].date()), str(frame.index[520].date())
    events = [(f"S{i:02d}", d1) for i in range(6)] + [
        (f"S{i:02d}", d2) for i in range(3)
    ]
    events += [("S20", str(frame.index[600].date()))]
    out = event_study(frame, events, benchmark="MKT")
    msg = next(w for w in out["warnings"] if "CLUSTERING" in w)
    assert "9 of 10" in msg and "on 2 date(s)" in msg and f"6 on {d1}" in msg


def test_deterministic():
    frame, _, rng = _returns(7)
    events = _distinct_events(frame, rng, n=15)
    a = event_study(frame, events, benchmark="MKT")
    b = event_study(frame, events, benchmark="MKT")
    assert a == b


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"estimation_window": (-250, -3)}, "does not end before"),
        ({"estimation_window": (-30, -250)}, "starts after"),
        ({"benchmark": "SPY"}, "benchmark"),
        ({"model": "fama_french"}, "model"),
        ({"min_estimation": 2}, "min_estimation"),
        ({"min_estimation": 500}, "longer than"),
    ],
)
def test_refusals(kwargs, match):
    frame, _, _ = _returns(8)
    base = {"benchmark": "MKT"}
    base.update(kwargs)
    with pytest.raises(ValidationError, match=match):
        event_study(frame, [("S01", "2022-06-06")], **base)


def test_refuses_bad_panel():
    frame, _, _ = _returns(9)
    with pytest.raises(ValidationError, match="ascending"):
        event_study(frame.iloc[::-1], [("S01", "2022-06-06")], benchmark="MKT")
