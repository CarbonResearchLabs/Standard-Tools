"""Versioned forecasts and releases through registered point-in-time panels."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import handoff
from standard_quant_tools.data.factory import DataFactory
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.dataset.builder import (
    build_dataset,
    dataset_spec_hash,
)
from standard_quant_tools.modeling.features import FeatureContext, get_feature
from standard_quant_tools.modeling.features.fundamental import DILUTED_EPS
from standard_quant_tools.modeling.specs import DatasetSpec

from .conftest import make_ohlcv, make_provider_mock


def _filings():
    return pd.DataFrame(
        {
            "entity": ["AAA", "AAA", "AAA"],
            "event_time": pd.to_datetime(["2021-12-31", "2021-12-31", "2022-03-31"]),
            "available_time": pd.to_datetime(
                ["2022-01-11 12:00", "2022-01-18", "2022-04-08"], format="mixed"
            ),
            DILUTED_EPS: [1.5, 1.25, 2.5],
        }
    )


def _estimates():
    dates = pd.to_datetime(
        [
            "2022-01-03 10:00",
            "2022-01-06 11:00",
            "2022-01-11 12:00",
            "2022-01-12",
            "2022-04-07",
            "2022-04-08 09:00",
            "2022-04-12",
        ],
        format="mixed",
    )
    return pd.DataFrame(
        {
            "entity": ["AAA"] * len(dates),
            "event_time": dates - pd.Timedelta(hours=1),
            "available_time": dates,
            "period_end": pd.to_datetime(["2021-12-31"] * 4 + ["2022-03-31"] * 3),
            "consensus_eps": [1.0, 1.1, 10.0, 20.0, 2.0, 3.0, 4.0],
        }
    )


def _register(path, frame, name):
    path = path / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    ref, _ = handoff.publish_external(
        str(path), kind="event_panel", run_id="eps_vintage", name=name
    )
    return ref


def _spec(tmp_path, filings, estimates=None, **options):
    return DatasetSpec(
        **{
            "universe": ["AAA"],
            "start": "2022-01-03",
            "end": "2022-05-31",
            "features": [
                {"id": f"fundamental.{n}", "alias": n}
                for n in (
                    "release_age_days",
                    "eps_revision",
                    "eps_surprise",
                    "eps_estimate_revision",
                )
            ],
            "target": {"horizon": 1},
            "missing": {"policy": "keep"},
            "pit_source": _register(tmp_path, filings, "filings"),
            "estimate_source": (
                _register(tmp_path, estimates, "estimates")
                if estimates is not None
                else None
            ),
            **options,
        }
    )


@pytest.fixture
def provider(monkeypatch):
    mock = make_provider_mock(lambda symbol: make_ohlcv(symbol, 107))
    monkeypatch.setattr(DataFactory, "get_provider", lambda *a, **k: mock)
    return mock


def test_estimates_are_strictly_pre_disclosure_and_first_eps_is_frozen(
    tmp_path, provider
):
    spec = _spec(tmp_path, _filings(), _estimates())
    round_trip = DatasetSpec.model_validate_json(spec.model_dump_json())
    assert dataset_spec_hash(spec) == dataset_spec_hash(round_trip)
    built = build_dataset(spec)
    rows = built["panel"].set_index("date")
    assert pd.isna(rows.loc["2022-01-11", "eps_surprise"])
    assert rows.loc["2022-01-12", "eps_surprise"] == pytest.approx(0.4)
    assert rows.loc["2022-01-12", "release_age_days"] == pytest.approx(0.5)
    assert rows.loc["2022-01-12", "eps_estimate_revision"] == pytest.approx(0.1)
    assert pd.isna(rows.loc["2022-01-18", "eps_revision"])
    assert rows.loc["2022-01-19", "eps_revision"] == pytest.approx(-0.25)
    assert rows.loc["2022-01-19", "eps_surprise"] == pytest.approx(0.4)
    assert rows.loc["2022-01-19", "release_age_days"] == 0.0
    assert rows.loc["2022-04-11", "eps_surprise"] == pytest.approx(0.5)
    assert pd.isna(rows.loc["2022-04-11", "eps_revision"])
    assert "estimates" in str(built["temporal_bundle"])
    scored = build_dataset(spec, include_target=False)["panel"].set_index("date")
    pd.testing.assert_frame_equal(
        scored.loc[rows.index, built["feature_ids"]], rows[built["feature_ids"]]
    )


@pytest.mark.parametrize(
    "policy,day", [("next_day", "2022-04-11"), ("same_day", "2022-04-08")]
)
def test_same_day_forecast_without_order_never_changes_surprise(
    tmp_path, provider, policy, day
):
    estimates = _estimates()
    estimates.loc[5, "available_time"] = pd.Timestamp("2022-04-08")
    estimates.loc[5, "event_time"] = pd.Timestamp("2022-04-08")
    spec = _spec(tmp_path, _filings(), estimates, pit_date_stamps=policy)
    rows = build_dataset(spec)["panel"].set_index("date")
    assert rows.loc[day, "eps_surprise"] == pytest.approx(0.5)


def test_surprise_keeps_period_and_entity_separate_and_expires():
    forecasts = _estimates().iloc[:2]
    other = pd.concat(
        [
            forecasts.assign(entity="BBB", consensus_eps=99.0),
            forecasts.assign(period_end=pd.Timestamp("2021-09-30"), consensus_eps=33.0),
        ]
    )
    fn = get_feature("fundamental.eps_surprise").fn
    context = FeatureContext(
        estimate_records=pd.concat([forecasts, other]).reset_index(drop=True)
    )
    result = fn(_filings(), context)
    assert result.value.iloc[0] == pytest.approx(0.4)
    assert pd.isna(result.value.iloc[1])
    assert fn(_filings(), context, max_estimate_age_days=2).value.isna().all()


@pytest.mark.parametrize("policy", ["next_day", "same_day"])
def test_revisions_follow_the_surprise_cutoff_for_a_dated_filing(policy):
    estimates = _estimates()
    # Give the April 7 estimate a predecessor for the same fiscal period.
    estimates.loc[3, "period_end"] = pd.Timestamp("2022-03-31")
    estimates.loc[3, "consensus_eps"] = 1.75
    context = FeatureContext(estimate_records=estimates, pit_date_stamps=policy)
    result = get_feature("fundamental.eps_estimate_revision").fn(_filings(), context)
    # April 8 at 09:00 is on the filing date, with no known ordering.
    assert result.iloc[-1].value == pytest.approx(0.25)
    expected = "2022-04-08" if policy == "next_day" else "2022-04-07"
    assert result.iloc[-1].available_time == pd.Timestamp(expected)
    surprise = get_feature("fundamental.eps_surprise").fn(_filings(), context)
    assert surprise.iloc[-1].value == pytest.approx(0.5)


def test_timed_disclosure_excludes_simultaneous_revision_but_keeps_prior_one():
    estimates = _estimates().iloc[:3].copy()
    estimates.loc[1, "available_time"] = pd.Timestamp("2022-01-11 11:59:59")
    context = FeatureContext(estimate_records=estimates)
    fn = get_feature("fundamental.eps_estimate_revision").fn
    revisions = fn(_filings(), context)
    assert len(revisions) == 2
    assert revisions.iloc[-1].value == pytest.approx(0.1)


def test_unavailable_estimates_fail_before_bars(tmp_path, provider):
    spec = _spec(tmp_path, _filings())
    with pytest.raises(ValidationError, match="estimate_source"):
        build_dataset(spec)
    ref = _register(tmp_path, _estimates().drop(columns="period_end"), "estimates")
    with pytest.raises(ValidationError, match="period_end"):
        build_dataset(spec.model_copy(update={"estimate_source": ref}))
    provider.get_ohlcv.assert_not_called()
    provider.get_ohlcv_async.assert_not_called()


@pytest.mark.parametrize(
    "column,value",
    [
        ("consensus_eps", np.inf),
        ("consensus_eps", np.nan),
        ("period_end", pd.NaT),
    ],
)
def test_invalid_estimate_is_refused(column, value):
    estimates = _estimates()
    estimates.loc[1, column] = value
    context = FeatureContext(estimate_records=estimates)
    with pytest.raises(ValidationError, match=column):
        get_feature("fundamental.eps_surprise").fn(_filings(), context)


def test_simultaneous_versions_are_ambiguous():
    forecasts = _estimates()
    context = FeatureContext(
        estimate_records=pd.concat([forecasts, forecasts.iloc[:1]], ignore_index=True)
    )
    with pytest.raises(ValidationError, match="Ambiguous"):
        get_feature("fundamental.eps_surprise").fn(_filings(), context)


def test_timed_release_joins_an_unzoned_fiscal_period_on_its_actual_instant():
    filings = _filings().iloc[:1].copy()
    filings["available_time"] = filings.available_time.dt.tz_localize("UTC")
    forecasts = _estimates().iloc[:2].copy()
    forecasts["available_time"] = forecasts.available_time.dt.tz_localize("UTC")
    context = FeatureContext(estimate_records=forecasts)
    result = get_feature("fundamental.eps_surprise").fn(filings, context)
    assert result.value.iloc[0] == pytest.approx(0.4)


def test_later_events_cannot_modify_earlier_estimate_changes():
    fn = get_feature("fundamental.eps_estimate_revision").fn
    prefix = fn(
        _filings().iloc[:0], FeatureContext(estimate_records=_estimates().iloc[:2])
    )
    full = fn(_filings(), FeatureContext(estimate_records=_estimates()))
    pd.testing.assert_frame_equal(prefix, full.iloc[:2])
