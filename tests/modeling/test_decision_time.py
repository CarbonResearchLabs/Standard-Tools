"""Historical decisions and the final price each training label observes."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from pydantic import ValidationError as SpecError

from standard_quant_tools.data.factory import DataFactory
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.dataset.builder import (
    build_dataset,
    dataset_spec_hash,
)
from standard_quant_tools.modeling.dataset.lags import lag_column_name
from standard_quant_tools.modeling.dataset.membership import (
    aligned_returns,
    membership_periods,
)
from standard_quant_tools.modeling.dataset.point_in_time import (
    asof_join,
    stamped_by_date,
)
from standard_quant_tools.modeling.dataset.target import (
    build_label_end_dates,
    build_target,
)
from standard_quant_tools.modeling.features import FeatureContext, get_feature
from standard_quant_tools.modeling.features.schedule import refit_mask
from standard_quant_tools.modeling.specs import DatasetSpec, TargetSpec
from standard_quant_tools.modeling.validation.walk_forward import label_overlap_mask

from .conftest import make_ohlcv, make_provider_mock


def _spec(**options):
    return DatasetSpec(
        **{
            "universe": ["AAA", "BBB", "CCC"],
            "start": "2022-01-01",
            "end": "2022-08-31",
            "features": [{"id": "market.intraday_return"}],
            "target": {"horizon": 1},
            **options,
        }
    )


def _event(symbol, day, member=True, known=None):
    return dict(
        entity=symbol, effective_time=day, available_time=known or day, member=member
    )


def _mock(monkeypatch, frames):
    provider = make_provider_mock(
        lambda symbol: frames.get(symbol, make_ohlcv("SPY", 100))
    )
    monkeypatch.setattr(DataFactory, "get_provider", lambda *a, **k: provider)


def test_later_timed_record_cannot_release_another_symbols_filing_early():
    p = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-02", "2024-01-03", "2024-01-05 10:00"], format="mixed"
            ),
            "entity": ["A", "A", "B"],
        }
    )
    r = pd.DataFrame(
        {
            "entity": ["A", "B"],
            "event_time": ["2024-01-01", "2024-01-01"],
            "available_time": ["2024-01-02", "2024-01-05 10:00"],
            "x": [1.0, 2.0],
        }
    )
    assert stamped_by_date(r["available_time"].iloc[:1])
    assert not stamped_by_date(r["available_time"])
    assert not stamped_by_date(r["available_time"].iloc[::-1])
    full = asof_join(p, r, fields=["x"])
    np.testing.assert_equal(full.x.to_numpy(), [np.nan, 1.0, 2.0])
    assert_frame_equal(full.iloc[:2], asof_join(p.iloc[:2], r.iloc[:1], fields=["x"]))
    assert asof_join(p, r, fields=["x"], date_stamps="same_day").x.iloc[0] == 1.0


@pytest.mark.parametrize("day", ["2024-03-10", "2024-11-03"])
def test_date_only_release_observes_source_calendar_midnight_across_dst(day):
    zoned = pd.Timestamp(day, tz="America/New_York")
    release = zoned + pd.DateOffset(days=1)
    p = pd.DataFrame({"date": [release - pd.Timedelta(minutes=1), release]})
    r = pd.DataFrame({"event_time": [zoned], "available_time": [zoned], "x": [4.0]})
    assert stamped_by_date(r["available_time"])
    assert not stamped_by_date(r["available_time"].dt.tz_convert("UTC"))
    out = asof_join(p, r, fields=["x"], by_entity=False)
    np.testing.assert_equal(out.x.to_numpy(), [np.nan, 4.0])


@pytest.mark.parametrize(
    "feature",
    ["network.avg_correlation", "network.neighbor_return", "factors.pca_loading"],
)
def test_refit_is_invariant_to_future_density(feature):
    index = pd.date_range("2024-01-02 09:30", periods=60, freq="2min").append(
        pd.date_range("2024-01-02 11:30", periods=100, freq="1min")
    )
    np.testing.assert_array_equal(
        refit_mask(index, 30, 4, "1m")[:60], refit_mask(index[:60], 30, 4, "1m")
    )
    np.testing.assert_array_equal(
        refit_mask(index, 30, 4)[:60], refit_mask(index[:60], 30, 4)
    )
    rng = np.random.default_rng(2)
    returns = pd.DataFrame(rng.normal(size=(len(index), 5)), index=index)
    fn = get_feature(feature).fn
    ctx = FeatureContext(interval="1m")
    assert_frame_equal(
        fn(returns, ctx, window=30, refit_every=4).iloc[:60],
        fn(returns.iloc[:60], ctx, window=30, refit_every=4),
        check_exact=True,
    )


@pytest.mark.parametrize(
    "type_,delay",
    [
        ("next_open_return", 1),
        ("next_open_to_close_return", 0),
        ("future_realized_variance", 0),
    ],
)
def test_tradable_labels_observe_only_the_declared_prices(type_, delay):
    index = pd.date_range("2024-01-01", periods=6, tz="UTC").delete(3)
    frame = pd.DataFrame(
        {
            "Open": [10.0, 11.0, 13.0, 15.0, 16.0],
            "Close": [12.0, 14.0, 16.0, 18.0, 19.0],
        },
        index=index,
    )
    spec = TargetSpec(type=type_, horizon=2)
    values = build_target(frame, spec)
    expected = {
        "next_open_return": 15.0 / 11.0 - 1.0,
        "next_open_to_close_return": 16.0 / 11.0 - 1.0,
        "future_realized_variance": np.mean(np.log([14.0 / 12.0, 16.0 / 14.0]) ** 2),
    }
    assert values.iloc[0] == pytest.approx(expected[type_])
    assert values.tail(2 + delay).isna().all()
    ends = build_label_end_dates(frame, spec)
    assert ends.iloc[0] == index[2 + delay]
    assert ends.tail(2 + delay).isna().all()
    assert ends.dtype == index.dtype
    frame.iloc[1] = np.nan
    assert pd.isna(build_target(frame, spec).iloc[0])


@pytest.mark.parametrize("type_", ["next_open_return", "next_open_to_close_return"])
def test_open_labels_refuse_close_only_data(type_):
    with pytest.raises(ValidationError, match="Open"):
        build_target(make_ohlcv("A").Close, TargetSpec(type=type_, horizon=1))


def test_delayed_entry_and_every_horizon_purge_last_observed_price(
    patched_multi_factory,
):
    spec = _spec(target={"type": "next_open_return", "horizons": [1, 3]})
    panel = build_dataset(spec)["panel"]
    rows = panel[panel.entity == "AAA"]
    dates = make_ohlcv("AAA").index
    assert rows.label_end_date.iloc[0] == dates[2]
    assert rows.label_end_date__h3.iloc[0] == dates[4]
    assert rows.target__h3.iloc[-2:].isna().all()
    train = rows.date.to_numpy() < dates[10]
    overlap = label_overlap_mask(
        train,
        rows.date.to_numpy(),
        rows.label_end_date.to_numpy(),
        dates[10],
        dates[20],
    )
    np.testing.assert_array_equal(np.flatnonzero(overlap), [8, 9])


@pytest.mark.parametrize(
    "type_", ["forward_return_market_neutral", "forward_return_rank"]
)
def test_every_cross_sectional_horizon_reads_peers_latest_end(monkeypatch, type_):
    frames = {s: make_ohlcv(s, 50) for s in ["AAA", "BBB", "CCC"]}
    days = frames["AAA"].index
    frames["BBB"] = frames["BBB"].drop(days[1])
    _mock(monkeypatch, frames)
    panel = build_dataset(_spec(target={"type": type_, "horizons": [1, 3]}))["panel"]
    first = panel.loc[panel.date == days[0]]
    assert first.label_end_date.eq(days[2]).all()
    assert first.label_end_date__h3.eq(days[4]).all()
    np.testing.assert_array_equal(first.target, first.target__h1)
    assert first.target__h3.sum() == pytest.approx(0.0)
    if type_ == "forward_return_rank":
        np.testing.assert_allclose(np.sort(first.target__h3), [-0.5, 0.0, 0.5])


def test_aligned_grid_does_not_bridge_absent_bars():
    spec = _spec(return_alignment="aligned")
    frames = {s: make_ohlcv(s, 20).Close for s in spec.universe}
    days = frames["AAA"].index
    frames["AAA"] = frames["AAA"].drop(days[2])
    returns, periods = aligned_returns(frames, spec)
    assert periods is None
    assert returns["AAA"].iloc[2:4].isna().all()
    assert returns["BBB"].iloc[2:4].notna().all()


def test_named_calendar_supplies_missing_market_wide_session():
    pytest.importorskip("exchange_calendars")
    spec = _spec(return_alignment="aligned", calendar="XNYS")
    frames = {s: make_ohlcv(s, 8).Close for s in spec.universe}
    days = frames["AAA"].index
    returns, _ = aligned_returns(
        {s: close.drop(days[2]) for s, close in frames.items()}, spec
    )
    assert returns.loc[days[2:4]].isna().all().all()


def test_membership_requires_activation_and_ignores_late_old_announcements():
    events = [
        _event("AAA", "2022-01-03", known="2021-12-01"),
        _event("AAA", "2022-01-05", False, known="2022-01-06"),
        _event("AAA", "2022-01-04", True, known="2022-01-07"),
        _event("AAA", "2022-01-10", True, known="2022-01-09"),
    ]
    spec = _spec(membership=events)
    dates = pd.date_range("2022-01-01", periods=11, tz="UTC")
    memberships = membership_periods(dates, spec)
    assert memberships["AAA"].tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 0, 2, 2]
    assert not memberships["BBB"].any()
    assert dataset_spec_hash(spec) == dataset_spec_hash(_spec(membership=events[::-1]))
    assert dataset_spec_hash(spec) != dataset_spec_hash(_spec())
    assert dataset_spec_hash(_spec()) == dataset_spec_hash(
        _spec(membership=[], return_alignment="intersection")
    )


@pytest.mark.parametrize(
    "events",
    [
        [_event("OUTSIDE", "2022-01-03")],
        [_event("AAA", "2022-01-03")] * 2,
        [_event("AAA", "not a date")],
        [_event("AAA", "2022-01-03", 1)],
    ],
)
def test_membership_contract_is_checked_before_fetch(events):
    with pytest.raises(SpecError):
        _spec(membership=events)


def test_membership_filters_peer_inputs_and_scoring_without_censoring_labels(
    monkeypatch,
):
    frames = {s: make_ohlcv(s, 65) for s in ["AAA", "BBB", "CCC"]}
    days = frames["AAA"].index
    events = [_event(s, "2021-12-01") for s in ["AAA", "BBB"]]
    events += [_event("AAA", "2022-01-10", False), _event("AAA", "2022-01-13")]
    _mock(monkeypatch, frames)
    spec = _spec(
        features=[
            {"id": "market.intraday_return", "lags": [1]},
            {"id": "peers.excess_return"},
        ],
        target={"horizon": 3},
        membership=events,
        pit_date_stamps="same_day",
        missing={"policy": "keep"},
    )
    train = build_dataset(spec)["panel"]
    scored = build_dataset(spec, include_target=False)["panel"]
    assert set(train.entity) == {"AAA", "BBB"}
    assert set(scored.entity) == {"AAA", "BBB"}
    a = train.loc[train.entity == "AAA"].set_index("date")
    assert days[4] in a.index
    assert a.label_end_date.loc[days[4]] == days[7]
    assert not a.index.isin(days[5:8]).any()
    assert pd.isna(a.loc[days[8], lag_column_name("market.intraday_return", 1)])
    r = {s: x.Close.pct_change(fill_method=None) for s, x in frames.items()}
    assert a.loc[days[2], "peers.excess_return"] == pytest.approx(
        r["AAA"].iloc[2] - r["BBB"].iloc[2]
    )
    assert not scored.loc[scored.entity == "AAA", "date"].isin(days[5:8]).any()
    assert days[-1] in set(scored.date)
