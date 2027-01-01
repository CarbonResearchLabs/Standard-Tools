"""Exercise the market tools through their public dataset join."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as InputError

from standard_quant_tools.agent.runtimes import handoff, resolve
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.agent import JoinPointInTimeInput, modeling_dispatch
from standard_quant_tools.modeling.dataset import market_feature_records
from standard_quant_tools.modeling.dataset.records import load_dataset_panel
from tests.surface.hermetic import SYMBOLS, _publish_option_chain


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_EXTERNAL_DIRS", str(tmp_path))
    dates = pd.date_range("2020-07-28", periods=12, freq="12h", tz="UTC")
    panel = pd.DataFrame(
        {
            "date": dates.repeat(2),
            "entity": np.tile(SYMBOLS[:2], len(dates)),
            "x": np.arange(2 * len(dates)),
            "y": np.arange(2 * len(dates)) * 0.01,
            "ends": (dates + pd.Timedelta(hours=12)).repeat(2),
        }
    )
    path = tmp_path / "panel.parquet"
    panel.to_parquet(path, index=False)
    result = modeling_dispatch(
        "register_external_panel",
        {
            "path": str(path),
            "target_column": "y",
            "label_end_column": "ends",
            "interval": "1h",
            "horizon": 1,
        },
    )
    return result["dataset_id"]


def _join(dataset_id, refs, fields, **settings):
    outcome = modeling_dispatch(
        "join_point_in_time",
        {
            "dataset_id": dataset_id,
            "market_refs": refs,
            "fields": fields,
            "prefix": "market.",
            **settings,
        },
    )
    frame, meta, _ = load_dataset_panel(outcome["joined_dataset_id"])
    assert set(outcome["fields_added"]).issubset(meta["feature_ids"])
    return frame, outcome


def _surface(name, as_of="2020-07-30T00:00:00Z", value=0.20, step=0.05):
    return handoff.publish(
        pd.DataFrame(
            {
                "as_of": [pd.Timestamp(as_of)],
                "underlying": [SYMBOLS[0]],
                "atm_iv_30d": [value],
                "skew_30d": [-0.1],
                "log_moneyness_step": [step],
            }
        ),
        "option_surface",
        "quotes",
        name,
    )


def test_utc_snapshot_applies_at_its_exact_instant_and_expires(source):
    early = _surface("early")
    late = _surface("late", "2020-08-01T12:00:00Z", 0.5)
    records = market_feature_records([late, early])
    assert records.columns.is_unique
    frame, report = _join(source, [late, early], ["atm_iv_30d"])
    col = "market.atm_iv_30d"
    assert frame.loc[frame.entity.eq(SYMBOLS[1]), col].isna().all()
    series = frame.loc[frame.entity.eq(SYMBOLS[0])].set_index("date")[col]
    assert np.isnan(series.iloc[3])
    assert series.iloc[4] == pytest.approx(0.2)
    assert series.iloc[6] == pytest.approx(0.2)
    assert np.isnan(series.iloc[7])
    assert series.iloc[9] == pytest.approx(0.5)
    assert report["coverage"][col] == pytest.approx(series.count() / len(frame))


def test_three_runtimes_feed_one_dataset_without_future_closes(source, tmp_path):
    fx = {"refs": {}}
    _publish_option_chain(str(tmp_path), fx)
    result = resolve("derivatives").dispatch(
        "analyze_option_surface",
        {"run_id": "demo", "name": "surface", "chain_ref": fx["refs"]["option_chain"]},
    )
    surf, first = _join(source, [result["surface_ref"]], ["atm_iv_30d", "skew_30d"])
    a = surf.loc[surf.entity.eq(SYMBOLS[0])].sort_values("date")
    assert pd.isna(a["market.atm_iv_30d"].iloc[5])
    assert a["market.atm_iv_30d"].iloc[6] == pytest.approx(0.30, abs=1e-5)
    assert a["market.skew_30d"].iloc[6] == pytest.approx(0, abs=1e-5)
    # At noon on July 30, a July 30 close is still unknown.
    bars = pd.DataFrame(
        {"entity": SYMBOLS[0], "Close": [10.0, 10.0, 20.0, 30.0], "Volume": 100.0},
        index=pd.date_range("2020-07-27", periods=4),
    )
    ref = handoff.publish(bars, "price_panel", "demo", "prices")
    tradable = resolve("equity").dispatch(
        "compute_equity_liquidity",
        {
            "price_panel_ref": ref,
            "window": 2,
            "run_id": "demo",
            "name": "liquidity",
        },
    )
    frame, second = _join(
        first["joined_dataset_id"], [tradable["metrics_ref"]], ["adv", "eligible"]
    )
    b = frame.loc[frame.entity.eq(SYMBOLS[0])].sort_values("date")
    assert b["market.adv"].iloc[5] == 1500.0
    assert b["market.adv"].iloc[6] == 2500.0
    assert b["market.eligible"].iloc[6] == 1.0
    pd.testing.assert_series_equal(a["market.atm_iv_30d"], b["market.atm_iv_30d"])
    assert len(frame) == len(surf) == second["n_rows"]
    assert "target" in frame and set(frame["target"].dropna()) == set(
        surf["target"].dropna()
    )
    with pytest.raises(ValidationError, match="next_day"):
        _join(source, [tradable["metrics_ref"]], ["adv"], date_stamps="same_day")


def test_join_input_requires_one_source_and_an_entity():
    for kwargs in [
        {},
        {"records": [{"v": 1}], "market_refs": ["x"]},
        {"market_refs": ["x"], "entity_scoped": False},
    ]:
        with pytest.raises(InputError):
            JoinPointInTimeInput(dataset_id="ds_test", **kwargs)


def test_malformed_or_incompatible_measurements_are_rejected():
    ref = _surface("one")
    for refs in (
        [ref, ref],
        [ref, _surface("copy")],
        ["sqt://option_chain/quotes/chain"],
        [ref, "sqt://equity_liquidity/q/demo"],
    ):
        with pytest.raises(ValidationError):
            market_feature_records(refs)
    for fields in [["target"], ["as_of"], ["atm_iv_30d", "atm_iv_30d"], []]:
        with pytest.raises(ValidationError):
            market_feature_records([ref], fields=fields)
    with pytest.raises(ValidationError, match="timezone"):
        market_feature_records([_surface("naive", "2020-01-01")])
    with pytest.raises(ValidationError, match="infinite"):
        market_feature_records([_surface("bad", value=np.inf)])


def test_wing_distances_must_match_unless_only_atm_is_requested():
    refs = [_surface("wide", step=0.10), _surface("narrow", "2020-08-02T12:00:00Z")]
    with pytest.raises(ValidationError, match="log_moneyness_step"):
        market_feature_records(refs, fields=["skew_30d"])
    assert len(market_feature_records(refs, fields=["atm_iv_30d"])) == 2


def test_two_labels_keep_their_shared_censor_clock_on_repeated_join(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SQT_EXTERNAL_DIRS", str(tmp_path))
    dates = pd.date_range("2020-07-28", periods=6)
    frame = pd.DataFrame(
        {
            "date": dates,
            "entity": SYMBOLS[0],
            "pressure": np.arange(6),
            "first": [1, 2, 1, 1, 2, 2],
            "last": [2, 3, 2, 3, 3, 2],
            "filled": [0, 1, 0, 1, 0, 0],
            "observed_until": dates + pd.Timedelta(hours=2),
        }
    )
    path = tmp_path / "events.parquet"
    frame.to_parquet(path, index=False)
    ds = modeling_dispatch(
        "register_external_panel",
        {
            "path": str(path),
            "targets": [
                {
                    "name": n,
                    "column": n,
                    "horizon": h,
                    "target_type": "time_to_fill",
                    "event_column": "filled",
                    "label_end_column": "observed_until",
                }
                for n, h in [("first", 1), ("last", 2)]
            ],
        },
    )
    old, _, _ = load_dataset_panel(ds["dataset_id"])
    ref = _surface("price")
    _, first = _join(ds["dataset_id"], [ref], ["atm_iv_30d"])
    joined, outcome = _join(first["joined_dataset_id"], [ref], ["skew_30d"])
    _, meta, _ = load_dataset_panel(outcome["joined_dataset_id"])
    assert set(meta["feature_ids"]) == {
        "pressure",
        "market.atm_iv_30d",
        "market.skew_30d",
    }
    for key in ["target", "label_end_date", "event"]:
        for name in ["first", "last"]:
            col = f"{key}__{name}"
            pd.testing.assert_series_equal(old[col], joined[col])


def test_excessive_staleness_is_a_validation_error(source):
    with pytest.raises(ValidationError, match="max_staleness_days"):
        _join(source, [_surface("later")], ["atm_iv_30d"], max_staleness_days=10**40)
