"""Order tape chronology, censoring, fill-conditioned marks and external replay."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.agent.models import (
    RegisterExternalPanelInput,
    RunModelExperimentInput,
)
from standard_quant_tools.modeling.agent.tools import (
    register_external_panel,
    run_model_experiment,
)
from standard_quant_tools.modeling.execution_labels import build_execution_panel
from standard_quant_tools.modeling.registry.model_registry import load_manifest
from standard_quant_tools.modeling.specs import ModelSpec


def _t(seconds):
    return pd.Timestamp("2026-03-04 14:00:00", tz="UTC") + pd.Timedelta(seconds=seconds)


def _orders():
    return pd.DataFrame(
        {
            "order_id": ["a", "b", "c", "d", "e"],
            "submitted_at": [_t(0)] * 5,
            "entity": list("ABCDE"),
            "side": ["buy", "sell", "buy", "sell", "buy"],
            "quantity": [10] * 5,
            "observed_until": [_t(n) for n in (15, 15, 4, 15, 15)],
            "cancelled_at": [pd.NaT, pd.NaT, pd.NaT, _t(4), pd.NaT],
            "future_profit": np.arange(5),
        }
    )


def _fills():
    return pd.DataFrame(
        {
            "order_id": ["a", "b", "e", "a", "a"],
            "filled_at": [_t(n) for n in (5, 2, 11, 1, 1)],
            "quantity": [6, 7, 10, 3, 1],
            "price": [102, 100, 100, 99, 103],
        }
    )


def _quotes():
    # Decision mid 100. A quote exactly at the decision is excluded.
    rows = []
    for entity in "ABCDE":
        for time, mid in [
            (-1, 100),
            (0, 101),
            (0.5, 102),
            (2.9, 333),
            (3.25, 104),
            (4, 106),
            (7, 109),
        ]:
            rows.append((entity, _t(time), mid - 1, mid + 1, 9, 3))
    columns = ["entity", "observed_at", "bid", "ask", "bid_size", "ask_size"]
    return pd.DataFrame(rows, columns=columns).sample(frac=1, random_state=9)


def _build(target_type, orders=None, fills=None, **kwargs):
    return build_execution_panel(
        _orders() if orders is None else orders,
        _fills() if fills is None else fills,
        target_type=target_type,
        horizon="10s",
        **kwargs,
    )


def test_first_and_complete_fill_probabilities_distinguish_censoring():
    result = _build("fill_probability", orders=_orders().iloc[::-1])
    assert result.order_ids == ("a", "b", "d", "e")
    assert result.excluded.to_dict("records") == [
        {"order_id": "c", "reason": "administrative_censor"}
    ]
    assert result.feature_columns == ("side", "order_quantity")
    assert "future_profit" not in result.panel and "order_id" not in result.panel
    assert result.panel["target"].tolist() == [1, 1, 0, 0]
    assert result.panel["label_end_date"].tolist() == [_t(1), _t(2), _t(4), _t(10)]
    complete = _build("fill_probability", fill_rule="complete")
    assert complete.panel["target"].tolist() == [1, 0, 0, 0]
    assert complete.panel["label_end_date"].tolist() == [_t(5), _t(10), _t(4), _t(10)]


def test_survival_duration_uses_true_censor_and_inclusive_deadline():
    fills = _fills()
    fills.loc[2, "filled_at"] = _t(10)
    result = _build("time_to_fill", fills=fills, fill_rule="complete")
    assert result.panel["event"].tolist() == [1, 0, 0, 0, 1]
    assert result.panel["target"].tolist() == [5, 10, 4, 4, 10]
    assert result.excluded.empty
    # A terminal order alone gives a known endpoint.
    orders = _orders().iloc[[0]].drop(columns="observed_until")
    orders["terminal_at"] = _t(2)
    stopped = _build("time_to_fill", orders, _fills().iloc[:0])
    assert stopped.panel.at[0, "event"] == 0
    assert stopped.panel.at[0, "target"] == 2


def test_marks_wait_for_the_correct_quote_and_use_side_and_vwap():
    options = {"quotes": _quotes(), "max_quote_age": "2s", "markout_horizon": "2s"}
    result = _build("future_markout", **options)
    assert result.order_ids == ("a", "b")
    assert result.panel["label_end_date"].tolist() == [_t(3.25), _t(4)]
    np.testing.assert_allclose(result.panel["target"], [0.04, -0.06])
    np.testing.assert_allclose(result.panel["book_mid"], 100)
    np.testing.assert_allclose(result.panel["relative_spread"], 0.02)
    np.testing.assert_allclose(result.panel["book_imbalance"], 0.5)
    np.testing.assert_allclose(result.panel["same_side_depth"], [9, 3])
    np.testing.assert_allclose(result.panel["opposite_side_depth"], [3, 9])
    np.testing.assert_allclose(result.panel["quote_age_seconds"], 1.0)
    complete = _build("future_markout", fill_rule="complete", **options)
    assert complete.order_ids == ("a",)
    assert complete.panel.at[0, "target"] == pytest.approx(109 / 101.2 - 1)
    assert complete.panel.at[0, "label_end_date"] == _t(7)
    adverse = _build("adverse_selection", **options)
    np.testing.assert_allclose(
        adverse.panel["target"], [-(104 / 102 - 1), 106 / 102 - 1]
    )


def test_features_ignore_future_and_same_instant_quotes():
    quotes = _quotes()
    original = _build("fill_probability", quotes=quotes, max_quote_age="2s")
    quotes.loc[quotes["observed_at"] >= _t(0), ["bid", "ask"]] = [3000, 4000]
    updated = _build("fill_probability", quotes=quotes, max_quote_age="2s")
    pd.testing.assert_frame_equal(updated.panel, original.panel)
    before = quotes.loc[quotes["observed_at"] < _t(0)]
    with pytest.raises(ValidationError, match="post-fill"):
        _build(
            "future_markout", quotes=before, max_quote_age="2s", markout_horizon="2s"
        )
    with pytest.raises(ValidationError, match="pre-decision"):
        _build("fill_probability", quotes=quotes, max_quote_age="100ms")
    # A quote before the markout deadline is never eligible as a post-fill mark.
    without_post = quotes[(quotes["entity"] != "A") | (quotes["observed_at"] < _t(3))]
    with pytest.raises(ValidationError, match="post-fill"):
        _build(
            "future_markout",
            quotes=without_post,
            max_quote_age="2s",
            markout_horizon="2s",
        )


def test_subsecond_events_share_a_clock_across_time_zones():
    orders = _orders().iloc[[0]]
    fills = _fills().iloc[[0]].copy()
    fills["filled_at"] = [
        (_t(0) + pd.Timedelta(79, unit="ns")).tz_convert("US/Eastern")
    ]
    result = _build("time_to_fill", orders, fills)
    assert result.panel.at[0, "target"] == pytest.approx(79e-9)
    assert result.panel.at[0, "label_end_date"] == _t(0) + pd.Timedelta(79, unit="ns")
    fills["filled_at"] = [pd.Timestamp("2026-03-04 14:00:00.001")]
    with pytest.raises(ValidationError, match="timezone"):
        _build("time_to_fill", orders, fills)
    with pytest.raises(ValidationError, match="timestamp"):
        _build("time_to_fill", orders, fills.assign(filled_at=1))


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda o, f: (o, f.assign(order_id="missing")), "unknown order_id"),
        (lambda o, f: (o, f.assign(entity="X")), "conflicts"),
        (lambda o, f: (o, f.assign(side="sell")), "conflicts"),
        (lambda o, f: (o, f.assign(quantity=12)), "exceed"),
        (lambda o, f: (o, f.assign(filled_at=_t(17))), "coverage"),
        (lambda o, f: (o, f.assign(filled_at=_t(-1))), "submission"),
        (lambda o, f: (o.assign(cancelled_at=_t(2)), f.iloc[[1]]), "tied"),
        (lambda o, f: (o.assign(observed_until=_t(1)), f), "exceeds"),
        (lambda o, f: (o.assign(entity="X"), f), "one order"),
        (lambda o, f: (o.assign(order_id="X"), f), "unique"),
        (lambda o, f: (o.assign(side="unknown"), f), "side"),
        (lambda o, f: (o.drop(columns=["observed_until"]), f), "coverage"),
        (lambda o, f: (o, f.assign(price=np.nan)), "finite"),
        (lambda o, f: (o, pd.concat([f, f])), "Duplicate fill"),
    ],
)
def test_invalid_or_ambiguous_tapes_fail_closed(change, reason):
    orders, fills = change(_orders(), _fills())
    with pytest.raises(ValidationError, match=reason):
        _build("time_to_fill", orders, fills)


def test_duplicate_and_crossed_quotes_are_refused():
    quotes = _quotes()
    with pytest.raises(ValidationError, match="duplicate"):
        _build(
            "fill_probability", quotes=pd.concat([quotes, quotes]), max_quote_age="2s"
        )
    with pytest.raises(ValidationError, match="crossed"):
        _build("fill_probability", quotes=quotes.assign(bid=1e6), max_quote_age="2s")


def test_identical_prints_need_distinct_identifiers_and_complete_fills_allow_roundoff():
    orders = _orders().iloc[[0]].assign(quantity=0.3)
    fills = _fills().iloc[[0, 0, 0]].assign(quantity=0.1, fill_id=[1, 2, 3])
    result = _build("time_to_fill", orders, fills, fill_rule="complete")
    assert result.panel.at[0, "target"] == 5
    assert result.panel.at[0, "event"] == 1
    with pytest.raises(ValidationError, match="Duplicate fill"):
        _build("time_to_fill", orders, fills.assign(fill_id=1))
    with pytest.raises(ValidationError, match="cancelled"):
        _build("time_to_fill", orders.assign(cancelled_at=_t(6)), fills)


def test_invalid_horizons_and_incomplete_observations():
    with pytest.raises(ValidationError, match="coverage"):
        _build("fill_probability", _orders().iloc[[2]], _fills().iloc[:0])
    with pytest.raises(ValidationError, match="markout_horizon"):
        _build("future_markout")
    with pytest.raises(ValidationError, match="max_quote_age"):
        _build("time_to_fill", quotes=_quotes())
    for duration in (0, "0s", "-5s", "NaT", "100"):
        with pytest.raises(ValidationError, match="horizon"):
            build_execution_panel(
                _orders(), _fills(), target_type="time_to_fill", horizon=duration
            )


def test_timestamps_with_explicit_offsets_normalize_to_utc():
    order = pd.DataFrame(
        {
            "order_id": [1],
            "entity": ["A"],
            "side": ["sell"],
            "quantity": [1],
            "submitted_at": ["2026-11-01T01:59:59-04:00"],
            "observed_until": ["2026-11-01T01:00:10-05:00"],
        }
    )
    fill = pd.DataFrame(
        {
            "order_id": [1],
            "quantity": [1],
            "price": [99],
            "filled_at": ["2026-11-01T01:00:01-05:00"],
        }
    )
    result = _build("time_to_fill", order, fill)
    assert result.panel.at[0, "target"] == 2.0
    assert result.panel.at[0, "date"] == pd.Timestamp("2026-11-01T05:59:59Z")
    assert result.panel.at[0, "label_end_date"] == pd.Timestamp("2026-11-01T06:00:01Z")


def test_panel_round_trips_to_external_survival_experiment(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("SQT_EXTERNAL_DIRS", str(tmp_path))
    orders, fills = [], []
    for step in range(150):
        submitted = _t(step * 15)
        for j in range(4):
            key = step * 4 + j
            orders.append(
                [
                    key,
                    f"E{j}",
                    submitted,
                    "buy" if j % 2 else "sell",
                    j + 1,
                    submitted + pd.Timedelta("10s"),
                ]
            )
            if (step + j) % 5:
                fills.append([key, submitted + pd.Timedelta(seconds=j + 1), j + 1, 100])
    result = _build(
        "time_to_fill",
        pd.DataFrame(
            orders,
            columns=[
                "order_id",
                "entity",
                "submitted_at",
                "side",
                "quantity",
                "observed_until",
            ],
        ),
        pd.DataFrame(fills, columns=["order_id", "filled_at", "quantity", "price"]),
    )
    path = tmp_path / "tape.parquet"
    result.panel.to_parquet(path, index=False)
    registration = RegisterExternalPanelInput(
        **result.registration_kwargs(path, horizon_bars=10, interval="1s")
    )
    registered = register_external_panel(registration)
    assert registered.target_id == "time_to_fill:10"
    assert pd.Timestamp(registered.start) == result.panel["date"].min()
    assert pd.Timestamp(registered.end) == result.panel["date"].max()
    run = run_model_experiment(
        RunModelExperimentInput(
            dataset_id=registered.dataset_id,
            spec=ModelSpec(
                task="survival",
                estimator={"type": "discrete_hazard"},
                validation={"train_window": 80, "test_window": 30, "min_folds": 1},
            ),
        )
    )
    # Every fifth order is censored, independent of the planted wait.
    assert run.oos_metrics["concordance"] == pytest.approx(0.8)
    manifest = load_manifest(run.model_id)
    assert pd.Timestamp(manifest.train_end_date) == result.panel["date"].max()
    assert (
        pd.Timestamp(manifest.training_information_cutoff)
        == result.panel["label_end_date"].max()
    )
