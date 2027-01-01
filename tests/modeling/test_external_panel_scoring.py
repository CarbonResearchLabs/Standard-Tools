"""Public training and scoring paths for externally registered features."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import artifacts
from standard_quant_tools.modeling.agent import modeling_dispatch
from standard_quant_tools.modeling.scoring import score_model, survival_curves

UNIVERSE = ["A", "B", "C", "D"]
DECISION = pd.Timestamp("2026-03-05T14:00:00Z")


@pytest.fixture
def trained(tmp_path, monkeypatch):
    """Fit through the public order-tape tool and a real walk-forward run."""
    monkeypatch.setenv("SQT_EXTERNAL_DIRS", str(tmp_path))
    n = 120
    order_id = np.arange(n * len(UNIVERSE))
    dates = pd.date_range("2026-03-04T14:00:00Z", periods=n, freq="15s").repeat(
        len(UNIVERSE)
    )
    quantity = (order_id % len(UNIVERSE)) + 1
    orders = pd.DataFrame(
        {
            "order_id": order_id,
            "entity": np.tile(UNIVERSE, n),
            "submitted_at": dates,
            "observed_until": dates + pd.Timedelta("10s"),
            "quantity": quantity,
            "side": np.where(order_id % 2, "buy", "sell"),
        }
    )
    fills = pd.DataFrame(
        {
            "order_id": order_id,
            "quantity": quantity,
            "price": 100,
            "filled_at": dates + pd.to_timedelta(quantity, unit="s"),
        }
    )
    orders.to_parquet(tmp_path / "orders.parquet", index=False)
    fills.loc[order_id % 5 != 0].to_parquet(tmp_path / "fills.parquet", index=False)
    train = modeling_dispatch(
        "build_execution_panel",
        {
            "orders_path": str(tmp_path / "orders.parquet"),
            "fills_path": str(tmp_path / "fills.parquet"),
            "target_type": "time_to_fill",
            "horizon": "10s",
            "interval": "1s",
        },
    )
    run = modeling_dispatch(
        "run_model_experiment",
        {
            "dataset_id": train["dataset_id"],
            "spec": {
                "task": "survival",
                "estimator": {"type": "discrete_hazard"},
                "validation": {"train_window": 60, "test_window": 20, "min_folds": 1},
            },
        },
    )
    return run["model_id"], train["dataset_id"]


def _pending():
    # Use a different column order. Every outcome is unknown at submission.
    return pd.DataFrame(
        {
            "date": [
                DECISION - pd.Timedelta("1s"),
                DECISION,
                DECISION,
                DECISION + pd.Timedelta("1ns"),
                DECISION + pd.Timedelta(days=1),
            ],
            "entity": ["C", "B", "A", "A", "B"],
            "order_quantity": [3, 2, 1, 999, 888],
            "side": [-1, 1, -1, -1, 1],
            "target": np.nan,
            "event": np.nan,
        }
    )


def _register(tmp_path, frame, name="next", interval="1s"):
    path = tmp_path / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    return modeling_dispatch(
        "register_external_panel",
        {
            "path": str(path),
            "target_type": "time_to_fill",
            "event_column": "event",
            "interval": interval,
            "horizon": 10,
        },
    )["dataset_id"]


def _request(model_id, dataset_id):
    return dict(
        model_id=model_id,
        scoring_dataset_id=dataset_id,
        as_of=DECISION.isoformat(),
        universe=UNIVERSE,
    )


def test_score_and_curve_use_only_known_external_inputs(tmp_path, trained):
    model_id, _ = trained
    dataset_id = _register(tmp_path, _pending())
    request = _request(model_id, dataset_id)
    scored = modeling_dispatch("score_model", request)
    curves = modeling_dispatch(
        "predict_survival_curve",
        dict(request, times=[0, 1, 2, 4, 10], include_matrix=True),
    )
    for result in [scored, curves]:
        assert result["n_entities"] == 2
        assert result["missing_entities"] == ["D"]
        assert result["stale_entities"] == {"C": "2026-03-05T13:59:59+00:00"}
        assert pd.Timestamp(result["effective_score_date"]) == DECISION
        assert any(dataset_id in message for message in result["warnings"])
    assert scored["predictions_ref"].startswith("sqt://predictions/")
    features = artifacts.load_artifact(scored["features_uri"]).set_index("entity")
    assert features.columns.tolist() == ["date", "side", "order_quantity"]
    assert features["order_quantity"].to_dict() == {"A": 1, "B": 2}
    predictions = artifacts.load_artifact(scored["predictions_uri"]).set_index("entity")
    for row in curves["per_entity"]:
        assert row["risk"] == pytest.approx(predictions.at[row["entity"], "prediction"])
        survival = row["survival_at_times"]
        assert survival[0] == 1 and survival[-1] >= 0
        assert np.all(np.diff(survival) <= 0)

    # Re-registering with realized outcomes and new future inputs must not
    # change a score at the earlier decision instant.
    realized = _pending().assign(target=[3, 2, 1, 8, 7], event=[1, 1, 1, 1, 1])
    realized.loc[realized["date"] > DECISION, "order_quantity"] = 50
    realized_id = _register(tmp_path, realized, name="realized")
    again = score_model(**_request(model_id, realized_id))
    assert again["predictions_hash"] == scored["predictions_hash"]
    assert again["features_uri"] == scored["features_uri"]
    # The date-only query includes the rest of this day, never tomorrow.
    close = survival_curves(**dict(request, as_of="2026-03-05"))
    assert pd.Timestamp(close["effective_score_date"]) == DECISION + pd.Timedelta("1ns")
    assert [r["entity"] for r in close["per_entity"]] == ["A"]


def test_external_scoring_checks_identity_schema_and_time(tmp_path, trained):
    model_id, training_id = trained
    with pytest.raises(ValidationError, match="training dataset"):
        score_model(**_request(model_id, training_id))
    with pytest.raises(ValidationError, match="scoring_dataset_id"):
        survival_curves(model_id, DECISION.isoformat(), UNIVERSE)
    cases = [
        (_pending().drop(columns="side"), "features"),
        (_pending().assign(extra=3), "features"),
        (_pending().assign(side=np.inf), "infinity"),
        (_pending().assign(side="sell"), "numeric"),
        (_pending().assign(date=_pending()["date"] - pd.Timedelta(days=3)), "cutoff"),
    ]
    for i, (frame, problem) in enumerate(cases):
        dataset_id = _register(tmp_path, frame, name=f"invalid{i}")
        with pytest.raises(ValidationError, match=problem):
            score_model(**_request(model_id, dataset_id))
    wrong = _register(tmp_path, _pending(), name="wrong", interval="5s")
    with pytest.raises(ValidationError, match="interval"):
        survival_curves(**_request(model_id, wrong))
    request = _request(model_id, _register(tmp_path, _pending()))
    for query, problem in [
        ({"as_of": "2026-03-05T14:00:00"}, "timezone"),
        ({"as_of": "2026-03-04T13:00:00Z"}, "cutoff"),
        ({"as_of": "2026-03-05T13:00:00Z"}, "no scoreable"),
        ({"as_of": "2026-03-12", "lookback_days": 1}, "no scoreable"),
        ({"as_of": "2026-03-12", "max_staleness_days": 1}, "max_staleness_days"),
    ]:
        with pytest.raises(ValidationError, match=problem):
            survival_curves(**dict(request, **query))


def test_external_scoring_rechecks_data_and_spec_hashes(tmp_path, trained):
    model_id, _ = trained
    frame = _pending()
    request = _request(model_id, _register(tmp_path, frame))
    frame.assign(side=1).to_parquet(tmp_path / "next.parquet", index=False)
    with pytest.raises(ValidationError, match="hash"):
        score_model(**request)
    dataset_id = _register(tmp_path, frame, name="untouched")
    spec = Path(artifacts.run_dir(dataset_id)) / "dataset_spec.json"
    changed = json.loads(spec.read_text(encoding="utf-8"))
    changed["interval"] = "1d"
    spec.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValidationError, match="dataset_spec.json"):
        survival_curves(**_request(model_id, dataset_id))


def test_identical_scores_cannot_overwrite_monitoring_inputs(tmp_path, trained):
    model_id, _ = trained
    results = []
    # Winsorization maps both quantities to the same fitted upper bound.
    for quantity in [100, 200]:
        frame = _pending().assign(order_quantity=quantity)
        dataset_id = _register(tmp_path, frame, name=f"quantity_{quantity}")
        results.append(score_model(**_request(model_id, dataset_id)))
    first, second = results
    assert first["predictions_hash"] == second["predictions_hash"]
    assert first["predictions_uri"] != second["predictions_uri"]
    assert first["features_uri"] != second["features_uri"]
    for result, quantity in zip(results, [100, 200]):
        features = artifacts.load_artifact(result["features_uri"])
        assert features["order_quantity"].eq(quantity).all()
        report = modeling_dispatch(
            "monitor_model",
            {"model_id": model_id, "predictions_uri": result["predictions_uri"]},
        )
        assert report["features_uri"] == result["features_uri"]


def test_bar_model_cannot_be_redirected_to_an_external_panel(patched_multi_factory):
    from .test_scoring import _train_a_model

    model_id = _train_a_model(patched_multi_factory)
    with pytest.raises(ValidationError, match="only to external models"):
        score_model(
            model_id,
            as_of="2023-12-29",
            universe=["AAA", "BBB"],
            scoring_dataset_id="must_not_be_loaded",
        )
