"""A label, a censor flag or a time must never become an input to the model."""

import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import all_runtimes
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.agent import modeling_dispatch
from standard_quant_tools.modeling.analysis.feature_report import (
    build_feature_report,
    lead_lag_ic_curve,
)
from standard_quant_tools.modeling.analysis.feature_selection import (
    compare_feature_sets,
    select_features,
)
from standard_quant_tools.modeling.analysis.feature_stability import feature_drift
from standard_quant_tools.modeling.dataset.external_panel import load_external_panel
from standard_quant_tools.modeling.engine import run_experiment
from standard_quant_tools.modeling.features.registry import (
    get_feature,
    register_feature,
)
from standard_quant_tools.modeling.specs import DerivedFeatureSpec, FeatureSpec

from .test_distributional import _gaussian_dataset, _spec


@pytest.mark.parametrize(
    "name",
    [
        "date",
        "entity",
        "target",
        "label_end_date",
        "event",
        "target__h5",
        "label_end_date__next",
        "event__primary",
    ],
)
def test_all_feature_entry_points_reject_label_names(name):
    with pytest.raises(ValueError, match="reserved"):
        DerivedFeatureSpec(name=name, op="sum", inputs=["a", "b"])
    with pytest.raises(ValueError, match="reserved"):
        FeatureSpec(id="technical.rsi", alias=name)
    with pytest.raises(ValueError, match="reserved"):
        FeatureSpec(id=name)
    definition = get_feature("technical.rsi").model_copy(update={"id": name})
    with pytest.raises(ValidationError, match="reserved"):
        register_feature(definition)

    # In-memory Python callers can supply a dataset without any DatasetSpec.
    dataset = _gaussian_dataset(n_dates=40, n_entities=2)
    dataset["feature_ids"] = [name]
    with pytest.raises(ValidationError, match="reserved"):
        run_experiment(dataset, _spec("ridge"), "leak", register=False)


@pytest.fixture
def tape(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    times = pd.date_range("2025-01-01", periods=4, tz="UTC")
    frame = pd.DataFrame(
        dict(
            date=times,
            entity="A",
            feature=[0.1, 0.3, 0.2, 0.0],
            a=[1.0, 2.0, 3.0, 4.0],
            b=[4.0, 3.0, 2.0, 1.0],
            ends=times + pd.Timedelta(hours=4),
            filled=[1, 0, 1, 1],
        )
    )
    return frame, tmp_path / "panel.parquet"


def _targets():
    return [
        dict(name=name, column=name, label_end_column="ends", event_column="filled")
        for name in ("a", "b")
    ]


def test_shared_end_and_event_are_preserved_for_every_outcome(tape):
    frame, path = tape
    frame.to_parquet(path, index=False)
    loaded = load_external_panel(str(path), targets=_targets())
    assert loaded["feature_ids"] == ["feature"]
    panel = loaded["panel"]
    for suffix in ("", "__a", "__b"):
        assert panel["event" + suffix].tolist() == frame.filled.tolist()
        assert panel["label_end_date" + suffix].tolist() == frame.ends.tolist()
    for target in ("a", "b"):
        assert panel["target__" + target].tolist() == frame[target].tolist()


@pytest.mark.parametrize("name", ["target__a", "label_end_date__b", "event__unseen"])
def test_undeclared_outcomes_are_not_inferred_as_features(tape, name):
    frame, path = tape
    frame[name] = frame.a
    frame.to_parquet(path, index=False)
    with pytest.raises(ValidationError, match="reserved"):
        load_external_panel(str(path), targets=_targets())


def test_external_role_collisions_are_refused(tape):
    frame, path = tape
    frame.to_parquet(path, index=False)
    with pytest.raises(ValidationError, match="distinct"):
        load_external_panel(str(path), targets=_targets(), entity_column="date")
    with pytest.raises(ValidationError, match="distinct"):
        load_external_panel(
            str(path), targets=_targets(), feature_columns=["feature", "feature"]
        )
    targets = _targets()
    targets[1]["event_column"] = "a"
    with pytest.raises(ValidationError, match="cannot serve"):
        load_external_panel(str(path), targets=targets)


@pytest.mark.parametrize(
    "column,bad,match",
    [
        ("ends", "broken", "label_end_column"),
        ("filled", "unknown", "event_column"),
        ("entity", "  ", "entity"),
    ],
)
def test_invalid_label_metadata_does_not_silently_become_missing(
    tape, column, bad, match
):
    frame, path = tape
    frame[column] = frame[column].astype(str)
    frame.loc[1, column] = bad
    frame.to_parquet(path, index=False)
    with pytest.raises(ValidationError, match=match):
        load_external_panel(str(path), targets=_targets())


@pytest.fixture
def labeled_dataset(tape):
    frame, path = tape
    frame.to_parquet(path, index=False)
    return modeling_dispatch(
        "register_external_panel",
        {
            "path": str(path),
            "targets": [{**target, "horizon": 1} for target in _targets()],
        },
    )["dataset_id"]


@pytest.mark.parametrize(
    "tool,args",
    [
        ("profile_feature", {"feature": "target"}),
        ("get_feature_ic_decay", {"feature": "target__a"}),
        ("get_feature_drift", {"feature": "label_end_date"}),
        ("get_feature_regime_stability", {"feature": "event__b"}),
        ("run_feature_permutation_test", {"feature": "event"}),
        ("get_feature_redundancy", {"features": ["feature", "target__b"]}),
        ("select_features", {"features": ["target__b"]}),
        ("compare_feature_sets", {"left": ["feature"], "right": ["date"]}),
        ("screen_feature_significance", {"features": ["entity"]}),
        ("screen_feature_stability", {"features": ["label_end_date__a"]}),
        (
            "run_feature_ablation",
            {"families": {"bad": ["target__a"]}, "spec": _spec("ridge").model_dump()},
        ),
    ],
)
def test_feature_lab_refuses_outcome_columns(labeled_dataset, tool, args):
    with pytest.raises(ValidationError, match="reserved"):
        all_runtimes()["feature_lab"].dispatch(
            tool, {"dataset_id": labeled_dataset, **args}
        )


def test_an_unknown_predictor_never_suggests_label_names(labeled_dataset):
    with pytest.raises(ValidationError) as err:
        all_runtimes()["feature_lab"].dispatch(
            "profile_feature", {"dataset_id": labeled_dataset, "feature": "targe"}
        )
    assert "target" not in str(err.value)
    assert "feature" in str(err.value)


def test_model_diagnostics_reject_target_as_a_feature(labeled_dataset):
    with pytest.raises(ValidationError, match="reserved"):
        modeling_dispatch(
            "analyze_features",
            {"dataset_id": labeled_dataset, "features": ["target__b"]},
        )
    with pytest.raises(ValidationError, match="reserved"):
        modeling_dispatch(
            "analyze_model_errors", {"model_id": "unused", "feature": "target"}
        )


def test_python_feature_selection_refuses_generated_labels(tape):
    frame, path = tape
    frame.to_parquet(path, index=False)
    panel = load_external_panel(str(path), targets=_targets())["panel"]
    with pytest.raises(ValidationError, match="reserved"):
        select_features(panel, ["feature", "target__b"])
    with pytest.raises(ValidationError, match="reserved"):
        compare_feature_sets(panel, ["feature"], ["event__b"])
    with pytest.raises(ValidationError, match="reserved"):
        build_feature_report(panel, ["target"])
    with pytest.raises(ValidationError, match="reserved"):
        lead_lag_ic_curve(panel, "label_end_date__a")
    with pytest.raises(ValidationError, match="reserved"):
        feature_drift(panel, "event")
