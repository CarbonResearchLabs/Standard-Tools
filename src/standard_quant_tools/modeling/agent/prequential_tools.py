"""
`run_prequential_model`: a model that learns as its labels close, on a
built dataset, published as a predictions reference with its outcomes.

The learning itself is `modeling.prequential.run_prequential`. This tool
selects the label as `run_model_experiment` does, publishes the predicted
rows WITH the realized target so `score_predictions` and
`evaluate_predictions_portfolio` read the reference as it stands, and
reports the checkpoints a reader needs to trace a version back.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.modeling.specs import StepSpec

RUN_PREQUENTIAL_MODEL_DESCRIPTION = (
    "Run a model that learns as its labels close, on a built dataset. The "
    "dates are walked once in order, each date predicted by the model as it "
    "stands, then updated with every row whose label closed before the next "
    "date: no prediction ever comes from a model that has seen its own "
    "outcome. learner 'rls' (recursive least squares; params ridge, "
    "halflife in dates for forgetting) or 'sgd' (the sgd estimator's "
    "params, updated by partial_fit). Stateless preprocessing steps only. "
    "Publishes the predictions WITH their realized target: pass the ref to "
    "score_predictions (with the returned horizon) for the headline test, "
    "or to evaluate_predictions_portfolio. Not a registered model: there is "
    "no refit to deploy, and checkpoints carry each version's coefficients "
    "chained by hash. Walk-forward run_model_experiment remains the "
    "comparison: same dataset, same label."
)


class RunPrequentialModelInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., description="An id returned by build_model_dataset.")
    target: Optional[str] = Field(
        None,
        description="Which label, for a dataset registered with several; "
        "omitted, the primary.",
    )
    learner: Literal["rls", "sgd"] = Field("rls", description="The update rule.")
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="rls: ridge (prior precision, default 1) and halflife "
        "(dates; omitted, nothing is forgotten and every date's model is the "
        "ridge of all labels closed so far). sgd: the sgd estimator's params.",
    )
    preprocessing: List[StepSpec] = Field(
        default_factory=list,
        max_length=8,
        description="Stateless steps only, e.g. cross_sectional_rank.",
    )
    checkpoint_every: int = Field(
        21, ge=1, le=10_000, description="Dates per checkpoint."
    )
    run_id: str = Field(..., description="Groups this workflow's artifacts.")
    name: str = Field(..., description="Names the predictions within the run.")


class RunPrequentialModelResult(BaseModel):
    ref: str = Field(
        ...,
        description="`sqt://predictions/...`: date, entity, prediction, target, "
        "label_end_date for every predicted row.",
    )
    target_id: Optional[str] = None
    horizon: Optional[int] = Field(
        None, description="The label's horizon, for score_predictions."
    )
    learner: str
    n_rows: int
    n_rows_predicted: int
    n_rows_learned: int
    n_rows_unusable: int
    first_prediction_date: Optional[str] = None
    checkpoints: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Each: date, n_rows_learned, latest_label_end, "
        "coefficients (intercept first), state_hash, previous_hash.",
    )
    warnings: List[str] = Field(default_factory=list)


def run_prequential_model(
    input_data: RunPrequentialModelInput,
) -> RunPrequentialModelResult:
    """Walk a dataset in date order, learning from closed labels only."""
    from standard_quant_tools.agent.runtimes import handoff
    from standard_quant_tools.modeling.engine import panel_with_label_end
    from standard_quant_tools.modeling.prequential import run_prequential

    from .tools import _load_dataset_panel, _select_target

    panel, meta, _directory = _load_dataset_panel(input_data.dataset_id)
    panel, target_id, notes = _select_target(
        panel, meta, input_data.target, input_data.dataset_id
    )
    panel, _basis, label_notes = panel_with_label_end(
        panel, target_id, "run_prequential_model"
    )
    out = run_prequential(
        panel,
        meta["feature_ids"],
        learner=input_data.learner,
        params=input_data.params,
        steps=input_data.preprocessing,
        checkpoint_every=input_data.checkpoint_every,
    )
    ref = handoff.publish(
        out["predictions"],
        "predictions",
        input_data.run_id,
        input_data.name,
        producer="modeling.run_prequential_model",
    )
    try:
        horizon: Optional[int] = int(str(target_id).rsplit(":", 1)[1])
    except (IndexError, ValueError, TypeError):
        horizon = None
    warnings = list(notes) + list(label_notes)
    if out["n_rows_unusable"]:
        warnings.append(
            f"NOTE: {out['n_rows_unusable']:,} row(s) had a missing feature or "
            "label and were neither learned from nor predicted."
        )
    return RunPrequentialModelResult(
        ref=ref,
        target_id=target_id,
        horizon=horizon,
        learner=out["learner"],
        n_rows=out["n_rows"],
        n_rows_predicted=out["n_rows_predicted"],
        n_rows_learned=out["n_rows_learned"],
        n_rows_unusable=out["n_rows_unusable"],
        first_prediction_date=out["first_prediction_date"],
        checkpoints=out["checkpoints"],
        warnings=warnings,
    )


__all__ = [
    "RUN_PREQUENTIAL_MODEL_DESCRIPTION",
    "RunPrequentialModelInput",
    "RunPrequentialModelResult",
    "run_prequential_model",
]
