"""
The deployed estimator: the full-panel refit after the walk-forward folds.

Walk-forward folds are for out-of-sample validation only; the registered
model is refit on the whole panel so it uses every observation -- through
the SAME pipeline, weighting, adapter, calibration, early stopping and
distribution models the folds used, so the deployed model is the validated
one. Moved out of `engine.run_experiment` unchanged; the engine's helpers
are reached through the module so a test that replaces one reaches this
fit too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from standard_quant_tools._blas import openmp_thread_limit
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import engine as _engine
from standard_quant_tools.modeling.dataset.alignment import LABEL_END_COL
from standard_quant_tools.modeling.preprocessing import (
    FoldContext,
    fit_pipeline,
    legacy_stats,
)
from standard_quant_tools.modeling.samples import SampleIndex, datetime_values
from standard_quant_tools.modeling.specs import ModelSpec
from standard_quant_tools.modeling.validation.distributional import quantile_column


@dataclass
class Refit:
    """What the full-panel refit produced, for the manifest."""

    estimator: Any
    preprocessing_state: Dict[str, Any]
    preprocessing_stats: Dict[str, Any]
    stopping: Any
    distribution_state: Optional[Dict[str, Any]]
    quantile_models: Optional[Dict[str, Any]]


def refit_deployed(
    *,
    model_spec: ModelSpec,
    panel: pd.DataFrame,
    feature_ids: List[str],
    model_columns: Optional[List[str]],
    adapter: Any,
    estimator_cls: Any,
    deployed_params: Dict[str, Any],
    horizon: Optional[int],
    quantile: Any,
    threads_kind: Any,
    budget_asked: Any,
    budget: Any,
    early_stopping_notes: Any,
    row_index: Optional[SampleIndex] = None,
) -> Refit:
    """
    Fit the deployed estimator on the whole panel, as the folds fit theirs.

    `row_index` is the panel's own `SampleIndex` when the caller has it
    already -- the folds convert it once for the run -- and is read off the
    panel otherwise.
    """
    full_features = panel[feature_ids]
    # The same pipeline the folds ran, fitted once on the whole panel. Its
    # state is what gets persisted and what scoring applies; the legacy
    # per-column statistics file is projected from it for one release so an
    # older reader of `preprocessing_stats.json` keeps loading.
    full_state, full_X = fit_pipeline(
        model_spec.preprocessing.resolved_steps,
        full_features,
        FoldContext.from_frame(panel) if row_index is None else row_index.context(),
    )
    full_stats = legacy_stats(full_state)
    if model_columns is not None and list(full_X.columns) != model_columns:
        raise ValidationError(
            "run_model_experiment: the preprocessing pipeline produced "
            f"{list(full_X.columns)[:6]} on the full-panel refit and "
            f"{model_columns[:6]} on the folds. The deployed estimator would "
            "be fitted on different columns than the ones that were validated."
        )
    full_y = _engine._labels(model_spec, panel)
    # The refit runs alone, after the folds, on the whole budget: a forest
    # builds its trees on it and is put back on one thread before it
    # predicts or is written down, so the deployed model carries no budget.
    refit_jobs, refit_openmp_threads = _engine._fit_threads(
        threads_kind,
        budget_asked,
        budget,
        int(full_X.shape[0]) * int(full_X.shape[1]),
    )
    refit_exact = refit_openmp_threads is not None
    final_estimator = _engine._instantiate(
        estimator_cls,
        deployed_params,
        model_spec.random_seed,
        n_jobs=refit_jobs,
        exact_n_jobs=refit_exact,
    )
    # The deployed estimator is calibrated the same way the folds were. A
    # model validated with calibrated probabilities and deployed without
    # would report one threshold's behaviour and exhibit another's.
    final_estimator = _engine._calibrated(
        final_estimator,
        model_spec,
        len(full_y),
        y=full_y,
        row_dates=datetime_values(panel["date"]),
        row_label_end=(
            datetime_values(panel[LABEL_END_COL])
            if LABEL_END_COL in panel.columns
            else None
        ),
    )
    # Refit through the SAME adapter the folds used. The deployed model is
    # what actually scores, so fitting it differently from the one that was
    # validated is the quietest way to make a validation number describe
    # something else -- for a ranker that would mean no grading and no
    # grouping at all.
    # WEIGHTED THE SAME WAY THE FOLDS WERE. This passed None, so a model
    # validated under weighting.method='time_decay' was DEPLOYED
    # UNWEIGHTED while the manifest still recorded the weighted config --
    # which is precisely what the comment above says not to do. On a
    # regime-switching panel the two fits disagreed in sign on 4 of 10
    # as-of predictions, Spearman 0.75.
    #
    # `_fold_sample_weights` needs only `date`, `entity` and optionally the
    # label-end column, all of which the full panel carries, so this is the
    # same function the folds call rather than a second weighting path.
    full_index = SampleIndex.from_frame(panel) if row_index is None else row_index
    full_weights = _engine._fold_sample_weights(model_spec, full_index)
    full_arrays = _engine.with_auxiliary(
        model_spec,
        adapter.prepare(model_spec, full_index, full_X, full_y, full_weights),
        panel,
    )
    with openmp_thread_limit(refit_openmp_threads):
        refit_stopping = _engine._fit(
            final_estimator,
            full_arrays.X,
            full_arrays.y,
            full_arrays.sample_weight,
            group=full_arrays.group,
            index=full_arrays.index,
            horizon=horizon,
            notes=early_stopping_notes,
            columns=full_arrays.columns,
            auxiliary=full_arrays.auxiliary,
        )
        # The deployed distribution, fitted the way the folds' were: one
        # quantile model per level on the full panel, and a conformal
        # radius read off held-out blocks of it. Persisted with the model
        # so scoring emits the same columns the validation reported on.
        distribution_state: "Dict[str, Any] | None" = None
        quantile_models: "Dict[str, Any] | None" = None
        if quantile is not None or model_spec.intervals is not None:
            distribution_state = {
                "quantiles": [float(q) for q in model_spec.quantiles],
                "columns": {quantile_column(q): float(q) for q in model_spec.quantiles},
                "conformal": None,
            }
            if quantile is not None:
                fitted = _engine._fit_quantile_models(
                    estimator_cls,
                    quantile,
                    deployed_params,
                    model_spec,
                    full_arrays,
                    n_jobs=refit_jobs,
                    exact_n_jobs=refit_exact,
                    horizon=horizon,
                    notes=early_stopping_notes,
                )
                quantile_models = {quantile_column(q): m for q, m in fitted.items()}
            if model_spec.intervals is not None:
                radius, n_calibration = _engine._conformal_radius(
                    estimator_cls,
                    deployed_params,
                    model_spec,
                    full_arrays,
                    n_jobs=refit_jobs,
                    exact_n_jobs=refit_exact,
                    horizon=horizon,
                    notes=early_stopping_notes,
                )
                distribution_state["conformal"] = {
                    "method": model_spec.intervals.method,
                    "alpha": float(model_spec.intervals.alpha),
                    "calibration_folds": int(model_spec.intervals.calibration_folds),
                    "radius": float(radius),
                    "n_calibration": int(n_calibration),
                }
    return Refit(
        estimator=final_estimator,
        preprocessing_state=full_state,
        preprocessing_stats=full_stats,
        stopping=refit_stopping,
        distribution_state=distribution_state,
        quantile_models=quantile_models,
    )


__all__ = ["Refit", "refit_deployed"]
