"""
One walk-forward fold, from its rows to its recorded outcome.

`run_experiment` decides the schedule -- the folds, the purge, the budget
-- and summarizes what the folds produced. Everything in between is here:
a fold's rows taken and purged, preprocessed (or read from the fold
cache), its parameters chosen by an inner search on its training rows
alone, fitted, scored on its test rows, and recorded in fold order. The
refit uses the same search, on the whole panel.

The fit-level helpers it calls -- `_fit`, `_preprocess`, `_instantiate`,
`_predict_fold` and the rest -- stay in `engine` and are reached through
that module at call time, so one definition serves the folds, the search
and the refit.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from standard_quant_tools._blas import openmp_thread_limit, single_threaded_blas
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import engine as _engine
from standard_quant_tools.modeling.dataset.alignment import LABEL_END_COL
from standard_quant_tools.modeling.preprocessing.base import datetime_values
from standard_quant_tools.modeling.samples import SampleIndex
from standard_quant_tools.modeling.validation.diagnostics import fold_feature_importance
from standard_quant_tools.modeling.validation.distributional import (
    distributional_metrics,
    quantile_column,
)
from standard_quant_tools.modeling.validation.metrics import (
    cross_sectional_ic,
    summarize_cross_sectional_ic,
)
from standard_quant_tools.modeling.validation.permutation import permutation_importance
from standard_quant_tools.modeling.validation.search import (
    inner_fold_count,
    n_search_candidates,
    search_best_params,
    search_pool_workers,
)
from standard_quant_tools.modeling.validation.walk_forward import contiguous_runs

#: The per-date series a headline can be the mean of, and the correlation
#: each one is.
_SERIES_METHOD = {"cs_rank_ic": "spearman", "cs_ic": "pearson"}


def _headline_scorer(
    adapter: Any,
    model_spec: Any,
    estimator: Any,
    test_y: Any,
    test_dates: Optional[np.ndarray],
    train_y: Optional[np.ndarray],
):
    """
    `score(frame)`: the fold's headline metric on `frame`, the number the
    fold's own metrics report under `adapter.headline`.

    A headline that is the mean of a per-date IC series is computed alone,
    the same calls `regression_metrics` and `ranking_metrics` make for it,
    so a permuted frame does not pay for the rest of the metric suite. Any
    other headline is read off the fold's full metrics.
    """
    series = adapter.headline_series
    method = _SERIES_METHOD.get(series or "")
    if (
        method is not None
        and test_dates is not None
        and adapter.headline == f"{series}_mean"
    ):

        def score(frame: pd.DataFrame) -> float:
            values = adapter.score(estimator, frame)
            ic = cross_sectional_ic(
                np.asarray(test_y, dtype=float),
                np.asarray(values, dtype=float),
                test_dates,
                method,
            )
            return summarize_cross_sectional_ic(ic, series)[adapter.headline]

        return score

    def score(frame: pd.DataFrame) -> float:
        return _engine._predict_fold(
            adapter,
            model_spec,
            estimator,
            frame,
            test_y,
            test_dates,
            train_y=train_y,
        )[0].get(adapter.headline, float("nan"))

    return score


class FoldExecutor:
    """
    The folds of one experiment: built once per run with what every fit of
    the run shares, then `run` over the plan's folds. What the folds
    produced is left on the instance -- `fold_metrics`, `fold_records`,
    `oos_prediction_frames` and the rest -- for the run to summarize.
    """

    def __init__(
        self,
        *,
        model_spec: Any,
        adapter: Any,
        estimator_cls: Any,
        panel: pd.DataFrame,
        dates: pd.Index,
        date_code: np.ndarray,
        feature_ids: List[str],
        feature_matrix: np.ndarray,
        panel_has_missing: bool,
        estimator_accepts_missing: bool,
        horizon: Optional[int],
        quantile: Any,
        budget: int,
        budget_asked: Any,
        threads_kind: Optional[str],
        search_on_pool: bool,
        cache: Any,
        fold_cache: Any,
        projectable: bool,
        has_label_end: bool,
        purge_basis: Any,
        is_cpcv: bool,
        early_stopping_notes: List[Any],
    ) -> None:
        self.model_spec = model_spec
        self.adapter = adapter
        self.estimator_cls = estimator_cls
        self.panel = panel
        self.dates = dates
        self.date_code = date_code
        self.feature_ids = feature_ids
        self.feature_matrix = feature_matrix
        self.panel_has_missing = panel_has_missing
        self.estimator_accepts_missing = estimator_accepts_missing
        self.horizon = horizon
        self.quantile = quantile
        self.budget = budget
        self.budget_asked = budget_asked
        self.threads_kind = threads_kind
        self.search_on_pool = search_on_pool
        self.cache = cache
        # The caller's own cache, or None when the run keeps a private one
        # (`cache` is then that one, and a finished fold's entries are
        # dropped from it).
        self.fold_cache = fold_cache
        self.projectable = projectable
        self.has_label_end = has_label_end
        self.purge_basis = purge_basis
        self.is_cpcv = is_cpcv
        # Shared with the refit, which appends its own fits' notes.
        self.early_stopping_notes = early_stopping_notes
        # Every row's date, entity and label end, converted once for the
        # run. A fold's rows are a boolean mask of the panel's, so the
        # mask applied to these is exactly what converting the fold's own
        # columns gives -- which the fold did three times over, and for a
        # string entity column that made a Python object per row each time.
        # None without an entity column: the fold then converts its own
        # frame, and refuses it there as it always did.
        self.row_index: "SampleIndex | None" = None
        if "entity" in panel.columns:
            self.row_index = SampleIndex.from_frame(panel)
        self.fold_metrics: List[Dict[str, float]] = []
        self.fold_importance: List[Any] = []
        self.fold_permutation: List[Any] = []
        # The columns the ESTIMATOR sees: the pipeline's output, which is the
        # dataset's feature columns for every step that maps columns onto
        # themselves and something else for a step that adds or replaces them
        # (a missingness indicator, a PCA). Importance is labelled by these,
        # not by `feature_ids`, and every fold and the refit must agree on
        # them or the per-fold vectors could not be summarized.
        self.model_columns: "List[str] | None" = None
        self.fold_records: List[Dict[str, Any]] = []
        self.fold_weights: List[float] = []
        # The dates some completed fold tested on: the rows the out-of-sample
        # metrics are averaged over, and so the rows whose labels the effective
        # sample size is measured on.
        self.tested_dates = np.zeros(len(self.dates), dtype=bool)
        # metric prefix -> list of each fold's per-date IC series.
        self.pooled_ic: Dict[str, List[pd.Series]] = {}
        self.oos_prediction_frames = []
        self.n_purged_total = 0
        # Skipped folds were previously invisible: the result reported only how
        # many folds SURVIVED, so a run where 8 of 10 folds were dropped looked
        # identical to a clean 2-fold run.
        self.skipped: List[Dict[str, str]] = []
        # One entry per fold that ran a hyperparameter search, so a reader can
        # see whether the chosen parameters were stable across folds or whether
        # each fold picked something different -- the latter means the search
        # was fitting noise, and the report is the only place that shows it.
        self.search_reports: List[Dict[str, Any]] = []
        # Folds prepared and not skipped: the number the next completed fold
        # will carry. One at a time it is `len(fold_records)`; it is counted
        # separately so that it is the same number when the fits run later.
        self.n_ready = 0

    # A fold runs in three steps. `prepare` takes it up to its fit on
    # the calling thread, in fold order, so the skips, the purge count, the
    # fold cache and the refusals happen exactly as they did in one loop.
    # `fit` is the fit and everything read off it; it touches no
    # state shared between folds, so it is the part that can run beside
    # other folds. `record` appends the outcome, again in fold order,
    # so nothing recorded depends on which fit finished first.
    def run(self, folds: List[Any], fold_workers: int, fold_n_jobs: int) -> None:
        """Every fold in order, or `fold_workers` of them fitted side by side."""
        if fold_workers == 1:
            for fold in folds:
                prepared = self.prepare(fold)
                if prepared is not None:
                    self.record(prepared, self.fit(prepared, fold_n_jobs))
        else:
            _engine._run_folds_side_by_side(
                folds,
                self.prepare,
                self.fit,
                self.record,
                fold_workers,
                fold_n_jobs,
            )

    def search(self, frame: pd.DataFrame, *, prefix: str):
        """
        Choose estimator parameters on `frame` alone: an inner walk-forward
        under the spec's embargo, purged on each row's own label end, every
        candidate scored the way the real fit will run it -- the same
        preprocessing, the same weighting, the adapter's own score, so the
        search cannot select for a pipeline that is never used. `prefix`
        keys the inner folds' matrices in the cache: they are a function of
        the frame and the search's shape, not of the candidate, so each
        inner fold is preprocessed once rather than once per candidate.

        The folds call this on their training rows; the refit calls it on
        the full panel, which is how the deployed estimator comes to carry
        parameters a search actually chose (findings D14).

        Candidates scored side by side share the budget the way folds do:
        each gets `budget // workers` threads, `workers` being the pool
        `search_best_params` runs (`search_pool_workers`, one rule for
        both). Each candidate was handed the whole budget inside a pool of
        budget-many workers, so a random-forest grid at a budget of 4 ran
        sixteen tree builders and each histogram-boosting candidate started
        an OpenMP team on every core. Candidates scored one at a time get
        the whole budget, as before.
        """
        adapter = self.adapter
        budget = self.budget
        budget_asked = self.budget_asked
        cache = self.cache
        early_stopping_notes = self.early_stopping_notes
        estimator_cls = self.estimator_cls
        feature_ids = self.feature_ids
        has_label_end = self.has_label_end
        horizon = self.horizon
        model_spec = self.model_spec
        projectable = self.projectable
        purge_basis = self.purge_basis
        search_on_pool = self.search_on_pool
        threads_kind = self.threads_kind
        n_inner = inner_fold_count(
            int(frame["date"].nunique()),
            model_spec.search.inner_splits,
            model_spec.validation.embargo,
        )
        pool_workers = search_pool_workers(
            model_spec.search.method,
            n_search_candidates(model_spec.search),
            n_inner,
            budget,
        )
        candidate_share = max(1, budget // pool_workers)

        def _fit_predict(params, inner_train, inner_test, fold_index):
            inner_key = f"{prefix}{fold_index}"
            matrices = cache.lookup(inner_key, feature_ids)
            if matrices is None:
                matrices = _engine._preprocess(
                    model_spec, inner_train, inner_test, feature_ids
                )
                cache.store(inner_key, feature_ids, *matrices, projectable=projectable)
            inner_train_X, inner_test_X = matrices
            fit_jobs, openmp_threads = _engine._fit_threads(
                threads_kind,
                budget_asked,
                candidate_share,
                int(inner_train_X.shape[0]) * int(inner_train_X.shape[1]),
            )
            candidate = _engine._instantiate(
                estimator_cls,
                params,
                model_spec.random_seed,
                n_jobs=fit_jobs,
                exact_n_jobs=openmp_threads is not None,
            )
            inner_index = SampleIndex.from_frame(inner_train)
            inner_arrays = _engine.with_auxiliary(
                model_spec,
                adapter.prepare(
                    model_spec,
                    inner_index,
                    inner_train_X,
                    _engine._labels(model_spec, inner_train),
                    _engine._fold_sample_weights(model_spec, inner_index),
                ),
                inner_train,
            )
            with openmp_thread_limit(openmp_threads):
                _engine._fit(
                    candidate,
                    inner_arrays.X,
                    inner_arrays.y,
                    inner_arrays.sample_weight,
                    group=inner_arrays.group,
                    index=inner_arrays.index,
                    horizon=horizon,
                    notes=early_stopping_notes,
                    columns=inner_arrays.columns,
                    auxiliary=inner_arrays.auxiliary,
                )
                # The adapter's score, so a search on a ranker selects using
                # the ordering score the real fit will produce rather than
                # whatever `predict` happens to return.
                predictions = adapter.score(candidate, inner_test_X)
            probabilities = predictions if model_spec.task == "classification" else None
            return predictions, probabilities

        # When the search scores its candidates side by side, every
        # candidate's fit runs on one BLAS thread, as the walk-forward
        # folds' do (see `_run_folds_side_by_side`) -- the first candidate,
        # which runs alone to fill the cache, included, so one search's
        # scores all come from the same BLAS setting.
        fit_predict = _fit_predict
        if search_on_pool:

            def fit_predict(params, inner_train, inner_test, fold_index):
                with single_threaded_blas():
                    return _fit_predict(params, inner_train, inner_test, fold_index)

        return search_best_params(
            task=model_spec.task,
            ranking_spec=model_spec.ranking,
            search_spec=model_spec.search,
            base_params=model_spec.estimator.params,
            train_frame=frame,
            feature_ids=feature_ids,
            random_seed=model_spec.random_seed,
            fit_predict=fit_predict,
            # The inner folds are cut under the SAME discipline as the outer
            # ones: the spec's embargo, and a purge on each row's own label
            # end. They were cut with neither, so the candidate that won was
            # the one that scored best on training rows whose labels had
            # already seen the inner test window.
            embargo=model_spec.validation.embargo,
            # The column itself, which the search reads as instants: its
            # `to_numpy()` built a Timestamp per row on a zoned panel.
            label_end=(frame[LABEL_END_COL] if has_label_end else None),
            purge_basis=purge_basis,
            max_parallelism=budget,
            # The report says what the spec asked for: 'auto', not this
            # machine's count.
            reported_parallelism=budget_asked,
        )

    def prepare(self, fold: Any) -> "Dict[str, Any] | None":
        """One fold up to its fit, or None when the fold is skipped (and
        recorded in `skipped`)."""
        cache = self.cache
        date_code = self.date_code
        dates = self.dates
        estimator_accepts_missing = self.estimator_accepts_missing
        feature_ids = self.feature_ids
        feature_matrix = self.feature_matrix
        model_spec = self.model_spec
        panel = self.panel
        panel_has_missing = self.panel_has_missing
        projectable = self.projectable
        skipped = self.skipped
        train_dates = dates[fold.train_positions]
        test_dates = dates[fold.test_positions]
        in_train = np.zeros(len(dates), dtype=bool)
        in_train[fold.train_positions] = True
        in_test = np.zeros(len(dates), dtype=bool)
        in_test[fold.test_positions] = True
        train_mask = in_train[date_code]
        test_mask = in_test[date_code]

        # ── Target-overlap purge ──────────────────────────────────────────
        # A forward-return label on training row t is only finished once
        # bar t+horizon prints. With embargo < horizon that bar lies inside
        # the test window, so the row's LABEL is built from test-period
        # prices even though its FEATURES are entirely in the past. The
        # embargo alone never enforced this (WalkForwardSplit is not given
        # the horizon at all), so horizon=20/embargo=0 trained on 20 labels
        # that had already seen the test period.
        #
        # The rows are the PLAN's: a training row is purged when the bars
        # its label spans overlap a test block, decided per contiguous
        # block by walk_forward.label_overlap_mask -- the rule the inner
        # hyperparameter search shares -- on each row's own recorded
        # label_end_date, which also handles entities on different
        # calendars. Applied to the row mask in place so the fold is taken
        # ONCE; selecting and then dropping made a second full copy of the
        # training block, 11.5 ms on 100,000 rows.
        if fold.purged_rows is not None and fold.purged_rows.size:
            train_mask[fold.purged_rows] = False
            self.n_purged_total += int(fold.purged_rows.size)

        train_df = panel[train_mask]
        test_df = panel[test_mask]

        if train_df.empty or test_df.empty:
            skipped.append(
                {
                    "test_start": str(pd.Timestamp(test_dates[0]).date()),
                    "reason": (
                        "no training rows survived the target-overlap purge"
                        if train_df.empty and self.n_purged_total > 0
                        else "empty train or test slice"
                    ),
                }
            )
            return None

        # ── What each feature IS in this fold, before anything imputes ────
        # A column that is missing in EVERY training row of a fold has no
        # median; the impute step fell back to its constant and the fold
        # trained on a feature that does not exist there, while the run
        # reported full fold coverage and averaged that fold's importance
        # in with the rest (findings D18: five of eight folds, 8.87% of the
        # importance on a feature present in three). Refused by name, and
        # the per-fold rate recorded beside the averaged importance.
        fold_missing: "Dict[str, float] | None" = None
        if panel_has_missing:
            fold_missing = _engine._training_missing_rates(
                feature_matrix[train_mask], feature_ids
            )
            _engine._refuse_absent_features(
                fold_missing, self.n_ready, test_dates, model_spec
            )

        train_y = _engine._labels(model_spec, train_df)
        test_y = _engine._labels(model_spec, test_df)
        # A fold whose training window happens to land entirely on one
        # side of a binary target can't fit a classifier at all (sklearn
        # raises deep inside .fit()) -- skip it, same as an empty
        # train/test slice above, rather than letting the whole
        # experiment crash over one unlucky window.
        if model_spec.task == "classification" and len(np.unique(train_y)) < 2:
            skipped.append(
                {
                    "test_start": str(pd.Timestamp(test_dates[0]).date()),
                    "reason": "training window contained only one class",
                }
            )
            return None
        # The survival analogue: a window in which every row was censored
        # has no observed event and therefore no ordering to learn.
        if model_spec.task == "survival" and train_y[:, 1].sum() == 0:
            skipped.append(
                {
                    "test_start": str(pd.Timestamp(test_dates[0]).date()),
                    "reason": "training window contained no observed event",
                }
            )
            return None

        # From the cache when a run over the same dataset and fold has
        # fitted this pipeline already -- exactly, for a column-wise
        # pipeline, even when that run had more features than this one.
        row_index = self.row_index
        train_index = None if row_index is None else row_index.take(train_mask)
        cached = cache.lookup(fold.preprocessing_hash, feature_ids)
        if cached is None:
            train_X, test_X = _engine._preprocess(
                model_spec,
                train_df,
                test_df,
                feature_ids,
                pd.DataFrame(
                    feature_matrix[train_mask],
                    index=train_df.index,
                    columns=feature_ids,
                ),
                pd.DataFrame(
                    feature_matrix[test_mask],
                    index=test_df.index,
                    columns=feature_ids,
                ),
                train_ctx=None if train_index is None else train_index.context(),
                test_ctx=(
                    None if row_index is None else row_index.take(test_mask).context()
                ),
            )
            cache.store(
                fold.preprocessing_hash,
                feature_ids,
                train_X,
                test_X,
                projectable=projectable,
            )
        else:
            train_X, test_X = cached
        if panel_has_missing and not estimator_accepts_missing:
            _engine._refuse_missing_after_preprocessing(
                train_X, test_X, model_spec, "run_model_experiment"
            )
        # What each training row IS -- its date, entity and label end --
        # beside what it contains. The weights, the adapter and the
        # conformal calibration are defined on this, not on the frame.
        if train_index is None:
            train_index = SampleIndex.from_frame(train_df)
        sample_weight = _engine._fold_sample_weights(model_spec, train_index)
        fold_columns = list(train_X.columns)
        if self.model_columns is None:
            self.model_columns = fold_columns
        elif fold_columns != self.model_columns:
            raise ValidationError(
                "run_model_experiment: the preprocessing pipeline produced "
                f"{len(fold_columns)} columns on this fold and "
                f"{len(self.model_columns)} on an earlier one. A step whose output "
                "columns depend on the rows it was fitted on cannot be "
                "summarized across folds; every registered step emits a "
                "column set that depends only on its input columns."
            )
        self.n_ready += 1
        return {
            "fold": fold,
            "train_dates": train_dates,
            "test_dates": test_dates,
            "train_df": train_df,
            "test_df": test_df,
            "fold_missing": fold_missing,
            "train_y": train_y,
            "test_y": test_y,
            "train_X": train_X,
            "test_X": test_X,
            "train_index": train_index,
            "sample_weight": sample_weight,
            "fold_columns": fold_columns,
        }

    def fit(self, prepared: Dict[str, Any], n_jobs: int) -> Dict[str, Any]:
        """The fit of one prepared fold and everything read off it."""
        adapter = self.adapter
        budget_asked = self.budget_asked
        early_stopping_notes = self.early_stopping_notes
        estimator_cls = self.estimator_cls
        horizon = self.horizon
        model_spec = self.model_spec
        quantile = self.quantile
        threads_kind = self.threads_kind
        fold = prepared["fold"]
        train_df, test_df = prepared["train_df"], prepared["test_df"]
        train_X, test_X = prepared["train_X"], prepared["test_X"]
        train_y, test_y = prepared["train_y"], prepared["test_y"]

        fold_params = model_spec.estimator.params
        search_report = None
        if model_spec.search is not None:
            # The inner folds are a function of this outer fold and the
            # search's shape, not of the candidate, so their matrices are
            # keyed under the outer fold's hash and fitted once per inner
            # fold rather than once per candidate per inner fold.
            fold_params, search_report = self.search(
                train_df,
                prefix=f"{fold.preprocessing_hash}/inner/{model_spec.search.inner_splits}/",
            )

        # The fold's n_jobs, or for an OpenMP estimator the threads its
        # runtime is held to -- one under 'auto' on a matrix this small.
        # Taken after the search, whose candidates set their own.
        fit_jobs, openmp_threads = _engine._fit_threads(
            threads_kind,
            budget_asked,
            n_jobs,
            int(train_X.shape[0]) * int(train_X.shape[1]),
        )
        exact = openmp_threads is not None
        estimator = _engine._instantiate(
            estimator_cls,
            fold_params,
            model_spec.random_seed,
            n_jobs=fit_jobs,
            exact_n_jobs=exact,
        )
        arrays = _engine.with_auxiliary(
            model_spec,
            adapter.prepare(
                model_spec,
                prepared["train_index"],
                train_X,
                train_y,
                prepared["sample_weight"],
            ),
            train_df,
        )
        # Calibration is fitted INSIDE the training window, on folds held out
        # from it, so the map never sees a label the estimator memorized --
        # and never sees a test row at all.
        estimator = _engine._calibrated(
            estimator,
            model_spec,
            len(arrays.y),
            y=arrays.y,
            row_dates=arrays.index.dates,
            row_label_end=arrays.index.label_end,
        )
        with openmp_thread_limit(openmp_threads):
            stopping = _engine._fit(
                estimator,
                arrays.X,
                arrays.y,
                arrays.sample_weight,
                group=arrays.group,
                index=arrays.index,
                horizon=horizon,
                notes=early_stopping_notes,
                columns=arrays.columns,
                auxiliary=arrays.auxiliary,
            )

            metrics, prediction_values, fold_ic = _engine._predict_fold(
                adapter,
                model_spec,
                estimator,
                test_X,
                test_y,
                datetime_values(test_df["date"]),
                train_y=train_y,
            )
            # ── The distribution beside the point ────────────────────────
            # One more fit per requested quantile, on the same rows, and a
            # conformal radius read off held-out date blocks inside this
            # training window; both become OOS columns beside `prediction`,
            # which is left exactly as the base fit produced it, and
            # metrics beside the point metrics.
            distribution_columns: Dict[str, np.ndarray] = {}
            if model_spec.auxiliary_targets and hasattr(estimator, "predict_all"):
                joint = estimator.predict_all(test_X.to_numpy())
                truth = _engine._auxiliary_labels(model_spec, test_df)
                for column, name in enumerate(model_spec.auxiliary_targets):
                    values = joint[:, column + 1]
                    distribution_columns[f"prediction__{name}"] = values
                    metrics[f"mae__{name}"] = float(
                        np.mean(np.abs(values - truth[:, column]))
                    )
            quantile_values: Dict[float, np.ndarray] = {}
            if quantile is not None:
                for q, model in _engine._fit_quantile_models(
                    estimator_cls,
                    quantile,
                    fold_params,
                    model_spec,
                    arrays,
                    n_jobs=fit_jobs,
                    exact_n_jobs=exact,
                    horizon=horizon,
                    notes=early_stopping_notes,
                ).items():
                    quantile_values[q] = np.asarray(model.predict(test_X.to_numpy()))
                    distribution_columns[quantile_column(q)] = quantile_values[q]
            lower = upper = None
            if model_spec.intervals is not None:
                from .intervals import (
                    conditional_diagnostics,
                    fit_interval,
                    interval_bounds,
                )

                calibration = fit_interval(
                    estimator_cls,
                    fold_params,
                    model_spec,
                    arrays,
                    frame=train_df,
                    feature_ids=self.feature_ids,
                    n_jobs=fit_jobs,
                    exact_n_jobs=exact,
                    horizon=horizon,
                    notes=early_stopping_notes,
                )
                lower, upper = interval_bounds(
                    prediction_values, distribution_columns, calibration, test_df
                )
                if model_spec.intervals.diagnostic_feature is not None:
                    metrics.update(
                        conditional_diagnostics(
                            test_df,
                            model_spec.intervals.diagnostic_feature,
                            test_y,
                            lower,
                            upper,
                        )
                    )
                distribution_columns["lower"] = lower
                distribution_columns["upper"] = upper
        if distribution_columns:
            metrics.update(
                distributional_metrics(
                    test_y,
                    quantile_values,
                    lower=lower,
                    upper=upper,
                    alpha=(
                        float(model_spec.intervals.alpha)
                        if model_spec.intervals is not None
                        else None
                    ),
                )
            )
        return {
            "search_report": search_report,
            "metrics": metrics,
            "prediction_values": prediction_values,
            "fold_ic": fold_ic,
            "distribution_columns": distribution_columns,
            "early_stopping": (
                None if stopping is None else stopping.report(estimator)
            ),
            "stacking": (
                estimator.stack_report() if hasattr(estimator, "stack_report") else None
            ),
            "importance": fold_feature_importance(estimator, prepared["fold_columns"]),
            # SCORED BY THE FOLD'S OWN PATH. The headline the fold already
            # reports in `metrics` above, so a drop is in that number --
            # not a second metric invented here. The estimator is fitted
            # and the test rows are sliced, which is why this is the only
            # place it can be cheap.
            "permutation": (
                permutation_importance(
                    _headline_scorer(
                        adapter,
                        model_spec,
                        estimator,
                        test_y,
                        datetime_values(test_df["date"]),
                        train_y,
                    ),
                    test_X,
                    datetime_values(test_df["date"]),
                    columns=prepared["fold_columns"],
                    n_repeats=int(model_spec.permutation_importance.n_repeats),
                    seed=int(model_spec.permutation_importance.seed),
                )
                if model_spec.permutation_importance is not None
                else None
            ),
        }

    def record(self, prepared: Dict[str, Any], outcome: Dict[str, Any]) -> None:
        """Append one fitted fold's outcome to the run's records."""
        cache = self.cache
        dates = self.dates
        fold_cache = self.fold_cache
        fold_importance = self.fold_importance
        fold_metrics = self.fold_metrics
        fold_permutation = self.fold_permutation
        fold_records = self.fold_records
        fold_weights = self.fold_weights
        is_cpcv = self.is_cpcv
        oos_prediction_frames = self.oos_prediction_frames
        pooled_ic = self.pooled_ic
        search_reports = self.search_reports
        tested_dates = self.tested_dates
        fold = prepared["fold"]
        train_dates, test_dates = prepared["train_dates"], prepared["test_dates"]
        train_df, test_df = prepared["train_df"], prepared["test_df"]
        metrics = outcome["metrics"]
        if outcome["search_report"] is not None:
            search_reports.append(outcome["search_report"])
        # Every fold's per-date IC dates are kept so the OOS dispersion
        # statistics can be computed once over the pooled series -- see
        # aggregate_cross_sectional_ic for why averaging per-fold std/ICIR
        # is a different quantity.
        for ic_key, ic_values in outcome["fold_ic"].items():
            pooled_ic.setdefault(ic_key, []).append(ic_values)
        # Per-fold detail is retained, not only its contribution to the
        # average: one averaged number cannot show performance decay over
        # time, reveal which regime drove the result, or expose that a
        # single fold carried everything.
        fold_records.append(
            {
                "fold": len(fold_records),
                "train_start": str(pd.Timestamp(train_dates[0]).date()),
                # The date range actually FIT, after label-overlap purging.
                # This reported the scheduled window end, so a fold whose
                # last two weeks were entirely purged still claimed to have
                # trained through them -- lineage describing the split that
                # was planned rather than the one that ran.
                "train_end": str(pd.Timestamp(train_df["date"].max()).date()),
                # Kept alongside it: the difference between the two is
                # exactly how much the purge removed, which is worth being
                # able to see rather than having to infer.
                "scheduled_train_end": str(pd.Timestamp(train_dates[-1]).date()),
                "test_start": str(pd.Timestamp(test_dates[0]).date()),
                "test_end": str(pd.Timestamp(test_dates[-1]).date()),
                # The test BLOCKS, one per contiguous run of dates. Under cpcv
                # a fold's test set is several blocks with training dates
                # between them, and the start..end span above read as one
                # window: 1,912 rows against n_test_rows 1,304.
                "test_blocks": [
                    {
                        "start": str(pd.Timestamp(dates[first]).date()),
                        "end": str(pd.Timestamp(dates[last]).date()),
                    }
                    for first, last in contiguous_runs(fold.test_positions)
                ],
                "n_train_rows": int(len(train_df)),
                "n_test_rows": int(len(test_df)),
                "metrics": metrics,
                # Each feature's missing rate in the rows this fold trained
                # on; None when the panel carries no holes at all.
                "missing_rate_train": prepared["fold_missing"],
                # What determined this fold's estimator: dataset, rows,
                # pipeline, estimator, parameters, seed. Two runs that
                # agree here fitted the same thing.
                "node_hash": fold.node_hash,
            }
        )
        # EVERY ENTRY UNDER THIS FOLD'S KEY IS NOW DEAD. The key is
        # content-hashed per fold, so nothing can look it up again -- and
        # without this the train and test matrices of every completed fold
        # stayed resident until the run ended. Only for a cache this run
        # OWNS: a caller that passed its own `fold_cache` is reusing
        # entries across runs by definition, and evicting them would turn
        # its cache into a miss-generator.
        if fold_cache is None:
            cache.drop(fold.preprocessing_hash)
        if outcome["early_stopping"] is not None:
            # The stopping rule of histogram boosting or an MLP as this fold
            # ran it: the validation dates, the rows the embargo left out,
            # and the iterations (epochs) it ran; or why it was off. Absent
            # for every fit the library left as scikit-learn runs it.
            fold_records[-1]["early_stopping"] = outcome["early_stopping"]
        if outcome["stacking"] is not None:
            # A stacked estimator's learned combination in this fold: the
            # non-negative weight and intercept fitted on its inner
            # out-of-sample predictions, the rows they covered, and each
            # base's correlation with the target over them.
            fold_records[-1]["stacking"] = outcome["stacking"]
        # Weight by out-of-sample prediction count -- see
        # average_fold_metrics for why equal weighting distorts the
        # headline number when coverage varies across folds.
        fold_weights.append(float(len(test_df)))
        tested_dates[fold.test_positions] = True
        fold_metrics.append(metrics)
        fold_importance.append(outcome["importance"])
        if outcome["permutation"] is not None:
            fold_permutation.append(outcome["permutation"])
        oos_frame = pd.DataFrame(
            {
                "date": test_df["date"].to_numpy(),
                "entity": test_df["entity"].to_numpy(),
                "prediction": outcome["prediction_values"],
                **outcome["distribution_columns"],
            }
        )
        if is_cpcv:
            # Under combinatorial CV a (date, entity) is predicted once per
            # path it was tested in, so the row is not unique without the
            # path that produced it. Additive: every consumer that reads the
            # three canonical columns still can, and the ones that need one
            # prediction per row refuse a cpcv model by name.
            oos_frame["path"] = len(fold_records) - 1
        oos_prediction_frames.append(oos_frame)
