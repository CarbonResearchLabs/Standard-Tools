"""
Work done once rather than many times must leave every number as it was.

Each case here pins a faster path against the slower one it stands in for,
compared exactly -- bytes, not tolerances:

- the long frame stacked column by column against the per-entity copy,
  insert and concatenate it replaced;
- the first-occurrence ranks of each date's cross-section read off one
  padded grid against the segmented lexsort, and the quantile shape built
  on them against the shape grouped by date and bucket;
- `compare_feature_sets`' two summaries, which now read the statistics the
  comparison computed, against `summarize_feature_set` on each side;
- the folds' row contexts cut from the panel's once against each fold
  reading its own frame.
"""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import folds as folds_module
from standard_quant_tools.modeling.analysis import feature_report
from standard_quant_tools.modeling.analysis.feature_selection import (
    compare_feature_sets,
    summarize_feature_set,
)
from standard_quant_tools.modeling.dataset import alignment
from standard_quant_tools.modeling.dataset.builder import _check_entity_output
from standard_quant_tools.modeling.engine import run_experiment
from standard_quant_tools.modeling.specs import (
    EstimatorSpec,
    ModelSpec,
    PreprocessingSpec,
    ValidationSpec,
)

# ---------------------------------------------------------------- stacking


def _entity_frames(rng, n_entities, n_dates, *, gaps=True, int_column=False):
    index = pd.bdate_range("2021-01-04", periods=n_dates, name="date")
    features, targets, ends = {}, {}, {}
    for i in range(n_entities):
        rows = index
        if gaps and n_dates > 3:
            rows = index[rng.random(n_dates) > 0.2]
        frame = pd.DataFrame(
            {
                "f_a": rng.normal(size=len(rows)),
                "f_b": rng.normal(size=len(rows)),
            },
            index=rows,
        )
        if len(rows):
            frame.iloc[0, 0] = np.nan
            frame.iloc[-1, 1] = -0.0
        if int_column:
            frame["f_c"] = np.arange(len(rows), dtype=np.int64)
        symbol = f"E{i:02d}"
        features[symbol] = frame
        # The target covers a different set of bars from the features.
        target_rows = index[: max(n_dates - 2, 0)]
        targets[symbol] = pd.Series(rng.normal(size=len(target_rows)), target_rows)
        ends[symbol] = pd.Series(target_rows + pd.Timedelta(days=7), target_rows)
    return features, targets, ends


def _stack_both_ways(monkeypatch, features, targets, ends, extra=None):
    fast = alignment._stack(features, targets, ends, extra, None)
    with monkeypatch.context() as patch:
        patch.setattr(alignment, "_stack_columns", lambda *_: None)
        slow = alignment._stack(features, targets, ends, extra, None)
    return fast, slow


@pytest.mark.parametrize(
    "n_entities,n_dates,int_column",
    [(1, 1, False), (3, 40, False), (5, 30, True), (2, 0, False)],
)
def test_stacked_frame_matches_the_per_entity_concatenation(
    monkeypatch, n_entities, n_dates, int_column
):
    rng = np.random.default_rng(n_entities * 100 + n_dates)
    features, targets, ends = _entity_frames(
        rng, n_entities, n_dates, int_column=int_column
    )
    extra = {"h10": {k: v * 2.0 for k, v in targets.items()}}
    fast, slow = _stack_both_ways(monkeypatch, features, targets, ends, extra)
    assert_frame_equal(fast, slow, check_exact=True)
    for column in fast.columns:
        if fast[column].dtype.kind == "f":
            assert (
                fast[column].to_numpy().tobytes() == slow[column].to_numpy().tobytes()
            )


def test_entities_that_differ_in_dtype_take_the_per_entity_path(monkeypatch):
    rng = np.random.default_rng(3)
    features, targets, ends = _entity_frames(rng, 3, 20)
    features["E01"] = features["E01"].astype({"f_b": np.float32})
    called = []
    original = alignment._stack_columns

    def spy(*args):
        out = original(*args)
        called.append(out is None)
        return out

    monkeypatch.setattr(alignment, "_stack_columns", spy)
    fast = alignment._stack(features, targets, ends, None, None)
    assert called == [True]
    monkeypatch.setattr(alignment, "_stack_columns", lambda *_: None)
    assert_frame_equal(fast, alignment._stack(features, targets, ends, None, None))


def test_stacking_retains_column_name(monkeypatch):
    features, targets, ends = _entity_frames(np.random.default_rng(8), 2, 20)
    for frame in features.values():
        frame.columns.name = "signal"
    fast, slow = _stack_both_ways(monkeypatch, features, targets, ends)
    assert_frame_equal(fast, slow, check_exact=True)


def test_stacking_retains_shared_frame_attributes(monkeypatch):
    features, targets, ends = _entity_frames(np.random.default_rng(8), 2, 20)
    for frame in features.values():
        frame.attrs["feed"] = "test"
    fast, slow = _stack_both_ways(monkeypatch, features, targets, ends)
    assert fast.attrs == slow.attrs == {"feed": "test"}


def test_stacking_retains_duplicate_label_protection(monkeypatch):
    features, targets, ends = _entity_frames(np.random.default_rng(8), 2, 20)
    features["E01"].flags.allows_duplicate_labels = False
    fast, slow = _stack_both_ways(monkeypatch, features, targets, ends)
    assert_frame_equal(fast, slow, check_exact=True)


def test_column_stack_does_not_flatten_a_multiindex():
    features, _, _ = _entity_frames(np.random.default_rng(8), 2, 20)
    for frame in features.values():
        frame.columns = pd.MultiIndex.from_product([["group"], frame.columns])
    assert alignment._stack_columns(features, []) is None


def test_entity_output_with_a_label_the_entity_lacks_is_still_refused():
    index = pd.bdate_range("2022-01-03", periods=5)
    ohlcv = pd.DataFrame({"Close": np.arange(5.0)}, index=index)
    same = pd.Series(np.arange(5.0), index=index)
    assert _check_entity_output(same, "c", "f", ohlcv, "AAA") is same
    extra = pd.Series(
        np.arange(6.0), index=index.append(pd.DatetimeIndex(["2030-01-01"]))
    )
    with pytest.raises(ValidationError, match="'f'"):
        _check_entity_output(extra, "c", "f", ohlcv, "AAA")


# ------------------------------------------------------- quantile shape


def _lexsort_ranks(values, date_codes):
    """The segmented lexsort `_first_ranks_by_date` replaced."""
    n_rows = values.size
    positions = np.arange(n_rows)
    order = np.lexsort((positions, values, date_codes))
    ordered = date_codes[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    sizes = np.diff(np.r_[starts, n_rows])
    within = np.empty(n_rows, dtype=np.int64)
    within[order] = positions - np.repeat(starts, sizes) + 1
    per_row_size = np.empty(n_rows, dtype=np.int64)
    per_row_size[order] = np.repeat(sizes, sizes)
    return within, per_row_size


def _grouped_quantile_shape(panel, feature, n_quantiles):
    """The shape as it was computed before: buckets grouped by date label."""
    frame = panel[["date", feature, "target"]].dropna()
    nan = {
        "quantile_spread": float("nan"),
        "monotonicity": float("nan"),
        "n_quantiles": float(n_quantiles),
    }
    if frame.empty:
        return nan
    values = frame[feature].to_numpy(dtype=float)
    codes = pd.factorize(frame["date"], sort=False)[0]
    within, size = _lexsort_ranks(values, codes)
    with np.errstate(invalid="ignore"):
        buckets = np.clip(np.ceil(within * n_quantiles / size), 1, n_quantiles)
    buckets = buckets.astype(float)
    buckets[size < n_quantiles] = np.nan
    frame = frame.assign(_bucket=buckets).dropna(subset=["_bucket"])
    if frame.empty:
        return nan
    per_date = frame.groupby(["date", "_bucket"])["target"].mean()
    means = per_date.groupby("_bucket").mean().sort_index()
    if len(means) < 2:
        return nan
    spread = float(means.iloc[-1] - means.iloc[0])
    mono = float(
        pd.Series(means.index.astype(float)).corr(
            pd.Series(means.to_numpy()), method="spearman"
        )
    )
    return {
        "quantile_spread": feature_report._safe(spread),
        "monotonicity": feature_report._safe(mono),
        "n_quantiles": float(len(means)),
    }


def _awkward_panel(rng, n_dates, n_entities, *, wide_date=False):
    rows = [
        (d, e) for d in range(n_dates) for e in range(n_entities) if rng.random() > 0.25
    ]
    if wide_date:
        # One date far wider than the rest sends the ranks to the lexsort.
        rows += [(n_dates, e) for e in range(n_entities * 40)]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    dates = pd.Timestamp("2022-01-03") + pd.to_timedelta([d for d, _ in rows], "D")
    values = np.round(rng.normal(size=len(rows)), 1)  # heavy ties
    special = rng.random(len(rows))
    values[special < 0.05] = np.nan
    values[(special >= 0.05) & (special < 0.08)] = np.inf
    values[(special >= 0.08) & (special < 0.11)] = -np.inf
    values[(special >= 0.11) & (special < 0.15)] = -0.0
    values[(special >= 0.15) & (special < 0.19)] = 0.0
    target = rng.normal(size=len(rows))
    target[rng.random(len(rows)) < 0.05] = np.nan
    return pd.DataFrame(
        {
            "date": dates,
            "entity": [f"E{e}" for _, e in rows],
            "x": values,
            "target": target,
        }
    )


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
@pytest.mark.parametrize("fallback", [False, True])
def test_distribution_keeps_original_lag_pairs_and_sorted_turnover(
    monkeypatch, dtype, fallback
):
    from standard_quant_tools.modeling.features import transforms

    if fallback:
        monkeypatch.setattr(transforms, "HAS_CPP", False)
        monkeypatch.setattr(feature_report, "_nancorr", None)
    rng = np.random.default_rng(24)
    panel = _awkward_panel(rng, 61, 19)
    panel["x"] = panel["x"].replace([np.inf, -np.inf], np.nan).astype(dtype)
    panel["y"] = rng.normal(size=len(panel))
    panel.loc[panel.index[::11], "date"] = pd.NaT
    panel.loc[panel.index[::17], "entity"] = None
    panel.loc[panel.index[::7], "y"] = np.nan
    panel.index = np.arange(len(panel)) // 2
    result = feature_report.feature_distribution_stats(panel, ["x", "y"])
    for name in ("x", "y"):
        grouped = panel.groupby("entity", sort=False)[name]
        autocorr = grouped.apply(lambda s: s.autocorr(lag=1)).mean()
        assert result[name]["autocorrelation"] == autocorr

        frame = panel[["entity", "date", name]].dropna()
        dates = frame["date"].to_numpy()
        counts = transforms.cross_sectional_counts(frame[[name]], dates)[name]
        ranks = transforms.rank_within_date(frame[[name]], dates)[name]
        normalized = ((ranks - 1) / (counts - 1)).where(counts > 1)
        ordered = (
            frame.assign(_rank=normalized).dropna().sort_values(["entity", "date"])
        )
        delta = ordered.groupby("entity", sort=False)["_rank"].diff().abs()
        assert result[name]["turnover"] == delta.mean()


@pytest.mark.parametrize("seed", range(6))
def test_first_ranks_match_the_segmented_lexsort(seed):
    rng = np.random.default_rng(seed)
    panel = _awkward_panel(rng, 25, 12, wide_date=seed % 2 == 1)
    values = panel["x"].fillna(0.5).to_numpy(dtype=float)
    codes, uniques = pd.factorize(panel["date"], sort=True)
    ranks, sizes = feature_report._first_ranks_by_date(values, codes, len(uniques))
    within, size = _lexsort_ranks(values, codes)
    assert np.array_equal(ranks, within)
    assert np.array_equal(sizes, size)


@pytest.mark.parametrize("n_quantiles", [1, 2, 5, 10, 40])
@pytest.mark.parametrize("seed", range(4))
def test_quantile_shape_matches_grouping_by_date(seed, n_quantiles):
    rng = np.random.default_rng(seed)
    panel = _awkward_panel(rng, 30, 15, wide_date=seed == 3)
    if seed == 2:
        panel["date"] = panel["date"].dt.tz_localize("America/New_York")
    got = feature_report._quantile_shape(panel, "x", n_quantiles)
    want = _grouped_quantile_shape(panel, "x", n_quantiles)
    assert got.keys() == want.keys()
    for key in got:
        assert np.float64(got[key]).tobytes() == np.float64(want[key]).tobytes(), key


def test_quantile_shape_of_empty_and_one_row_panels():
    empty = pd.DataFrame(
        {
            "date": pd.to_datetime([]),
            "x": np.array([], dtype=float),
            "target": np.array([], dtype=float),
        }
    )
    one = pd.DataFrame(
        {"date": pd.to_datetime(["2022-01-03"]), "x": [1.0], "target": [0.5]}
    )
    for panel in (empty, one):
        got = feature_report._quantile_shape(panel, "x", 5)
        want = _grouped_quantile_shape(panel, "x", 5)
        assert repr(got) == repr(want)


@pytest.mark.parametrize("zoned", [False, True])
def test_predictive_stats_match_the_ics_read_off_the_dates(zoned):
    from standard_quant_tools.modeling.validation.metrics import (
        cross_sectional_ic,
        summarize_cross_sectional_ic,
    )

    rng = np.random.default_rng(21)
    panel = _awkward_panel(rng, 40, 10)  # rows shuffled across dates
    if zoned:
        panel["date"] = panel["date"].dt.tz_localize("America/New_York")
    panel["y"] = rng.normal(size=len(panel))
    got = feature_report.feature_predictive_stats(panel, ["x", "y"])
    dates = panel["date"].to_numpy()
    target = panel["target"].to_numpy(dtype=float)
    for feature in ("x", "y"):
        want = {}
        values = panel[feature].to_numpy(dtype=float)
        for method, prefix in (("pearson", "ic"), ("spearman", "rank_ic")):
            series = cross_sectional_ic(target, values, dates, method)
            summary = summarize_cross_sectional_ic(series, prefix)
            want.update({k: feature_report._safe(v) for k, v in summary.items()})
        want.update(feature_report._quantile_shape(panel, feature, 10))
        assert repr(got[feature]) == repr(want)


# ---------------------------------------------------- feature-set compare


def _feature_panel(seed=11, n_dates=160, n_entities=12):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    idx = pd.MultiIndex.from_product([dates, [f"E{i}" for i in range(n_entities)]])
    panel = pd.DataFrame(
        {"date": idx.get_level_values(0), "entity": idx.get_level_values(1)}
    )
    n = len(panel)
    for name in ("a", "b", "c", "d"):
        panel[name] = rng.normal(size=n)
    panel["e"] = panel["a"] * 0.98 + rng.normal(size=n) * 0.05
    panel.loc[rng.random(n) < 0.05, "c"] = np.nan
    panel["target"] = 0.1 * panel["a"] - 0.05 * panel["b"] + rng.normal(size=n)
    return panel


@pytest.mark.parametrize("holdout_fraction", [0.0, 0.25])
def test_compared_summaries_match_each_side_summarized_alone(holdout_fraction):
    panel = _feature_panel()
    left, right = ["a", "b", "e"], ["b", "c", "d"]
    result = compare_feature_sets(panel, left, right, holdout_fraction=holdout_fraction)
    for key, side in (("left", left), ("right", right)):
        alone = summarize_feature_set(
            panel,
            side,
            holdout_fraction=holdout_fraction,
            caller="compare_feature_sets",
        )
        assert repr(result[key]) == repr(alone)


# ------------------------------------------------------------ fold rows


def test_fold_contexts_cut_from_the_panel_match_each_fold_reading_its_own(
    monkeypatch,
):
    panel = _feature_panel(seed=5, n_dates=220, n_entities=8)
    panel["date"] = panel["date"].dt.tz_localize("America/New_York")
    panel["label_end_date"] = panel["date"] + pd.Timedelta(days=7)
    dataset = {
        "panel": panel,
        "feature_ids": ["a", "b", "c", "d", "e"],
        "target_id": "forward_return_5",
        "data_hash": "fold-rows",
    }
    results = []
    preprocessing = [
        PreprocessingSpec(
            steps=[{"type": "winsorize"}, {"type": "zscore"}, {"type": "impute"}]
        ),
        PreprocessingSpec(
            steps=[{"type": "cross_sectional_standardize"}, {"type": "impute"}]
        ),
    ]
    for pre in preprocessing:
        spec = ModelSpec(
            task="regression",
            estimator=EstimatorSpec(type="ridge"),
            random_seed=1,
            validation=ValidationSpec(train_window=80, test_window=30, embargo=5),
            preprocessing=pre,
        )
        cut = run_experiment(dataset, spec, "fold-rows", register=False)
        original_init = folds_module.FoldExecutor.__init__

        def own_frames(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.row_index = None

        with monkeypatch.context() as patch:
            patch.setattr(folds_module.FoldExecutor, "__init__", own_frames)
            own = run_experiment(dataset, spec, "fold-rows", register=False)
        results.append((cut, own))
    for cut, own in results:
        # Every number the run reports, the deployed refit's included.
        assert cut.keys() == own.keys()
        for key in cut:
            assert repr(cut[key]) == repr(own[key]), key
