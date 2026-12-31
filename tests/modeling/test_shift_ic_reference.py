"""
The circular-shift null and the lead-lag IC curve against straightforward
references: an `np.roll` per entity and a pandas `groupby().shift()`, each
followed by `cross_sectional_ic` on the whole panel. The library rolls by
slice copies, shifts by a gather, and factorizes the dates once; the draws,
the curve and the persistence must be the same numbers bit for bit, with
the same seeded stream, with and without the native kernel.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.modeling.analysis import feature_report as FR
from standard_quant_tools.modeling.analysis import feature_stability as FS
from standard_quant_tools.modeling.validation import metrics
from standard_quant_tools.modeling.validation.metrics import cross_sectional_ic


def _reference_circular_shift_null(
    target, values, dates, entities, n_permutations, method, random_seed
):
    order = np.lexsort((dates, pd.factorize(entities)[0]))
    ordered_entities = entities[order]
    breaks = np.flatnonzero(ordered_entities[1:] != ordered_entities[:-1]) + 1
    groups = np.split(order, breaks)
    rng = np.random.default_rng(random_seed)
    null = np.empty(n_permutations, dtype=float)
    shifted = values.copy()
    for i in range(n_permutations):
        for positions in groups:
            m = len(positions)
            if m > 1:
                shifted[positions] = np.roll(values[positions], int(rng.integers(1, m)))
        series = cross_sectional_ic(target, shifted, dates, method=method)
        null[i] = float(series.mean()) if len(series) else np.nan
    return null


def _reference_curve(panel, feature, max_shift, method):
    frame = panel[["date", "entity", feature, "target"]].sort_values(["entity", "date"])
    grouped = frame.groupby("entity", sort=False)[feature]
    target = frame["target"].to_numpy(dtype=float)
    dates = frame["date"].to_numpy()
    curve = {}
    for shift in range(-max_shift, max_shift + 1):
        shifted = grouped.shift(shift).to_numpy(dtype=float)
        series = cross_sectional_ic(target, shifted, dates, method)
        curve[str(shift)] = FR._safe(series.mean()) if len(series) else float("nan")
    lagged = grouped.shift(max_shift)
    both = frame[feature].notna() & lagged.notna()
    persistence = float("nan")
    if int(both.sum()) >= 3:
        left = frame[feature][both].to_numpy(dtype=float)
        right = lagged[both].to_numpy(dtype=float)
        if not (left.std() == 0 or right.std() == 0):
            persistence = FR._safe(np.corrcoef(left, right)[0, 1])
    return curve, persistence


def _panel(n_dates=60, n_entities=12, *, layout="date_major", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    names = [f"N{i:02d}" for i in range(n_entities)]
    rows = []
    level = rng.standard_normal(n_entities)
    for d in dates:
        level = 0.9 * level + rng.standard_normal(n_entities)
        for j, name in enumerate(names):
            rows.append((d, name, level[j]))
    frame = pd.DataFrame(rows, columns=["date", "entity", "x"])
    frame["target"] = 0.3 * frame["x"] + rng.standard_normal(len(frame))
    frame.loc[rng.random(len(frame)) < 0.05, "x"] = np.nan
    if layout == "ragged":
        # Names enter late and leave early, one name has a single row, and
        # a late entrant sorts first by name.
        keep = rng.random(len(frame)) > 0.15
        frame = frame[keep]
        late = (frame["entity"] == "N00") & (frame["date"] < dates[20])
        frame = frame[~late]
        lonely = frame["entity"] == "N05"
        frame = pd.concat([frame[~lonely], frame[lonely].iloc[:1]])
        frame = frame.sort_values(["date", "entity"], kind="stable")
    elif layout == "shuffled":
        frame = frame.sample(frac=1.0, random_state=seed)
    elif layout == "entity_major":
        frame = frame.sort_values(["entity", "date"])
    return frame.reset_index(drop=True)


LAYOUTS = ["date_major", "ragged", "shuffled", "entity_major"]


def _same_bits(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(
        np.all((a.view(np.int64) == b.view(np.int64)) | (np.isnan(a) & np.isnan(b)))
    )


@pytest.fixture(params=["native", "python"])
def backend(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(metrics, "HAS_CPP", False)
    elif not metrics.HAS_CPP:
        pytest.skip("the native extension is not built")
    return request.param


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_circular_shift_draws_match_the_reference(layout, method, backend):
    frame = _panel(layout=layout, seed=3).dropna(subset=["x"])
    target = frame["target"].to_numpy(dtype=float)
    values = frame["x"].to_numpy(dtype=float)
    dates = pd.factorize(frame["date"], sort=True)[0]
    entities = frame["entity"].to_numpy()
    expected = _reference_circular_shift_null(
        target, values, dates, entities, 40, method, 7
    )
    got = FS._circular_shift_null(target, values, dates, entities, 40, method, 7)
    assert _same_bits(got, expected)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_permutation_test_is_unchanged(layout, backend):
    frame = _panel(layout=layout, seed=4)
    result = FS.permutation_test_ic(frame, "x", n_permutations=30, random_seed=5)
    usable = frame.dropna(subset=["date", "x", "target"])
    draws = _reference_circular_shift_null(
        usable["target"].to_numpy(dtype=float),
        usable["x"].to_numpy(dtype=float),
        pd.factorize(usable["date"], sort=True)[0],
        usable["entity"].to_numpy(),
        30,
        "spearman",
        5,
    )
    assert result["null_mean"] == float(np.mean(draws))
    assert result["null_std"] == float(np.std(draws))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_lead_lag_curve_matches_the_reference(layout, method, backend):
    frame = _panel(layout=layout, seed=5)
    result = FR.lead_lag_ic_curve(frame, "x", max_shift=4, method=method)
    curve, persistence = _reference_curve(frame, "x", 4, method)
    assert list(result["curve"]) == list(curve)
    assert _same_bits(list(result["curve"].values()), list(curve.values()))
    assert _same_bits(result["persistence"], persistence)


def test_lead_lag_curve_with_rows_that_have_no_entity(backend):
    frame = _panel(layout="ragged", seed=6)
    frame.loc[frame.index[::17], "entity"] = None
    result = FR.lead_lag_ic_curve(frame, "x", max_shift=3)
    curve, persistence = _reference_curve(frame, "x", 3, "spearman")
    assert _same_bits(list(result["curve"].values()), list(curve.values()))
    assert _same_bits(result["persistence"], persistence)


def test_report_leakage_uses_each_features_values_in_entity_order(backend):
    frame = _panel(layout="ragged", seed=8)
    frame["bucket"] = frame["x"].fillna(0.0).round().astype(int)
    frame = frame.sample(frac=1, random_state=18)
    frame.index = np.arange(len(frame)) // 3
    features = ["x", "bucket"]
    report = FR.build_feature_report(frame, features, leakage_max_shift=2)
    for feature in features:
        curve, persistence = _reference_curve(frame, feature, 2, "spearman")
        result = report["leakage"][feature]
        assert _same_bits(list(result["curve"].values()), list(curve.values()))
        assert _same_bits(result["persistence"], persistence)


def test_lead_lag_curve_on_an_integer_feature_and_zoned_dates(backend):
    frame = _panel(seed=7).dropna(subset=["x"])
    frame["bucket"] = (frame["x"] * 3).round().astype(int)
    frame["date"] = frame["date"].dt.tz_localize("America/New_York")
    result = FR.lead_lag_ic_curve(frame, "bucket", max_shift=2)
    curve, persistence = _reference_curve(frame, "bucket", 2, "spearman")
    assert _same_bits(list(result["curve"].values()), list(curve.values()))
    assert _same_bits(result["persistence"], persistence)
