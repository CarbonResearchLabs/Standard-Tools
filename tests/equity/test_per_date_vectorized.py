"""
The per-date operations of the equity package are computed for every date at
once. Each is checked here against a reference that loops over the dates one
at a time, written the way the library used to compute them: equal to the
bit where the arithmetic allows it, to round-off where the summation order
differs, and with the same NaN cells either way.
"""

import math

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.equity import composite
from standard_quant_tools.equity import factor_evaluation as fe
from standard_quant_tools.equity import normalize as nz
from standard_quant_tools.equity import relative_strength as rs
from standard_quant_tools.equity.composite import combine_scores
from standard_quant_tools.equity.factor_evaluation import evaluate_factor, fama_macbeth
from standard_quant_tools.equity.normalize import normalize_scores, residualize_rows

# --------------------------------------------------------------------------
# references: one date at a time
# --------------------------------------------------------------------------


def ref_rank_rows(values):
    out = np.full_like(values, np.nan)
    for i in range(values.shape[0]):
        row = values[i]
        finite = ~np.isnan(row)
        n = int(finite.sum())
        if n < 2:
            continue
        ranks = pd.Series(row[finite]).rank(method="average").to_numpy()
        out[i, finite] = (ranks - 1.0) / (n - 1.0) - 0.5
    return out


def ref_spearman_mean(a, b):
    corrs = []
    for i in range(a.shape[0]):
        both = ~np.isnan(a[i]) & ~np.isnan(b[i])
        if both.sum() < 3:
            continue
        ra = pd.Series(a[i][both]).rank(method="average").to_numpy()
        rb = pd.Series(b[i][both]).rank(method="average").to_numpy()
        ra = ra - ra.mean()
        rb = rb - rb.mean()
        denom = math.sqrt(float(np.sum(ra * ra)) * float(np.sum(rb * rb)))
        if not denom > 0.0:
            continue
        corrs.append(float(np.sum(ra * rb)) / denom)
    return float(np.mean(corrs)) if corrs else None


def ref_winsorize_rows(values, lower, upper):
    out = values.copy()
    for i in range(values.shape[0]):
        row = values[i]
        finite = ~np.isnan(row)
        if finite.sum() < 2:
            continue
        lo, hi = np.quantile(row[finite], [lower, upper])
        out[i, finite] = np.minimum(np.maximum(row[finite], lo), hi)
    return out


def ref_zscore_rows(values, min_names):
    out = np.full_like(values, np.nan)
    for i in range(values.shape[0]):
        row = values[i]
        finite = ~np.isnan(row)
        if finite.sum() < min_names:
            continue
        x = row[finite]
        sd = float(np.std(x, ddof=1))
        if not sd > 0.0:
            continue
        out[i, finite] = (x - float(np.mean(x))) / sd
    return out


def ref_group_demean_rows(values, codes):
    out = np.full_like(values, np.nan)
    for i in range(values.shape[0]):
        row = values[i]
        present = ~np.isnan(row) & (codes >= 0)
        for code in np.unique(codes[present]):
            members = present & (codes == code)
            if members.sum() < 2:
                continue
            x = row[members]
            out[i, members] = x - float(np.mean(x))
    return out


def ref_residualize_rows(values, exposures, min_names):
    out = np.full_like(values, np.nan)
    k = len(exposures)
    for i in range(values.shape[0]):
        y = values[i]
        usable = ~np.isnan(y)
        for e in exposures:
            usable &= ~np.isnan(e[i])
        if usable.sum() < k + min_names:
            continue
        design = np.column_stack(
            [np.ones(int(usable.sum()))] + [e[i][usable] for e in exposures]
        )
        coef, *_ = np.linalg.lstsq(design, y[usable], rcond=None)
        out[i, usable] = y[usable] - design @ coef
    return out


def ref_mean_row_correlation(a, b):
    corrs = []
    for i in range(a.shape[0]):
        both = ~np.isnan(a[i]) & ~np.isnan(b[i])
        if both.sum() < 3:
            continue
        x = a[i][both] - a[i][both].mean()
        y = b[i][both] - b[i][both].mean()
        denom = math.sqrt(float(np.sum(x * x)) * float(np.sum(y * y)))
        if not denom > 0.0:
            continue
        corrs.append(float(np.sum(x * y)) / denom)
    return (float(np.mean(corrs)), len(corrs)) if corrs else (None, 0)


def ref_mean_group_r2(values, codes):
    r2s = []
    for i in range(values.shape[0]):
        row = values[i]
        present = ~np.isnan(row) & (codes >= 0)
        if present.sum() < 3:
            continue
        x = row[present]
        c = codes[present]
        total = float(np.sum((x - x.mean()) ** 2))
        if not total > 0.0:
            continue
        within = 0.0
        for code in np.unique(c):
            g = x[c == code]
            within += float(np.sum((g - g.mean()) ** 2))
        r2s.append(max(0.0, 1.0 - within / total))
    return (float(np.mean(r2s)), len(r2s)) if r2s else (None, 0)


def ref_rolling_compound(values, window, need):
    out = np.full(values.shape, np.nan)
    for t in range(window - 1, values.shape[0]):
        block = values[t - window + 1 : t + 1]
        present = np.isfinite(block)
        value = np.prod(np.where(present, 1.0 + block, 1.0), axis=0) - 1.0
        value[present.sum(axis=0) < need] = np.nan
        out[t] = value
    return out


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------


def _panel(seed, dates=120, names=60, nan_share=0.1, ties=False):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(dates, names))
    if ties:
        values = np.round(values, 1)
    values[rng.random((dates, names)) < nan_share] = np.nan
    # thin dates: one, two and three names, and an empty one
    values[3, 1:] = np.nan
    values[4, 2:] = np.nan
    values[5, 3:] = np.nan
    values[6, :] = np.nan
    return values


@pytest.fixture(params=[True, False], ids=["native", "numpy"])
def native(request, monkeypatch):
    if not request.param:
        monkeypatch.setattr(nz, "HAS_CPP", False)
        monkeypatch.setattr(composite, "HAS_CPP", False)
    elif not (nz.HAS_CPP and composite.HAS_CPP):
        pytest.skip("the native extension is not built")
    return request.param


def _same_nan(a, b):
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))


# --------------------------------------------------------------------------
# ranks and rank correlations: equal to the bit
# --------------------------------------------------------------------------


@pytest.mark.parametrize("ties", [False, True])
def test_rank_rows_match_ranking_each_date(native, ties):
    values = _panel(1, ties=ties)
    np.testing.assert_array_equal(nz._rank_rows(values), ref_rank_rows(values))


def test_row_ranks_match_pandas(native):
    values = _panel(2, ties=True)
    expected = pd.DataFrame(values).rank(axis=1, method="average").to_numpy()
    np.testing.assert_array_equal(nz._row_ranks(values), expected)


@pytest.mark.parametrize("order", ["F", "C"])
@pytest.mark.parametrize("horizon", [1, 2, 21, 62, 63])
def test_forward_returns_keep_window_order_and_gaps(order, horizon):
    values = np.array(np.random.default_rng(7).normal(0, 0.03, (63, 16)), order=order)
    values[8:11, 2] = np.nan
    values[12, 4] = -1.0
    values[20:23, 7] = -0.0
    frame = pd.DataFrame(values, index=pd.bdate_range("2020-01-01", periods=63))
    before = frame.copy()
    expected = np.full_like(values, np.nan)
    for i in range(len(values) - horizon):
        product = np.ones(values.shape[1])
        for row in values[i + 1 : i + 1 + horizon]:
            product *= 1.0 + row
        expected[i] = product - 1.0
    actual = fe._forward_returns(frame, horizon)
    pd.testing.assert_frame_equal(frame, before, check_exact=True)
    pd.testing.assert_index_equal(actual.index, frame.index)
    np.testing.assert_array_equal(actual.to_numpy().view("u8"), expected.view("u8"))


def test_quantiles_use_scores_paired_with_valid_returns(native):
    rng = np.random.default_rng(19)
    dates = pd.bdate_range("2021-01-04", periods=60)
    scores = pd.DataFrame(rng.integers(0, 7, (60, 30)), index=dates, dtype=float)
    returns = pd.DataFrame(rng.normal(0, 0.01, scores.shape), index=dates)
    scores.iloc[::3, :6] = np.nan
    returns.iloc[::4, -5:] = np.nan
    scores.iloc[10] = 1.0
    returns.iloc[20] = np.nan
    a = fe.evaluate_factor(scores, returns, horizon=2, method="spearman")
    b = fe.evaluate_factor(scores, returns, horizon=2, method="pearson")
    assert a["n_dates"] == b["n_dates"] > 0
    for key in ("quantile_returns", "long_short_mean", "top_quantile_turnover"):
        assert a[key] == b[key]


@pytest.mark.parametrize("ties", [False, True])
def test_spearman_ic_matches_ranking_each_date(native, ties):
    score = _panel(3, ties=ties)
    fwd = 0.3 * np.nan_to_num(score) + _panel(4)
    ic = fe._ic(score, fwd, "spearman")
    for i in range(score.shape[0]):
        both = np.isfinite(score[i]) & np.isfinite(fwd[i])
        if both.sum() < 2:
            assert np.isnan(ic[i])
            continue
        ra = pd.Series(score[i][both]).rank().to_numpy()
        rb = pd.Series(fwd[i][both]).rank().to_numpy()
        ra, rb = ra - ra.mean(), rb - rb.mean()
        denom = math.sqrt(float(np.sum(ra * ra)) * float(np.sum(rb * rb)))
        expected = float(np.sum(ra * rb)) / denom if denom > 0 else np.nan
        if np.isnan(expected):
            assert np.isnan(ic[i])
        else:
            assert ic[i] == expected


@pytest.mark.parametrize("ties", [False, True])
def test_spearman_mean_matches_the_date_loop(native, ties):
    a = _panel(5, names=120, ties=ties)
    b = 0.5 * np.nan_to_num(a) + _panel(6, names=120)
    # dates the mean must skip: a constant side, and a single shared value
    a[10, :] = 0.1
    b[11, :] = 2.0
    expected = ref_spearman_mean(a, b)
    got = composite._spearman_mean(a, b)
    if native:
        # the kernel centres by multiplying by 1/n, which can move a date's
        # correlation by one unit in the last place
        assert got == pytest.approx(expected, rel=0, abs=1e-15)
    else:
        assert got == expected


def test_spearman_mean_is_none_without_a_usable_date(native):
    a = np.full((4, 5), np.nan)
    a[:, :2] = 1.0
    assert composite._spearman_mean(a, a.copy()) is None
    flat = np.ones((3, 6))
    assert composite._spearman_mean(flat, np.arange(18.0).reshape(3, 6)) is None


def test_combine_scores_rank_is_unchanged(native):
    idx = pd.bdate_range("2021-01-01", periods=80)
    cols = [f"T{i}" for i in range(40)]
    panels = {
        name: pd.DataFrame(_panel(seed, dates=80, names=40), idx, cols)
        for name, seed in (("a", 7), ("b", 8), ("c", 9))
    }
    out = combine_scores(panels, {"a": 1.0, "b": 0.5, "c": -0.5}, standardize="rank")
    raw = {k: v.to_numpy() for k, v in panels.items()}
    w = out["weights"]
    expected = sum(w[k] * ref_rank_rows(raw[k]) for k in ("a", "b", "c"))
    np.testing.assert_array_equal(out["composite"].to_numpy(), expected)
    for pair, value in out["factor_correlations"].items():
        left, right = pair.split("|")
        assert value == pytest.approx(
            ref_spearman_mean(raw[left], raw[right]), rel=0, abs=1e-15
        )


def test_composite_shares_only_ranks_with_matching_coverage(native):
    rng = np.random.default_rng(321)
    panels = {}
    for i in range(7):
        values = rng.integers(0, 6, (25, 19)).astype(float)
        if i < 3:
            values[:i] = np.nan
        elif i < 6:
            values[::2, :5] = np.nan
        else:
            values[:, 1::3] = np.nan
        values[10] = 0.1
        panels[str(i)] = pd.DataFrame(values, index=pd.bdate_range("2022", periods=25))
    result = combine_scores(panels, {k: 1.0 for k in panels})
    for pair, value in result["factor_correlations"].items():
        left, right = pair.split("|")
        assert value == composite._spearman_mean(
            panels[left].to_numpy(), panels[right].to_numpy()
        )


@pytest.mark.parametrize("missing", ["require_all", "renormalize"])
def test_composite_normalizes_finite_weights_even_when_their_sum_overflows(missing):
    panel = pd.DataFrame([[1.0, 2.0, 3.0]], index=pd.date_range("2024", periods=1))
    panels = {"a": panel, "b": -panel}
    result = combine_scores(
        panels, {"a": 1e308, "b": -1e308}, standardize="none", missing=missing
    )
    assert result["weights"] == {"a": 0.5, "b": -0.5}
    pd.testing.assert_frame_equal(result["composite"], panel)
    assert result["breakdown"]["rows"][0]["contributions"] == {"a": 1.5, "b": 1.5}


@pytest.mark.parametrize("large", [1.0, 1e308])
def test_renormalization_recovers_tiny_weights_when_the_large_one_is_absent(large):
    idx = pd.date_range("2024", periods=1)
    panels = {
        "a": pd.DataFrame([[3.0, 6.0, np.nan, 1.0]], index=idx),
        "b": pd.DataFrame([[-3.0, np.nan, np.nan, 2.0]], index=idx),
        "large": pd.DataFrame([[np.nan, np.nan, np.nan, 5.0]], index=idx),
        "zero": pd.DataFrame([[0.0, 0.0, 2.0, 1.0]], index=idx),
    }
    weights = {"a": 1e-310, "b": -2e-310, "large": large, "zero": 0.0}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = combine_scores(
            panels, weights, standardize="none", missing="renormalize"
        )
    np.testing.assert_array_equal(
        result["composite"].to_numpy(), [[3.0, 6.0, np.nan, 5.0]]
    )
    rows = result["breakdown"]["rows"]
    assert [row["ticker"] for row in rows] == ["1", "3", "0"]
    assert rows[-1]["contributions"] == {"a": 1.0, "b": 2.0, "large": None, "zero": 0.0}
    assert rows[0]["contributions"] == {"a": 6.0, "b": None, "large": None, "zero": 0.0}


def test_composite_sorts_the_scored_names_before_selecting_the_top_rows():
    panel = pd.DataFrame(
        [[1.0, np.nan, 3.0, 3.0]],
        columns=list("ABDC"),
        index=pd.bdate_range("2022", periods=1),
    )
    result = combine_scores({"x": panel}, {"x": 1}, standardize="none", top_n=2)
    assert [r["ticker"] for r in result["breakdown"]["rows"]] == ["C", "D"]


# --------------------------------------------------------------------------
# normalize_scores' per-date steps
# --------------------------------------------------------------------------


@pytest.mark.parametrize("limits", [(0.01, 0.99), (0.0, 1.0), (0.2, 0.7)])
def test_winsorize_rows_match_to_the_bit(limits):
    values = _panel(10, ties=True)
    np.testing.assert_array_equal(
        nz._winsorize_rows(values, *limits), ref_winsorize_rows(values, *limits)
    )


@pytest.mark.parametrize("limits", [(0.01, 0.99), (0.0, 1.0), (0.25, 0.75)])
@pytest.mark.parametrize("nan_share", [0.0, 0.02])
def test_winsorize_rows_with_complete_dates_match_to_the_bit(limits, nan_share):
    """Dates with every name present and dates with gaps, side by side, with
    ties and zeros of both signs."""
    rng = np.random.default_rng(11)
    values = np.round(rng.normal(size=(200, 40)), 1)
    values[values == 0.0] = rng.choice([0.0, -0.0], size=int((values == 0.0).sum()))
    values[rng.random(values.shape) < nan_share] = np.nan
    values[7, :] = np.nan
    values[8, 1:] = np.nan
    got = nz._winsorize_rows(values, *limits)
    np.testing.assert_array_equal(got, ref_winsorize_rows(values, *limits))
    np.testing.assert_array_equal(
        np.signbit(got), np.signbit(ref_winsorize_rows(values, *limits))
    )


def test_winsorize_rows_of_one_date_and_of_none():
    for values in (
        np.array([[3.0, -0.0, 1.0, 0.0]]),
        np.empty((0, 4)),
        np.empty((3, 0)),
    ):
        got = nz._winsorize_rows(values, 0.1, 0.9)
        ref = ref_winsorize_rows(values, 0.1, 0.9)
        assert got.shape == ref.shape
        assert got.tobytes() == ref.tobytes()


@pytest.mark.parametrize("min_names", [2, 5, 50])
def test_zscore_rows_match_to_round_off(min_names):
    values = _panel(11) * 3.0 + 7.0
    got = nz._zscore_rows(values, min_names)
    expected = ref_zscore_rows(values, min_names)
    _same_nan(got, expected)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-13)


def test_group_demean_rows_match_to_round_off():
    values = _panel(12) + 100.0
    codes = np.arange(values.shape[1]) % 7
    codes[::9] = -1  # names with no group
    codes[1] = 7  # a group of one
    got = nz._group_demean_rows(values, codes)
    expected = ref_group_demean_rows(values, codes)
    _same_nan(got, expected)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_group_demean_with_no_mapped_name_is_all_nan():
    values = _panel(13)
    out = nz._group_demean_rows(values, np.full(values.shape[1], -1))
    assert np.isnan(out).all()


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("min_names", [2, 5])
def test_residualize_rows_match_lstsq(k, min_names):
    rng = np.random.default_rng(20 + k)
    values = _panel(14 + k, names=50) * 2.0 + 1.0
    exposures = [_panel(30 + j, names=50, nan_share=0.05) + 3.0 * j for j in range(k)]
    # dates lstsq has to decide: a constant exposure, two collinear ones,
    # a near-constant one, and a date just at and just under the threshold
    exposures[0][20] = 4.2
    exposures[0][21] = 4.2 + 1e-9 * rng.normal(size=50)
    if k >= 2:
        exposures[1][22] = 2.0 * exposures[0][22] - 1.0
        exposures[1][23] = exposures[0][23] + 1e-6 * rng.normal(size=50)
    values[24, k + min_names :] = np.nan
    values[25, k + min_names - 1 :] = np.nan
    got = residualize_rows(values, exposures, min_names)
    expected = ref_residualize_rows(values, exposures, min_names)
    _same_nan(got, expected)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_residualize_rows_large_scale_exposures_match_lstsq():
    rng = np.random.default_rng(40)
    values = rng.normal(size=(30, 200)) * 1e3
    size = 20.0 + rng.normal(size=(30, 200))  # log market cap: large mean
    beta = 1.0 + 0.3 * rng.normal(size=(30, 200))
    got = residualize_rows(values, [size, beta], 5)
    expected = ref_residualize_rows(values, [size, beta], 5)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("noise", [1e-1, 1e-2, 1e-3])
def test_residualize_rows_with_correlated_exposures_match_lstsq(noise):
    # 1 - r^2 between the exposures from about 1e-2 down to 1e-6
    rng = np.random.default_rng(41)
    first = 20.0 + 5.0 * rng.normal(size=(20, 200))
    second = first + noise * 5.0 * rng.normal(size=(20, 200))
    values = 0.3 * first + 0.1 * second + 0.02 * rng.normal(size=(20, 200))
    got = residualize_rows(values, [first, second], 5)
    expected = ref_residualize_rows(values, [first, second], 5)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_diagnostics_match_the_date_loop():
    a = _panel(50, names=80)
    b = 0.4 * np.nan_to_num(a) + _panel(51, names=80)
    corr, dates = nz._mean_row_correlation(a, b)
    ref_corr, ref_dates = ref_mean_row_correlation(a, b)
    assert dates == ref_dates
    assert corr == pytest.approx(ref_corr, rel=0, abs=1e-14)
    codes = np.arange(80) % 6
    codes[::11] = -1
    r2, r2_dates = nz._mean_group_r2(a, codes)
    ref_r2, ref_r2_dates = ref_mean_group_r2(a, codes)
    assert r2_dates == ref_r2_dates
    assert r2 == pytest.approx(ref_r2, rel=0, abs=1e-14)


# --------------------------------------------------------------------------
# a cross-section with no spread
# --------------------------------------------------------------------------


def _flat_frame():
    rng = np.random.default_rng(60)
    idx = pd.bdate_range("2020-01-01", periods=40)
    cols = [f"T{i}" for i in range(30)]
    frame = pd.DataFrame(rng.normal(size=(40, 30)), idx, cols)
    frame.iloc[5] = 0.1  # its mean is not exactly 0.1
    return frame


def test_zscore_of_a_constant_date_is_nan():
    out = normalize_scores(_flat_frame(), ["zscore"])
    assert out["scores"].iloc[5].isna().all()
    assert out["diagnostics"]["nan_introduced_by_step"]["zscore"] == 30
    composite_out = combine_scores(
        {"a": _flat_frame(), "b": _flat_frame() * 2.0}, {"a": 1.0, "b": 1.0}
    )
    assert composite_out["composite"].iloc[5].isna().all()


def test_constant_dates_are_left_out_of_the_diagnostics():
    frame = _flat_frame().iloc[:10]
    exposure = frame.copy() * 0.0 + np.random.default_rng(61).normal(size=(10, 30))
    exposure.iloc[7] = 0.1
    groups = {c: f"G{i % 3}" for i, c in enumerate(frame.columns)}
    out = normalize_scores(
        frame, ["winsorize"], groups=groups, exposures={"x": exposure}
    )
    # date 5 has a constant score, date 7 a constant exposure
    assert out["diagnostics"]["exposure_correlation_dates"] == {"x": 8}
    assert out["diagnostics"]["group_r2_dates"] == 9


def test_pearson_ic_skips_a_date_whose_scores_are_constant():
    scores = _flat_frame()
    returns = pd.DataFrame(
        np.random.default_rng(62).normal(0, 0.01, scores.shape),
        scores.index,
        scores.columns,
    )
    out = evaluate_factor(scores, returns, method="pearson")
    assert scores.index[5] not in out["ic_series"].index
    assert any("did not vary" in w for w in out["warnings"])


def test_fama_macbeth_calls_a_constant_characteristic_flat():
    scores = _flat_frame()
    rng = np.random.default_rng(63)
    other = pd.DataFrame(rng.normal(size=scores.shape), scores.index, scores.columns)
    returns = pd.DataFrame(
        rng.normal(0, 0.01, scores.shape), scores.index, scores.columns
    )
    out = fama_macbeth({"x": scores, "y": other}, returns)
    assert any("did not vary" in w for w in out["warnings"])
    assert not any("collinear" in w for w in out["warnings"])
    assert scores.index[5] not in out["premia_series"].index


# --------------------------------------------------------------------------
# relative strength's rolling compound: equal to the bit
# --------------------------------------------------------------------------


@pytest.mark.parametrize("window", [5, 21, 63, 100])
@pytest.mark.parametrize("need", [1, 4, 50])
def test_rolling_compound_matches_the_window_loop(window, need):
    rng = np.random.default_rng(window + need)
    values = rng.normal(0.0005, 0.02, size=(100, 25))
    values[rng.random(values.shape) < 0.1] = np.nan
    values[:, 3] = np.nan
    np.testing.assert_array_equal(
        rs._rolling_compound(values, window, need),
        ref_rolling_compound(values, window, need),
    )


def test_rolling_compound_of_a_window_longer_than_the_history_is_nan():
    values = np.zeros((4, 2))
    assert np.isnan(rs._rolling_compound(values, 5, 1)).all()


def test_single_precision_compounds_round_before_storing_the_result():
    values = np.random.default_rng(641).normal(0, 0.02, (30, 7)).astype(np.float32)
    np.testing.assert_array_equal(
        rs._rolling_compound(values, 12, 7), ref_rolling_compound(values, 12, 7)
    )


@pytest.mark.parametrize("layout", ["C", "F", "strided"])
@pytest.mark.parametrize("gaps", [False, True])
def test_shared_compounds_keep_order_and_recover_from_total_losses(layout, gaps):
    values = np.random.default_rng(78).normal(0.0, 0.03, (300, 42))
    if gaps:
        values[::7, 1::2] = np.nan
    values[35, :] = -1.0
    if layout == "strided":
        values = values[:, ::-2]
    else:
        values = np.array(values, order=layout)
    values.flags.writeable = False
    prepared = rs._CompoundWindows(values)
    for width, take, need in ((63, 63, 58), (252, 231, 190), (21, 21, 10)):
        reference = ref_rolling_compound(values, take, need)
        expected = np.full(values.shape, np.nan)
        expected[width - 1 :] = reference[take - 1 : len(values) - width + take]
        result = prepared.compound(width, need, take)
        assert result.tobytes() == expected.tobytes()


def ref_percentile(frame):
    ranks = frame.rank(axis=1, method="average")
    counts = frame.notna().sum(axis=1)
    pct = (ranks - 1.0).div((counts - 1).where(counts > 1), axis=0)
    single = counts == 1
    if single.any():
        pct.loc[single] = pct.loc[single].where(frame.loc[single].isna(), 0.5)
    return pct


def test_relative_strength_matches_the_window_loop_to_the_bit(native):
    rng = np.random.default_rng(70)
    idx = pd.bdate_range("2020-01-01", periods=140)
    cols = [f"T{i}" for i in range(30)]
    values = rng.normal(0.0005, 0.02, size=(140, 30))
    values[rng.random(values.shape) < 0.05] = np.nan
    values[100:, 1:] = np.nan  # dates where one name, then none, is ranked
    values[100:120, 0] = 0.01
    returns = pd.DataFrame(values, idx, cols)
    groups = {c: f"G{i % 4}" for i, c in enumerate(cols)}
    windows = (5, 21, 63)
    out = rs.relative_strength(returns, windows=windows, groups=groups)

    r = returns.to_numpy()
    m = returns.mean(axis=1).to_numpy()[:, None]
    pct = []
    for w in windows:
        need = rs._needed(0.8, w)
        excess = ref_rolling_compound(r, w, need) - ref_rolling_compound(m, w, need)
        np.testing.assert_array_equal(out["excess"][w].to_numpy(), excess)
        pct.append(ref_percentile(pd.DataFrame(excess, idx, cols)))
    expected = sum(pct[1:], pct[0]) / float(len(pct))
    np.testing.assert_array_equal(out["score"].to_numpy(), expected.to_numpy())
