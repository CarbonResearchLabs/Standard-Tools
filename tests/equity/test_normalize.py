"""Per-date score normalisation: planted effects removed, outliers clipped,
ranks bounded, dates independent, tickers exchangeable, bad inputs refused."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.equity.normalize import STEPS, normalize_scores
from standard_quant_tools.error import ValidationError


def _panel(seed=0, n_dates=40, n_names=60):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n_dates)
    cols = [f"T{i:02d}" for i in range(n_names)]
    return idx, cols, rng


def test_group_demean_removes_a_planted_sector_effect():
    idx, cols, rng = _panel(1)
    groups = {c: f"S{i % 4}" for i, c in enumerate(cols)}
    sector_level = np.array([[3.0 * (i % 4) for i in range(len(cols))]] * len(idx))
    raw = pd.DataFrame(
        sector_level + rng.normal(size=sector_level.shape), index=idx, columns=cols
    )
    before = normalize_scores(raw, ["zscore"], groups=groups)
    after = normalize_scores(raw, ["group_demean"], groups=groups)
    assert before["diagnostics"]["group_r2"] > 0.8
    assert after["diagnostics"]["group_r2"] < 1e-12
    assert any("TODAY'S CLASSIFICATION" in w for w in after["warnings"])


def test_group_demean_unmapped_and_singleton_are_nan_not_pooled():
    idx, cols, rng = _panel(2, n_names=10)
    raw = pd.DataFrame(rng.normal(size=(len(idx), 10)), index=idx, columns=cols)
    groups = {c: "A" for c in cols[:7]}
    groups[cols[7]] = "B"  # singleton
    # cols[8], cols[9] unmapped
    out = normalize_scores(raw, ["group_demean"], groups=groups)
    s = out["scores"]
    assert s[cols[:7]].notna().all().all()
    assert s[cols[7:]].isna().all().all()
    assert out["diagnostics"]["n_nan_introduced"] == 3 * len(idx)
    assert any("no group" in w for w in out["warnings"])


def test_residualize_kills_planted_exposure_and_keeps_signal_ranks():
    idx, cols, rng = _panel(3, n_dates=30, n_names=200)
    shape = (len(idx), len(cols))
    beta = rng.normal(size=shape)
    signal = rng.normal(size=shape)
    # make the signal exactly orthogonal (with intercept) to beta per date
    for i in range(shape[0]):
        X = np.column_stack([np.ones(shape[1]), beta[i]])
        coef, *_ = np.linalg.lstsq(X, signal[i], rcond=None)
        signal[i] = signal[i] - X @ coef
    raw = pd.DataFrame(2.0 * beta + signal, index=idx, columns=cols)
    exp = {"low_beta": pd.DataFrame(beta, index=idx, columns=cols)}
    before = normalize_scores(raw, ["zscore"], exposures=exp)
    after = normalize_scores(raw, ["residualize"], exposures=exp)
    assert abs(before["diagnostics"]["exposure_correlation"]["low_beta"]) > 0.8
    assert abs(after["diagnostics"]["exposure_correlation"]["low_beta"]) < 1e-12
    res = after["scores"].to_numpy()
    sig_rank = pd.DataFrame(signal).rank(axis=1).to_numpy()
    res_rank = pd.DataFrame(res).rank(axis=1).to_numpy()
    assert np.array_equal(sig_rank, res_rank)
    np.testing.assert_allclose(res, signal, atol=1e-10)


def test_residualize_missing_exposure_and_thin_dates_are_nan():
    idx, cols, rng = _panel(4, n_dates=5, n_names=20)
    raw = pd.DataFrame(rng.normal(size=(5, 20)), index=idx, columns=cols)
    e = pd.DataFrame(rng.normal(size=(5, 20)), index=idx, columns=cols)
    e.iloc[0, 3] = np.nan
    raw.iloc[2, 5:] = np.nan  # 5 names left on date 2 < k + min_names = 6
    out = normalize_scores(raw, ["residualize"], exposures={"size": e})
    s = out["scores"]
    assert np.isnan(s.iloc[0, 3]) and s.iloc[0].notna().sum() == 19
    assert s.iloc[2].isna().all()
    assert any("residualize made" in w for w in out["warnings"])


def test_winsorize_clips_a_planted_outlier():
    idx, cols, rng = _panel(5, n_dates=3, n_names=101)
    vals = np.tile(np.arange(101, dtype=float), (3, 1))
    vals[1, 50] = 1e6
    raw = pd.DataFrame(vals, index=idx, columns=cols)
    out = normalize_scores(raw, ["winsorize"], winsor_limits=(0.05, 0.95))
    s = out["scores"]
    hi = np.quantile(vals[1], 0.95)
    assert s.iloc[1, 50] == pytest.approx(hi)
    assert s.iloc[1].max() == pytest.approx(hi)
    assert s.iloc[0].min() == pytest.approx(5.0)
    assert out["diagnostics"]["n_nan_introduced"] == 0


def test_rank_is_bounded_and_ties_averaged():
    idx, cols, rng = _panel(6, n_dates=10, n_names=30)
    raw = pd.DataFrame(rng.normal(size=(10, 30)), index=idx, columns=cols)
    raw.iloc[0, :2] = 7.0  # tie at the top
    raw.iloc[3, 4] = np.nan
    s = normalize_scores(raw, ["rank"])["scores"]
    v = s.to_numpy()
    assert np.nanmin(v) >= -0.5 and np.nanmax(v) <= 0.5
    assert s.iloc[1].min() == -0.5 and s.iloc[1].max() == 0.5
    assert s.iloc[0, 0] == s.iloc[0, 1] == pytest.approx((29.5 - 1) / 29 - 0.5)
    assert np.isnan(s.iloc[3, 4])


def test_zscore_min_names_and_zero_dispersion():
    idx, cols, rng = _panel(7, n_dates=3, n_names=8)
    raw = pd.DataFrame(rng.normal(size=(3, 8)), index=idx, columns=cols)
    raw.iloc[0, 4:] = np.nan  # 4 names < min_names 5
    raw.iloc[1] = 2.0  # no dispersion
    s = normalize_scores(raw, ["zscore"])["scores"]
    assert s.iloc[0].isna().all() and s.iloc[1].isna().all()
    row = s.iloc[2]
    assert row.mean() == pytest.approx(0.0, abs=1e-12)
    assert row.std(ddof=1) == pytest.approx(1.0)


def test_each_date_depends_only_on_its_own_row():
    idx, cols, rng = _panel(8, n_dates=12, n_names=40)
    groups = {c: f"S{i % 3}" for i, c in enumerate(cols)}
    raw = pd.DataFrame(rng.normal(size=(12, 40)), index=idx, columns=cols)
    exp = {"size": pd.DataFrame(rng.normal(size=(12, 40)), index=idx, columns=cols)}
    steps = ["winsorize", "zscore", "group_demean", "residualize", "rank"]
    a = normalize_scores(raw, steps, groups=groups, exposures=exp)["scores"]
    raw2 = raw.copy()
    raw2.iloc[[0, 1, 2, 7]] = rng.normal(size=(4, 40)) * 100
    exp2 = {"size": exp["size"].copy()}
    exp2["size"].iloc[[0, 9]] = rng.normal(size=(2, 40))
    b = normalize_scores(raw2, steps, groups=groups, exposures=exp2)["scores"]
    untouched = [i for i in range(12) if i not in (0, 1, 2, 7, 9)]
    pd.testing.assert_frame_equal(a.iloc[untouched], b.iloc[untouched])
    # one date alone gives the same answer as inside the panel
    c = normalize_scores(
        raw.iloc[[5]], steps, groups=groups, exposures={"size": exp["size"].iloc[[5]]}
    )["scores"]
    np.testing.assert_allclose(c.iloc[0].to_numpy(), a.iloc[5].to_numpy(), atol=1e-12)


def test_permuting_tickers_permutes_the_output():
    idx, cols, rng = _panel(9, n_dates=8, n_names=30)
    groups = {c: f"S{i % 3}" for i, c in enumerate(cols)}
    raw = pd.DataFrame(rng.normal(size=(8, 30)), index=idx, columns=cols)
    exp = {"size": pd.DataFrame(rng.normal(size=(8, 30)), index=idx, columns=cols)}
    steps = ["winsorize", "zscore", "group_demean", "residualize", "rank"]
    a = normalize_scores(raw, steps, groups=groups, exposures=exp)["scores"]
    perm = list(rng.permutation(cols))
    b = normalize_scores(
        raw[perm], steps, groups=groups, exposures={"size": exp["size"][perm]}
    )["scores"]
    np.testing.assert_allclose(b[cols].to_numpy(), a.to_numpy(), atol=1e-12)


def test_nan_stays_nan_and_steps_are_echoed():
    idx, cols, rng = _panel(10, n_dates=4, n_names=12)
    raw = pd.DataFrame(rng.normal(size=(4, 12)), index=idx, columns=cols)
    raw.iloc[1, 2] = np.nan
    out = normalize_scores(raw, ["winsorize", "zscore"])
    assert np.isnan(out["scores"].iloc[1, 2])
    assert out["steps"] == ["winsorize", "zscore"]
    assert out["diagnostics"]["n_nan_introduced"] == 0
    assert set(STEPS) == {"winsorize", "zscore", "rank", "group_demean", "residualize"}


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"steps": []}, "empty"),
        ({"steps": ["zscore", "boxcox"]}, "unknown step"),
        ({"steps": ["rank", "rank"]}, "repeats"),
        ({"steps": "zscore"}, "string"),
        ({"steps": ["group_demean"]}, "groups"),
        ({"steps": ["residualize"]}, "exposures"),
        ({"steps": ["winsorize"], "winsor_limits": (0.9, 0.1)}, "winsor_limits"),
        ({"steps": ["zscore"], "min_names": 1}, "min_names"),
    ],
)
def test_refusals(kwargs, match):
    idx, cols, rng = _panel(11, n_dates=3, n_names=6)
    raw = pd.DataFrame(rng.normal(size=(3, 6)), index=idx, columns=cols)
    with pytest.raises(ValidationError, match=match):
        normalize_scores(raw, **kwargs)


def test_refuses_bad_panels():
    idx, cols, rng = _panel(12, n_dates=3, n_names=6)
    raw = pd.DataFrame(rng.normal(size=(3, 6)), index=idx, columns=cols)
    with pytest.raises(ValidationError, match="ascending"):
        normalize_scores(raw.iloc[::-1], ["rank"])
    with pytest.raises(ValidationError, match="DatetimeIndex"):
        normalize_scores(raw.reset_index(drop=True), ["rank"])
    bad = raw.copy()
    bad.iloc[0, 0] = np.inf
    with pytest.raises(ValidationError, match="infinite"):
        normalize_scores(bad, ["rank"])
    with pytest.raises(ValidationError, match="shares no"):
        normalize_scores(
            raw,
            ["residualize"],
            exposures={"x": pd.DataFrame(1.0, index=idx, columns=["ZZ"])},
        )
