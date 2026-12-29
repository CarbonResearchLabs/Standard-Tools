"""Factor evaluation recovers planted answers: a known IC, no credit for a
same-day score, monotone quantiles, overlap-corrected t-stats, Fama-MacBeth
premia of known size, and IC planted in one group only."""

import math

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.equity.factor_evaluation import evaluate_factor, fama_macbeth
from standard_quant_tools.error import ValidationError

N_DATES = 300
N_NAMES = 50
SIGMA = 0.01


def _returns(seed, n_dates=N_DATES, n_names=N_NAMES):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=n_dates)
    columns = [f"T{i:02d}" for i in range(n_names)]
    return pd.DataFrame(
        rng.normal(0.0, SIGMA, (n_dates, n_names)), index=index, columns=columns
    )


def _planted_scores(returns, rho, seed):
    """Score at t correlated rho (Pearson) with the return at t+1."""
    rng = np.random.default_rng(seed)
    nxt = returns.shift(-1) / SIGMA
    noise = rng.normal(size=returns.shape)
    return rho * nxt + math.sqrt(1 - rho**2) * noise


@pytest.mark.parametrize("horizon", [6, 1000])
def test_no_forward_window_fits(horizon):
    returns = _returns(7, n_dates=6, n_names=10)
    result = evaluate_factor(returns, returns, horizon=horizon)
    assert result["n_dates"] == 0
    assert result["ic_series"].empty
    assert result["beats_null"] is None


@pytest.mark.parametrize("horizon, expected", [(1, None), (2, 1.0)])
def test_turnover_measures_distance_in_return_bars(horizon, expected):
    returns = _returns(7, n_dates=6, n_names=10)
    scores = pd.DataFrame(
        [np.arange(10), np.arange(10)[::-1]],
        index=returns.index[[0, 2]],
        columns=returns.columns,
    )
    sparse = evaluate_factor(scores, returns, horizon=horizon)
    padded = evaluate_factor(scores.reindex(returns.index), returns, horizon=horizon)
    assert sparse["n_dates"] == 2
    assert sparse["top_quantile_turnover"] == expected
    assert padded["top_quantile_turnover"] == expected


def test_planted_ic_is_recovered_and_beats_null():
    returns = _returns(1)
    rho = 0.1
    result = evaluate_factor(_planted_scores(returns, rho, 2), returns)
    expected = 6 / math.pi * math.asin(rho / 2)  # Spearman of a bivariate normal
    assert result["ic_mean"] == pytest.approx(expected, abs=0.025)
    assert result["beats_null"] is True
    assert result["n_dates"] == N_DATES - 1
    assert result["n_names"] == N_NAMES
    assert result["nw_lag"] == 0
    assert result["icir_annualized"] == pytest.approx(
        result["icir"] * math.sqrt(252), rel=1e-12
    )
    assert isinstance(result["ic_series"], pd.Series)
    assert any("survivors" in w for w in result["warnings"])


def test_noise_rarely_beats_null():
    rejections = 0
    for seed in range(20):
        returns = _returns(100 + seed, n_dates=120, n_names=30)
        rng = np.random.default_rng(500 + seed)
        scores = pd.DataFrame(
            rng.normal(size=returns.shape), index=returns.index, columns=returns.columns
        )
        result = evaluate_factor(scores, returns)
        assert result["beats_null"] in (True, False)
        rejections += bool(result["beats_null"])
    assert rejections / 20 <= 0.2


def test_same_day_return_gets_no_credit_and_next_day_gets_all():
    returns = _returns(3)
    same_day = evaluate_factor(returns, returns)
    assert abs(same_day["ic_mean"]) < 0.03
    assert same_day["beats_null"] is not True
    next_day = evaluate_factor(returns.shift(-1), returns)
    assert next_day["ic_mean"] == pytest.approx(1.0, abs=1e-12)


def test_quantiles_monotone_and_long_short_positive():
    returns = _returns(4)
    result = evaluate_factor(_planted_scores(returns, 0.3, 5), returns)
    means = [q["mean_forward_return"] for q in result["quantile_returns"]]
    assert [q["quantile"] for q in result["quantile_returns"]] == [1, 2, 3, 4, 5]
    assert means == sorted(means)
    assert result["monotonicity"] == pytest.approx(1.0)
    assert result["long_short_mean"] > 0
    assert result["long_short_t_stat"] > 3
    assert 0.0 <= result["top_quantile_turnover"] <= 1.0


def test_overlap_correction_shrinks_t_stat():
    rng = np.random.default_rng(6)
    index = pd.bdate_range("2020-01-01", periods=N_DATES)
    columns = [f"T{i:02d}" for i in range(N_NAMES)]
    trait = rng.normal(size=N_NAMES)
    returns = pd.DataFrame(
        0.0005 * trait + rng.normal(0, SIGMA, (N_DATES, N_NAMES)),
        index=index,
        columns=columns,
    )
    scores = pd.DataFrame(
        trait + 0.1 * rng.normal(size=(N_DATES, N_NAMES)), index=index, columns=columns
    )
    result = evaluate_factor(scores, returns, horizon=5)
    ic = result["ic_series"].to_numpy()
    naive_t = ic.mean() / (ic.std(ddof=1) / math.sqrt(ic.size))
    assert result["nw_lag"] == 4
    assert abs(result["ic_t_stat"]) < abs(naive_t)
    assert any("overlap" in w for w in result["warnings"])
    # a persistent score barely changes its top quantile
    assert result["top_quantile_turnover"] < 0.5


def test_scaling_shifting_and_permuting_leave_results_unchanged():
    returns = _returns(7)
    scores = _planted_scores(returns, 0.2, 8)
    base = evaluate_factor(scores, returns)

    scaled = evaluate_factor(scores * 3.7, returns)
    pd.testing.assert_series_equal(scaled["ic_series"], base["ic_series"])

    per_date = pd.Series(np.arange(len(scores)) * 10.0, index=scores.index)
    shifted = evaluate_factor(scores.add(per_date, axis=0), returns)
    pd.testing.assert_series_equal(shifted["ic_series"], base["ic_series"])

    order = np.random.default_rng(9).permutation(scores.columns)
    permuted = evaluate_factor(scores[order], returns[order[::-1]])
    pd.testing.assert_series_equal(permuted["ic_series"], base["ic_series"])
    assert permuted["quantile_returns"] == base["quantile_returns"]
    assert permuted["top_quantile_turnover"] == base["top_quantile_turnover"]


def test_ic_by_group_finds_signal_planted_in_one_group():
    returns = _returns(10)
    rng = np.random.default_rng(11)
    noise = pd.DataFrame(
        rng.normal(size=returns.shape), index=returns.index, columns=returns.columns
    )
    signal = _planted_scores(returns, 0.5, 12)
    groups = {t: ("A" if i < 25 else "B") for i, t in enumerate(returns.columns)}
    in_a = [t for t in returns.columns if groups[t] == "A"]
    scores = noise.copy()
    scores[in_a] = signal[in_a]
    result = evaluate_factor(scores, returns, groups=groups)
    assert result["ic_by_group"]["A"] > 0.35
    assert abs(result["ic_by_group"]["B"]) < 0.05
    assert any("classification" in w for w in result["warnings"])
    assert evaluate_factor(scores, returns)["ic_by_group"] is None


def test_short_history_has_no_verdict():
    returns = _returns(13, n_dates=15)
    result = evaluate_factor(_planted_scores(returns, 0.5, 14), returns)
    assert result["beats_null"] is None
    assert any("beats_null is None" in w for w in result["warnings"])


def test_alignment_and_thin_dates_are_reported():
    returns = _returns(15)
    scores = _planted_scores(returns, 0.2, 16).iloc[50:].drop(columns=["T00"])
    scores.iloc[:5, 10:] = np.nan  # five dates with 10 names
    result = evaluate_factor(scores, returns, min_names=20)
    assert any("returns: 50 date(s) and 1 ticker(s)" in w for w in result["warnings"])
    assert any("5 date(s) with fewer than min_names" in w for w in result["warnings"])
    assert result["n_dates"] == N_DATES - 50 - 1 - 5


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"horizon": 0}, "horizon=0"),
        ({"n_quantiles": 1}, "n_quantiles=1"),
        ({"alpha": 1.5}, "alpha=1.5"),
        ({"method": "kendall"}, "method='kendall'"),
    ],
)
def test_bad_arguments_are_refused(kwargs, match):
    returns = _returns(17, n_dates=30)
    with pytest.raises(ValidationError, match=match):
        evaluate_factor(returns, returns, **kwargs)


def test_infinite_and_disjoint_inputs_are_refused():
    returns = _returns(18, n_dates=30)
    bad = returns.copy()
    bad.iloc[3, 4] = np.inf
    with pytest.raises(ValidationError, match="scores holds 1 infinite"):
        evaluate_factor(bad, returns)
    with pytest.raises(ValidationError, match="returns holds 1 infinite"):
        evaluate_factor(returns, bad)
    later = returns.copy()
    later.index = later.index + pd.Timedelta(days=3650)
    with pytest.raises(ValidationError, match="share no dates"):
        evaluate_factor(later, returns)
    renamed = returns.add_prefix("X")
    with pytest.raises(ValidationError, match="share no tickers"):
        evaluate_factor(renamed, returns)


# --------------------------------------------------------------------------
# Fama-MacBeth
# --------------------------------------------------------------------------


def _fm_panel(seed, premium=0.002):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=N_DATES)
    columns = [f"T{i:02d}" for i in range(N_NAMES)]
    a = rng.normal(size=(N_DATES, N_NAMES))
    b = rng.normal(size=(N_DATES, N_NAMES))
    nxt = 0.0003 + premium * a + rng.normal(0, SIGMA, (N_DATES, N_NAMES))
    ret = np.full((N_DATES, N_NAMES), np.nan)
    ret[1:] = nxt[:-1]  # return at t+1 driven by A at t
    frame = lambda x: pd.DataFrame(x, index=index, columns=columns)  # noqa: E731
    return {"A": frame(a), "B": frame(b)}, frame(ret)


def test_fama_macbeth_recovers_planted_premium():
    chars, returns = _fm_panel(20)
    result = fama_macbeth(chars, returns)
    premia = {p["name"]: p for p in result["premia"]}
    assert [p["name"] for p in result["premia"]] == ["intercept", "A", "B"]
    assert premia["A"]["mean"] == pytest.approx(0.002, abs=0.0003)
    assert premia["A"]["p_value"] < 0.001
    assert premia["B"]["p_value"] > 0.05
    assert abs(premia["B"]["mean"]) < 0.0003
    assert result["n_dates"] == N_DATES - 1  # the last date has no forward bar
    assert result["median_names"] == N_NAMES
    assert 0.0 < result["mean_r2"] < 1.0
    assert list(result["premia_series"].columns) == ["intercept", "A", "B"]
    assert result["nw_lag"] == 0


def test_fama_macbeth_warns_on_collinearity_and_overlap():
    chars, returns = _fm_panel(21)
    rng = np.random.default_rng(22)
    chars["C"] = chars["A"] + 0.05 * rng.normal(size=chars["A"].shape)
    result = fama_macbeth(chars, returns, horizon=3)
    assert result["nw_lag"] == 2
    assert any("Multicollinearity" in w and "A/C" in w for w in result["warnings"])
    assert any("overlap" in w for w in result["warnings"])
    assert any("survivors" in w for w in result["warnings"])


def test_fama_macbeth_refusals():
    chars, returns = _fm_panel(23)
    with pytest.raises(ValidationError, match="empty"):
        fama_macbeth({}, returns)
    with pytest.raises(ValidationError, match="horizon=0"):
        fama_macbeth(chars, returns, horizon=0)
    with pytest.raises(ValidationError, match="share no tickers"):
        fama_macbeth({"A": chars["A"].add_prefix("X")}, returns)
    with pytest.raises(ValidationError, match="reserved"):
        fama_macbeth({"intercept": chars["A"]}, returns)
    narrow = {name: frame.iloc[:, :2] for name, frame in chars.items()}
    with pytest.raises(ValidationError, match="No date has more names"):
        fama_macbeth(narrow, returns)
