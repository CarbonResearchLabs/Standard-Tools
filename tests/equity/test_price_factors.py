"""Price-only factors: planted winners, hand-computed values, no lookahead,
metamorphic invariances and refusals."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.equity.price_factors import (
    FACTORS,
    LOOKBACKS,
    compute_price_factors,
)
from standard_quant_tools.error import ValidationError

ROWS = 300


def _index(rows=ROWS):
    return pd.bdate_range("2020-01-01", periods=rows)


def _noise(seed, names, rows=ROWS, sigma=0.01):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0.0, sigma, size=(rows, len(names))),
        index=_index(rows),
        columns=names,
    )


def _market_panel(seed=0, rows=ROWS, drift=0.0005):
    """A market column and names = beta * market + idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    market = rng.normal(drift, 0.01, size=rows)
    betas = {"A": 1.0, "B": 1.2, "C": 1.4, "D": 0.9, "E": 1.1, "DEF": 0.5}
    data = {"MKT": market}
    for name, beta in betas.items():
        data[name] = beta * market + rng.normal(0.0, 0.005, size=rows)
    return pd.DataFrame(data, index=_index(rows))


def _last(result, factor):
    return result["factors"][factor].iloc[-1]


# --------------------------------------------------------------------------
# Planted answers
# --------------------------------------------------------------------------


def test_momentum_winner_is_the_name_with_drift_in_the_formation_window():
    names = [f"N{i}" for i in range(8)] + ["WIN"]
    returns = _noise(1, names)
    formation = slice(ROWS - 252, ROWS - 21)
    returns.iloc[formation, returns.columns.get_loc("WIN")] += 0.004
    # The skipped month falls: momentum must not see it, reversal must.
    returns.iloc[ROWS - 21 :, returns.columns.get_loc("WIN")] -= 0.01

    out = compute_price_factors(returns, factors=["momentum_12_1", "reversal_1m"])
    assert _last(out, "momentum_12_1").idxmax() == "WIN"
    assert _last(out, "reversal_1m").idxmax() == "WIN"


def test_momentum_and_reversal_equal_hand_compounded_returns():
    returns = _noise(2, ["X", "Y"])
    out = compute_price_factors(returns, factors=["momentum_12_1", "reversal_1m"])
    x = returns["X"].to_numpy()
    expected_mom = np.prod(1.0 + x[ROWS - 252 : ROWS - 21]) - 1.0
    expected_rev = -(np.prod(1.0 + x[ROWS - 21 :]) - 1.0)
    assert _last(out, "momentum_12_1")["X"] == pytest.approx(expected_mom, rel=1e-12)
    assert _last(out, "reversal_1m")["X"] == pytest.approx(expected_rev, rel=1e-12)


def test_low_volatility_ranks_the_calm_name_first_and_matches_hand_std():
    names = [f"N{i}" for i in range(6)]
    returns = _noise(3, names, sigma=0.015)
    returns["CALM"] = _noise(4, ["CALM"], sigma=0.002)["CALM"]
    out = compute_price_factors(returns, factors=["low_volatility"])
    last = _last(out, "low_volatility")
    assert last.idxmax() == "CALM"
    expected = -np.std(returns["N0"].to_numpy()[-63:], ddof=1) * np.sqrt(252)
    assert last["N0"] == pytest.approx(expected, rel=1e-12)


def test_low_beta_ranks_the_half_beta_name_first_and_matches_ols():
    returns = _market_panel(5)
    out = compute_price_factors(returns, factors=["low_beta"], benchmark="MKT")
    last = _last(out, "low_beta")
    assert "MKT" not in last.index
    assert last.idxmax() == "DEF"
    slope = np.polyfit(
        returns["MKT"].to_numpy()[-252:], returns["C"].to_numpy()[-252:], 1
    )[0]
    assert last["C"] == pytest.approx(-slope, rel=1e-10)
    assert out["benchmark"] == "MKT"


def test_residual_momentum_finds_alpha_not_beta_in_a_rising_market():
    rng = np.random.default_rng(6)
    market = rng.normal(0.003, 0.01, size=ROWS)
    data = {"MKT": market}
    for i in range(6):
        data[f"N{i}"] = market + rng.normal(0.0, 0.005, size=ROWS)
    data["HIBETA"] = 2.0 * market + rng.normal(0.0, 0.005, size=ROWS)
    data["ALPHA"] = market + 0.002 + rng.normal(0.0, 0.005, size=ROWS)
    returns = pd.DataFrame(data, index=_index())

    out = compute_price_factors(
        returns, factors=["residual_momentum", "momentum_12_1"], benchmark="MKT"
    )
    resid = _last(out, "residual_momentum")
    assert resid.idxmax() == "ALPHA"
    assert resid.idxmax() != "HIBETA"
    # Raw momentum is fooled by the leverage; residual momentum is not.
    assert _last(out, "momentum_12_1").idxmax() == "HIBETA"


def test_residual_momentum_equals_hand_computation():
    returns = _market_panel(7)
    out = compute_price_factors(returns, factors=["residual_momentum"], benchmark="MKT")
    x = returns["MKT"].to_numpy()[-252:]
    y = returns["B"].to_numpy()[-252:]
    beta = np.polyfit(x, y, 1)[0]
    u = (y - beta * x)[:231]
    assert _last(out, "residual_momentum")["B"] == pytest.approx(
        u.sum() / u.std(ddof=1), rel=1e-9
    )


def test_52_week_proximity_is_one_at_a_new_high_and_hand_checked_below_it():
    returns = _noise(8, ["UP", "DROP"])
    returns["UP"] = 0.001
    returns.iloc[-1, returns.columns.get_loc("DROP")] = -0.05
    returns.iloc[-2, returns.columns.get_loc("DROP")] = 0.03
    out = compute_price_factors(returns, factors=["high_52w_proximity"])
    last = _last(out, "high_52w_proximity")
    assert last["UP"] == 1.0
    prices = np.cumprod(1.0 + returns["DROP"].to_numpy()[-252:])
    assert last["DROP"] == pytest.approx(prices[-1] / prices.max(), rel=1e-12)
    assert 0.0 < last["DROP"] < 1.0


# --------------------------------------------------------------------------
# Null, metamorphic, point in time
# --------------------------------------------------------------------------


def test_iid_noise_gives_no_systematic_momentum_winner():
    names = [f"N{i}" for i in range(8)]
    winners = {
        _last(
            compute_price_factors(_noise(s, names), ["momentum_12_1"]), "momentum_12_1"
        ).idxmax()
        for s in range(10, 18)
    }
    assert len(winners) >= 3


def test_permuting_columns_permutes_every_factor():
    returns = _market_panel(9)
    order = ["E", "MKT", "DEF", "A", "C", "D", "B"]
    base = compute_price_factors(returns, benchmark="MKT")
    perm = compute_price_factors(returns[order], benchmark="MKT")
    for name in FACTORS:
        pd.testing.assert_frame_equal(
            perm["factors"][name],
            base["factors"][name][[c for c in order if c != "MKT"]],
        )


def test_equal_weight_market_is_order_free_up_to_rounding():
    returns = _market_panel(10).drop(columns=["MKT"])
    base = compute_price_factors(returns, factors=["low_beta"])
    perm = compute_price_factors(returns[returns.columns[::-1]], factors=["low_beta"])
    pd.testing.assert_frame_equal(
        perm["factors"]["low_beta"],
        base["factors"]["low_beta"][returns.columns[::-1]],
        check_exact=False,
        rtol=1e-12,
    )
    assert base["benchmark"] == "equal_weight"


def test_scaling_returns_keeps_ranks_and_scale_free_values():
    rng = np.random.default_rng(11)
    names = [f"N{i}" for i in range(6)]
    drifts = np.linspace(-0.002, 0.003, len(names))
    returns = pd.DataFrame(
        drifts + rng.normal(0.0, 0.002, size=(ROWS, len(names))),
        index=_index(),
        columns=names,
    )
    returns["MKT"] = rng.normal(0.0005, 0.01, size=ROWS)
    base = compute_price_factors(returns, benchmark="MKT")
    half = compute_price_factors(returns * 0.5, benchmark="MKT")

    for name in ("momentum_12_1", "low_volatility"):
        pd.testing.assert_series_equal(
            _last(base, name).rank(), _last(half, name).rank()
        )
    for name in ("low_beta", "residual_momentum"):
        pd.testing.assert_frame_equal(
            base["factors"][name],
            half["factors"][name],
            check_exact=False,
            rtol=1e-9,
        )


@pytest.mark.parametrize("factor", FACTORS)
def test_no_lookahead(factor):
    returns = _market_panel(12)
    t = ROWS - 60  # past the 21 days momentum skips
    base = compute_price_factors(returns, factors=[factor], benchmark="MKT")
    bumped = returns.copy()
    rng = np.random.default_rng(13)
    bumped.iloc[t + 1 :] = rng.normal(0.0, 0.05, size=bumped.iloc[t + 1 :].shape)
    after = compute_price_factors(bumped, factors=[factor], benchmark="MKT")
    pd.testing.assert_frame_equal(
        base["factors"][factor].iloc[: t + 1], after["factors"][factor].iloc[: t + 1]
    )
    assert (
        not base["factors"][factor]
        .iloc[t + 1 :]
        .equals(after["factors"][factor].iloc[t + 1 :])
    )


def test_no_lookahead_with_equal_weight_market():
    returns = _market_panel(14).drop(columns=["MKT"])
    t = ROWS - 30
    base = compute_price_factors(returns)
    bumped = returns.copy()
    bumped.iloc[t + 1 :] *= -3.0
    after = compute_price_factors(bumped)
    for name in FACTORS:
        pd.testing.assert_frame_equal(
            base["factors"][name].iloc[: t + 1], after["factors"][name].iloc[: t + 1]
        )


# --------------------------------------------------------------------------
# Missing data, shape, warnings
# --------------------------------------------------------------------------


def test_values_before_the_window_is_full_are_nan():
    out = compute_price_factors(_noise(15, ["X", "Y"]))
    for name, lookback in out["lookbacks"].items():
        frame = out["factors"][name]
        assert frame.iloc[: lookback - 1].isna().all().all()
        assert frame.iloc[lookback - 1 :].notna().all().all()
    assert out["lookbacks"] == LOOKBACKS


def test_coverage_threshold_decides_between_value_and_nan():
    returns = _noise(16, ["SPARSE", "OK", "FULL"])
    returns.iloc[-60:-21, 0] = np.nan  # 39 of 231 formation days missing: 83%
    returns.iloc[-100:-21, 1] = np.nan  # 79 of 231 missing: 66%
    out = compute_price_factors(returns, factors=["momentum_12_1"])
    last = _last(out, "momentum_12_1")
    assert np.isfinite(last["SPARSE"])
    assert np.isnan(last["OK"])
    assert np.isfinite(last["FULL"])
    strict = compute_price_factors(returns, ["momentum_12_1"], min_coverage=1.0)
    assert np.isnan(_last(strict, "momentum_12_1")["SPARSE"])
    assert any("momentum_12_1 has no score" in w for w in out["warnings"])
    present = returns["SPARSE"].to_numpy()[ROWS - 252 : ROWS - 21]
    assert last["SPARSE"] == pytest.approx(np.nanprod(1.0 + present) - 1.0, rel=1e-12)


def test_warnings_travel_with_the_result():
    out = compute_price_factors(_noise(17, ["X", "Y"]))
    text = " ".join(out["warnings"])
    assert "survivorship" in text
    assert "fewer than 10" in text
    assert "equal-weighted" in text
    many = compute_price_factors(
        _market_panel(18).join(_noise(19, [f"Z{i}" for i in range(6)])),
        benchmark="MKT",
    )
    joined = " ".join(many["warnings"])
    assert "survivorship" in joined
    assert "fewer than 10" not in joined
    assert "equal-weighted" not in joined


def test_deterministic():
    returns = _market_panel(20)
    a = compute_price_factors(returns, benchmark="MKT")
    b = compute_price_factors(returns, benchmark="MKT")
    for name in FACTORS:
        pd.testing.assert_frame_equal(a["factors"][name], b["factors"][name])


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------


def test_refuses_infinite_values():
    returns = _noise(21, ["X", "Y"])
    returns.iloc[5, 1] = np.inf
    with pytest.raises(ValidationError, match="infinite"):
        compute_price_factors(returns)


def test_refuses_unsorted_and_duplicated_index():
    returns = _noise(22, ["X", "Y"])
    with pytest.raises(ValidationError, match="sorted"):
        compute_price_factors(returns.iloc[::-1])
    dup = pd.concat([returns.iloc[:1], returns])
    with pytest.raises(ValidationError, match="repeats"):
        compute_price_factors(dup)


def test_refuses_unknown_factor_naming_the_valid_ones():
    with pytest.raises(ValidationError, match="momentum_12_1"):
        compute_price_factors(_noise(23, ["X"]), factors=["value"])


def test_refuses_too_short_history_naming_the_shortfall():
    returns = _noise(24, ["X"], rows=200)
    with pytest.raises(ValidationError, match="52 more"):
        compute_price_factors(returns)
    # A short factor alone is fine on the same history.
    assert compute_price_factors(returns, factors=["reversal_1m"])["factors"]


def test_refuses_other_bad_inputs():
    returns = _noise(25, ["X", "Y"])
    with pytest.raises(ValidationError, match="benchmark"):
        compute_price_factors(returns, benchmark="SPY")
    with pytest.raises(ValidationError, match="min_coverage"):
        compute_price_factors(returns, min_coverage=0.0)
    with pytest.raises(ValidationError, match="below -1"):
        compute_price_factors(returns.assign(X=-1.5))
    with pytest.raises(ValidationError, match="DatetimeIndex"):
        compute_price_factors(returns.reset_index(drop=True))
    with pytest.raises(ValidationError, match="empty"):
        compute_price_factors(returns.iloc[:0])
    with pytest.raises(ValidationError, match="DataFrame"):
        compute_price_factors(returns.to_numpy())
