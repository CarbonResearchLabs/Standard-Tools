"""Numeric references and causal histories for bar risk features."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.dataset.builder import build_dataset
from standard_quant_tools.modeling.dataset.lags import lag_column_name
from standard_quant_tools.modeling.features import FeatureContext, get_feature
from standard_quant_tools.modeling.features.params import (
    is_recursive,
    resolve_params,
    resolved_lookback,
    resolved_warmup,
    smoother_decay_bars,
)
from standard_quant_tools.modeling.specs import DatasetSpec, FeatureSpec, TargetSpec

from .conftest import make_ohlcv

FEATURES = [
    "market.range_shock",
    "market.distance_to_high",
    "risk.realized_variance",
    "risk.downside_variance_share",
    "risk.ewma_variance",
    "risk.volatility_of_volatility",
    "risk.downside_correlation",
    "risk.downside_beta",
]


def _prices(returns):
    return pd.Series(100 * np.exp(np.r_[0.0, np.cumsum(returns)]))


@pytest.mark.parametrize("name", FEATURES)
def test_no_future_prices_or_market_moves_change_prior_signals(name):
    bars = make_ohlcv("AAA", 380)
    reference = make_ohlcv("SPY", 380).Close
    cut = 290
    fn = get_feature(name).fn
    context = FeatureContext(benchmark_close=reference)
    full = fn(bars, context)
    prefix = fn(bars.iloc[:cut], FeatureContext(benchmark_close=reference.iloc[:cut]))
    assert prefix.notna().any()
    assert_series_equal(full.iloc[:cut], prefix, check_exact=True)
    changed = bars.copy()
    changed.iloc[cut:, :4] *= 3.0
    changed_market = reference.copy()
    changed_market.iloc[cut:] *= 0.01
    changed_signal = fn(changed, FeatureContext(benchmark_close=changed_market))
    assert_series_equal(changed_signal.iloc[:cut], prefix, check_exact=True)


def test_distance_uses_prior_high_not_the_current_close_or_current_high():
    bars = pd.DataFrame(
        {"High": [110.0, 120.0, 105.0, 140.0], "Close": [105.0, 115.0, 100.0, 132.0]}
    )
    signal = get_feature("market.distance_to_high").fn(bars, None, window=3)
    assert signal.iloc[:3].isna().all()
    assert signal.iloc[3] == pytest.approx(0.1)
    bars.loc[3, "High"] = 1000.0
    assert_series_equal(
        signal, get_feature("market.distance_to_high").fn(bars, None, window=3)
    )


def test_log_range_shock_uses_only_the_previous_reference_sample():
    ranges = np.array([0.01, 0.03, 0.02, 0.08])
    bars = pd.DataFrame({"Low": [100.0] * 4, "High": 100 * np.exp(ranges)})
    fn = get_feature("market.range_shock").fn
    actual = fn(bars, None, window=3)
    assert actual.iloc[:3].isna().all()
    assert actual.iloc[3] == pytest.approx(
        (ranges[3] - ranges[:3].mean()) / ranges[:3].std(ddof=1)
    )
    bars.loc[:2, "High"] = 110.0
    assert fn(bars, None, window=3).isna().all()
    bars.loc[1, "High"] = 90.0
    assert fn(bars, None, window=3).isna().all()


def test_decimal_variance_and_downside_fraction_share_the_same_returns():
    r = np.array([0.01, -0.02, 0.005, -0.014, 0.015])
    bars = pd.DataFrame({"Close": _prices(r)})
    variance = get_feature("risk.realized_variance").fn(bars, None, window=5)
    downside = get_feature("risk.downside_variance_share").fn(bars, None, window=5)
    assert variance.iloc[:5].isna().all()
    assert variance.iloc[-1] == pytest.approx(np.mean(r * r))
    assert downside.iloc[-1] == pytest.approx((r[r < 0] ** 2).sum() / (r * r).sum())
    flat = bars.assign(Close=100.0)
    assert (
        get_feature("risk.realized_variance").fn(flat, None, window=5).iloc[-1] == 0.0
    )
    assert pd.isna(
        get_feature("risk.downside_variance_share").fn(flat, None, window=5).iloc[-1]
    )


def test_ewma_seed_gap_reset_and_warmup():
    bars = pd.DataFrame(
        {"Close": _prices([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])}
    )
    definition = get_feature("risk.ewma_variance")
    signal = definition.fn(bars, None, span=3)
    assert signal.iloc[:3].isna().all()
    assert signal.iloc[3] == pytest.approx(0.25 * 0.1**2 + 0.25 * 0.2**2 + 0.5 * 0.3**2)
    bars.loc[4, "Close"] = np.nan
    after = definition.fn(bars, None, span=3)
    assert after.iloc[4:8].isna().all()
    assert after.iloc[8] == pytest.approx(0.25 * 0.6**2 + 0.25 * 0.7**2 + 0.5 * 0.8**2)
    assert_series_equal(after.iloc[:4], signal.iloc[:4], check_exact=True)
    params = resolve_params(definition, {"span": 3})
    assert is_recursive(definition)
    assert resolved_lookback(definition, params) == 3
    assert resolved_warmup(definition, params) == 1 + smoother_decay_bars(0.5)


def test_volatility_of_volatility_uses_per_bar_rms_and_additive_history():
    r = np.array([0.1, -0.02, 0.04, -0.06, 0.3])
    definition = get_feature("risk.volatility_of_volatility")
    params = resolve_params(definition, {"vol_window": 3, "window": 3})
    actual = definition.fn(pd.DataFrame({"Close": _prices(r)}), None, **params)
    expected = [np.sqrt(np.mean(r[i : i + 3] ** 2)) for i in range(3)]
    assert resolved_lookback(definition, params) == 5
    assert actual.iloc[:5].isna().all()
    assert actual.iloc[-1] == pytest.approx(np.std(expected, ddof=1))


@pytest.mark.parametrize("name", ["risk.downside_beta", "risk.downside_correlation"])
def test_downside_benchmark_condition_and_full_history(name):
    market = np.array([-0.01, 0.30, -0.02, -0.04, 0.21, -0.018])
    asset = np.array([-0.04, -0.40, -0.03, -0.10, -0.17, -0.01])
    mask = market < 0
    bars = pd.DataFrame({"Close": _prices(asset)})
    context = FeatureContext(benchmark_close=_prices(market))
    fn = get_feature(name).fn
    result = fn(bars, context, window=6, min_observations=4)
    if name.endswith("beta"):
        expected = np.polyfit(market[mask], asset[mask], 1)[0]
    else:
        expected = np.corrcoef(market[mask], asset[mask])[0, 1]
    assert result.iloc[:6].isna().all()
    assert result.iloc[-1] == pytest.approx(expected)
    assert fn(bars, context, window=6, min_observations=5).isna().all()
    incomplete = FeatureContext(benchmark_close=context.benchmark_close.drop(index=2))
    assert fn(bars, incomplete, window=6, min_observations=2).isna().all()
    constant = FeatureContext(benchmark_close=_prices([-0.01] * 6))
    assert fn(bars, constant, window=6, min_observations=2).isna().all()
    with pytest.raises(ValidationError, match="benchmark"):
        fn(bars, FeatureContext(), window=6, min_observations=2)


@pytest.mark.parametrize(
    "name,params",
    [
        ("market.range_shock", {"window": 1}),
        ("market.distance_to_high", {"window": -1}),
        ("risk.realized_variance", {"window": 100001}),
        ("risk.downside_variance_share", {"window": 1.5}),
        ("risk.ewma_variance", {"span": 1}),
        ("risk.volatility_of_volatility", {"window": 1}),
        ("risk.volatility_of_volatility", {"vol_window": 0}),
        ("risk.downside_beta", {"window": 6, "min_observations": 7}),
        ("risk.downside_correlation", {"min_observations": True}),
        ("risk.downside_correlation", {"min_observations": 1}),
    ],
)
def test_bounds_are_checked_during_parameter_resolution(name, params):
    with pytest.raises(ValidationError):
        resolve_params(get_feature(name), params)


def test_multiscale_features_match_reverse_window_targets_and_lags(
    patched_multi_factory,
):
    horizons = [1, 5, 22]
    features = [
        FeatureSpec(
            id="risk.realized_variance",
            alias=f"rv_{n}",
            params={"window": n},
            lags=[1, 5],
        )
        for n in horizons
    ]
    spec = DatasetSpec(
        universe=["AAA", "BBB"],
        start="2022-01-01",
        end="2023-12-31",
        features=features,
        target=TargetSpec(type="future_realized_variance", horizons=horizons),
    )
    built = build_dataset(spec)
    panel = built["panel"]
    assert len(built["feature_ids"]) == 9
    for _, group in panel.groupby("entity"):
        for n in horizons:
            # Backward n-bar variance at t+n is the forward n-bar target
            # at t. All three features remain known at their own timestamp.
            name = f"rv_{n}"
            assert group[name].iloc[:-n].notna().all()
            np.testing.assert_array_equal(
                group[name].iloc[n:].to_numpy(),
                group[f"target__h{n}"].iloc[:-n].to_numpy(),
            )
            for lag in (1, 5):
                np.testing.assert_array_equal(
                    group[lag_column_name(name, lag)].iloc[lag:].to_numpy(),
                    group[name].iloc[:-lag].to_numpy(),
                )
