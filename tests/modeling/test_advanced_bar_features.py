"""Arithmetic, missing bars and temporal boundaries of the added bar signals."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from standard_quant_tools.analysis.microstructure_estimators import corwin_schultz_pairs
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.dataset.builder import build_dataset
from standard_quant_tools.modeling.features import FeatureContext, get_feature
from standard_quant_tools.modeling.features.params import (
    resolve_params,
    resolved_lookback,
)
from standard_quant_tools.modeling.specs import DatasetSpec

from .conftest import make_ohlcv

ENTITY = [
    "market.overnight_gap",
    "market.intraday_return",
    "liquidity.dollar_volume",
    "liquidity.roll_spread",
    "liquidity.corwin_schultz_spread",
    "risk.residual_momentum",
]
UNIVERSE = [
    "breadth.advance_fraction",
    "breadth.return_dispersion",
    "peers.excess_return",
    "peers.momentum",
    "network.weighted_degree",
    "network.neighbor_return",
]


@pytest.mark.parametrize("feature", ENTITY + UNIVERSE)
def test_prefix_independence(feature):
    data = make_ohlcv("A", 120)
    if feature in UNIVERSE:
        data = pd.DataFrame(
            {s: make_ohlcv(s, 120).Close.pct_change(fill_method=None) for s in "ABCD"}
        )
        data.iloc[13:23, 0] = np.nan
    context = FeatureContext(benchmark_close=make_ohlcv("B", 120).Close, interval="1d")
    fn = get_feature(feature).fn
    full = fn(data, context)
    prefix = fn(data.iloc[:95], context)
    if feature in ENTITY:
        assert_series_equal(full.iloc[:95], prefix, check_exact=True)
    else:
        assert_frame_equal(full.iloc[:95], prefix, check_exact=True)
    assert full.notna().to_numpy().any()


def test_gap_and_bar_return_compound_to_the_close_return():
    data = make_ohlcv("A", 20)
    gap = get_feature("market.overnight_gap").fn(data, None)
    intraday = get_feature("market.intraday_return").fn(data, None)
    np.testing.assert_allclose(
        (1 + gap) * (1 + intraday) - 1, data.Close.pct_change(fill_method=None)
    )
    data.iloc[5, data.columns.get_loc("Open")] = 0
    assert pd.isna(get_feature("market.intraday_return").fn(data, None).iloc[5])


def test_spread_proxies_match_trailing_definitions():
    data = make_ohlcv("A", 50)
    high, low = data.High, data.Low
    raw = corwin_schultz_pairs(high.shift(), low.shift(), high, low)
    actual = get_feature("liquidity.corwin_schultz_spread").fn(data, None, window=5)
    assert_series_equal(actual, raw.clip(lower=0).rolling(5).mean())
    data["Close"] = np.arange(1, 51, dtype=float) ** 2
    assert get_feature("liquidity.roll_spread").fn(data, None).isna().all()
    data["Close"] = np.tile([10.0, 11.0], 25)
    actual = get_feature("liquidity.roll_spread").fn(data, None, window=4)
    assert actual.iloc[5] == pytest.approx(2 * np.sqrt(4.0 / 3.0) / 11.0)
    assert actual.iloc[:5].isna().all()


def test_residual_momentum_coefficients_exclude_the_predicted_return():
    data, bench = make_ohlcv("AAA", 50), make_ohlcv("SPY", 50)
    context = FeatureContext(benchmark_close=bench.Close)
    x = np.log(bench.Close).diff().to_numpy()
    y = np.log(data.Close).diff().to_numpy()
    actual = get_feature("risk.residual_momentum").fn(
        data, context, window=10, lookback=3
    )
    residuals = []
    for i in range(11, 14):
        past = np.column_stack([np.ones(10), x[i - 10 : i]])
        alpha, beta = np.linalg.lstsq(past, y[i - 10 : i], rcond=None)[0]
        residuals.append(y[i] - alpha - beta * x[i])
    assert actual.iloc[:13].isna().all()
    assert actual.iloc[13] == pytest.approx(sum(residuals), abs=1e-12)


def test_breadth_excludes_missing_names_and_peer_returns_exclude_self():
    returns = pd.DataFrame(
        {"A": [0.4, 0.1, 0.3], "B": [0.3, np.nan, np.nan], "C": [-0.3, 0.1, np.nan]}
    )
    breadth = get_feature("breadth.advance_fraction").fn(returns, None)
    np.testing.assert_allclose(breadth.A, [2.0 / 3.0, 1.0, np.nan])
    dispersion = get_feature("breadth.return_dispersion").fn(returns, None)
    assert dispersion.A.iloc[0] == pytest.approx(np.std([0.4, 0.3, -0.3], ddof=1))
    excess = get_feature("peers.excess_return").fn(returns, None)
    np.testing.assert_allclose(excess.A, [0.4, 0.0, np.nan])
    momentum = get_feature("peers.momentum").fn(returns, None, lookback=2)
    assert momentum.A.iloc[1] == pytest.approx(0.1)
    assert pd.isna(
        get_feature("peers.excess_return").fn(returns, None, min_peers=2).A.iloc[1]
    )


def test_signed_neighbor_edges_use_only_prior_bars_and_ignore_missing_peers():
    data = np.arange(21, dtype=float) / 1000
    frame = pd.DataFrame({"A": data, "B": -data, "C": np.sin(data * 1000)})
    frame.loc[20] = [-0.8, 0.25, 0.9]
    fn = get_feature("network.neighbor_return").fn
    actual = fn(frame, None, window=20, neighbors=1, refit_every=1)
    assert actual.A.iloc[20] == pytest.approx(-0.25)
    assert actual.iloc[:20].isna().all().all()
    assert_frame_equal(
        actual,
        fn(frame[["C", "B", "A"]], None, window=20, neighbors=1, refit_every=1)[
            frame.columns
        ],
    )
    frame.loc[20, "B"] = np.nan
    assert pd.isna(fn(frame, None, window=20, neighbors=1, refit_every=1).A.iloc[20])


@pytest.mark.parametrize(
    "feature,param",
    [
        ("peers.excess_return", "min_peers"),
        ("network.neighbor_return", "neighbors"),
        ("network.neighbor_return", "refit_every"),
        ("risk.residual_momentum", "lookback"),
    ],
)
def test_invalid_feature_parameters_are_rejected_before_fetch(feature, param):
    with pytest.raises(ValidationError, match=param):
        resolve_params(get_feature(feature), {param: 0})


def test_resolved_warmup_is_additive_for_a_rolling_regression_followed_by_a_sum():
    d = get_feature("risk.residual_momentum")
    assert (
        resolved_lookback(d, resolve_params(d, {"window": 100, "lookback": 35})) == 135
    )


def test_membership_reconstitution_refreshes_network(patched_multi_factory):
    dates = make_ohlcv("AAA").index
    events = [
        dict(
            entity=s,
            effective_time="2021-01-01",
            available_time="2020-12-31",
            member=True,
        )
        for s in ["AAA", "BBB", "CCC"]
    ]
    events.append(
        dict(
            entity="CCC",
            effective_time=str(dates[147].date()),
            available_time="2021-12-31",
            member=False,
        )
    )
    spec = DatasetSpec(
        universe=["AAA", "BBB", "CCC"],
        start="2022-01-01",
        end="2023-12-31",
        features=[
            dict(id=id_, params={"window": 20, "refit_every": 13})
            for id_ in [
                "network.neighbor_return",
                "network.weighted_degree",
                "network.avg_correlation",
            ]
        ],
        target={"horizon": 1},
        membership=events,
    )
    panel = build_dataset(spec)["panel"]
    rows = panel.loc[panel.date == dates[147]].set_index("entity")
    assert set(rows.index) == {"AAA", "BBB"}
    a, b = [
        make_ohlcv(symbol).Close.pct_change(fill_method=None)
        for symbol in ("AAA", "BBB")
    ]
    expected = a.iloc[127:147].corr(b.iloc[127:147])
    assert rows.loc["AAA", "network.weighted_degree"] == pytest.approx(abs(expected))
    assert rows.loc["AAA", "network.neighbor_return"] == pytest.approx(
        np.sign(expected) * b.iloc[147]
    )
    assert rows.loc["AAA", "network.avg_correlation"] == pytest.approx(
        a.iloc[128:148].corr(b.iloc[128:148])
    )
