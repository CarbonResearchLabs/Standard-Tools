"""The dataset builder shares work and resolves derived inputs before shifting."""

from collections import Counter
from unittest.mock import patch

import pandas as pd
import pytest

from standard_quant_tools.data.factory import DataFactory
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.dataset import builder, panel_features, pit_features
from standard_quant_tools.modeling.features import FEATURE_REGISTRY
from standard_quant_tools.modeling.specs import DatasetSpec, FeatureSpec

from .test_pit_features import _provider


@pytest.fixture
def provider(monkeypatch):
    source = _provider()
    monkeypatch.setattr(DataFactory, "get_provider", lambda *_: source)
    return source


def _dataset(**kwargs):
    defaults = {
        "universe": ["AAA", "BBB", "CCC"],
        "start": "2022-01-01",
        "end": "2023-12-31",
        "features": [{"id": "market.momentum", "alias": "mom"}],
        "target": {"horizon": 5},
    }
    return DatasetSpec(**{**defaults, **kwargs})


@pytest.mark.parametrize(
    "target", ["forward_return", "forward_return_rank", "forward_return_market_neutral"]
)
def test_each_horizon_is_computed_once_per_entity(provider, target):
    spec = _dataset(target={"type": target, "horizons": [10, 1, 5]})
    with (
        patch.object(builder, "build_target", wraps=builder.build_target) as labels,
        patch.object(
            builder, "build_label_end_dates", wraps=builder.build_label_end_dates
        ) as ends,
        patch.object(
            builder,
            "apply_cross_sectional_target",
            wraps=builder.apply_cross_sectional_target,
        ) as stage,
    ):
        result = builder.build_dataset(spec)
    for callback in (labels, ends):
        assert Counter(c.args[1].horizon for c in callback.call_args_list) == {
            1: 3,
            5: 3,
            10: 3,
        }
    assert stage.call_count == (0 if target == "forward_return" else 3)
    panel = result["panel"]
    pd.testing.assert_series_equal(panel.target, panel.target__h1, check_names=False)
    pd.testing.assert_series_equal(
        panel.label_end_date, panel.label_end_date__h1, check_names=False
    )
    assert panel.target__h10.isna().sum() > panel.target__h5.isna().sum() > 0


def _filing_dataset(**options):
    return _dataset(
        features=[
            {"id": "market.momentum", "alias": "mom"},
            {
                "id": "fundamental.diluted_eps",
                "alias": "eps",
                "params": {"max_staleness_days": 40},
            },
        ],
        derived=[
            {"name": "mix", "op": "product", "inputs": ["mom", "eps"]},
            {"name": "total", "op": "sum", "inputs": ["mix", "eps"], "lags": [1]},
        ],
        **options,
    )


@pytest.mark.parametrize("training", [True, False])
def test_asof_inputs_join_once_before_lagged_derivations(provider, training):
    spec = _filing_dataset(missing={"policy": "keep"})
    result = builder.build_dataset(spec, include_target=training)
    assert provider.get_point_in_time_records.call_count == 1
    assert "fundamentals" in result["temporal_bundle"]["kinds"]
    panel = result["panel"]
    assert ("target" in panel.columns) == training
    assert result["feature_ids"] == ["mom", "eps", "mix", "total", "total__lag1"]
    assert result["drop_attribution"]["per_feature"]["mix"]["n_missing"] > 0
    pd.testing.assert_series_equal(panel.mix, panel.mom * panel.eps, check_names=False)
    pd.testing.assert_series_equal(
        panel.total__lag1, panel.groupby("entity").total.shift(), check_names=False
    )
    aaa = panel[panel.entity == "AAA"].set_index("date")
    assert pd.isna(aaa.loc["2023-07-14", "total"])
    assert aaa.loc["2023-08-01", "eps"] == 1.2
    assert aaa.loc["2023-08-21", "eps"] == 1.05


def test_lag_does_not_jump_across_unavailable_records(provider):
    all_rows = builder.build_dataset(_filing_dataset(missing={"policy": "keep"}))
    kept = all_rows["panel"].dropna(subset=all_rows["feature_ids"])
    dropped = builder.build_dataset(_filing_dataset())["panel"]
    pd.testing.assert_frame_equal(dropped, kept.reset_index(drop=True))


def test_bounded_fill_cannot_extend_a_stale_filing(provider):
    spec = _filing_dataset(
        missing={
            "policy": "forward_fill_bounded",
            "features": ["eps"],
            "max_staleness_bars": 3,
        }
    )
    with pytest.raises(ValidationError, match="max_staleness_days"):
        builder.build_dataset(spec)
    assert provider.get_ohlcv.call_count == 0
    assert provider.get_ohlcv_async.await_count == 0
    assert provider.get_point_in_time_records.call_count == 0


@pytest.mark.parametrize("training", [True, False])
def test_aliases_share_raw_values_only_within_one_build(provider, training):
    spec = _dataset(
        features=[
            {"id": "market.momentum", "alias": "mom"},
            {
                "id": "market.momentum",
                "alias": "other",
                "params": {"lookback": 20},
                "lags": [5],
            },
            {"id": "market.momentum", "alias": "slower", "params": {"lookback": 60}},
            {"id": "peers.excess_return", "alias": "relative"},
            {"id": "peers.excess_return", "alias": "peer_alias", "lags": [1]},
            {"id": "technical.rsi", "alias": "rsi"},
            {"id": "technical.rsi", "alias": "rsi_again", "lags": [2]},
            {"id": "fundamental.diluted_eps", "alias": "eps"},
            {"id": "fundamental.diluted_eps", "alias": "eps_alias"},
        ],
        derived=[{"name": "joined", "op": "sum", "inputs": ["eps_alias", "other"]}],
    )
    with (
        patch.object(
            builder, "_check_entity_output", wraps=builder._check_entity_output
        ) as entity,
        patch.object(
            builder, "_check_universe_output", wraps=builder._check_universe_output
        ) as universe,
        patch.object(pit_features, "asof_join", wraps=pit_features.asof_join) as join,
        patch.object(
            panel_features,
            "technical_indicators_panel",
            wraps=panel_features.technical_indicators_panel,
        ) as native,
    ):
        shared = builder.build_dataset(spec, include_target=training)
        assert Counter(c.args[1] for c in entity.call_args_list) == {
            "mom": 3,
            "slower": 3,
            "rsi": 3,
        }
        assert universe.call_count == join.call_count == 1
        assert native.call_count == int(panel_features.HAS_CPP)
        builder.build_dataset(spec, include_target=training)
        assert universe.call_count == join.call_count == 2
        assert entity.call_count == 18
    with patch.object(builder, "shared_feature_outputs", return_value={}):
        separate = builder.build_dataset(spec, include_target=training)
    pd.testing.assert_frame_equal(shared["panel"], separate["panel"], check_exact=True)
    for key in ("feature_ids", "data_hash", "drop_attribution", "warnings"):
        assert shared[key] == separate[key]


def test_shared_filings_still_have_individual_coverage_and_staleness(provider):
    spec = _dataset(
        features=[
            {"id": "fundamental.diluted_eps", "alias": "eps"},
            {"id": "fundamental.diluted_eps", "alias": "copy"},
            {
                "id": "fundamental.diluted_eps",
                "alias": "fresh",
                "params": {"max_staleness_days": 40},
            },
        ],
        missing={"policy": "keep"},
    )
    with patch.object(pit_features, "asof_join", wraps=pit_features.asof_join) as join:
        built = builder.build_dataset(spec)
    assert join.call_count == 2
    panel = built["panel"]
    pd.testing.assert_series_equal(panel["eps"], panel["copy"], check_names=False)
    assert panel["fresh"].isna().sum() > panel["eps"].isna().sum()
    attribution = built["drop_attribution"]["per_feature"]
    assert attribution["eps"] == attribution["copy"]


def test_custom_override_bypasses_shared_and_native_paths(provider, monkeypatch):
    calls = []

    def custom(bars, context, period=14):
        calls.append(period)
        return pd.Series(float(len(calls)), index=bars.index)

    definition = FEATURE_REGISTRY["technical.rsi"].model_copy(update={"fn": custom})
    monkeypatch.setitem(FEATURE_REGISTRY, definition.id, definition)
    spec = _dataset(
        features=[
            {"id": "technical.rsi", "alias": "first"},
            {"id": "technical.rsi", "alias": "second"},
        ]
    )
    panel = builder.build_dataset(spec)["panel"]
    assert calls == [14] * 6
    assert (panel["second"] - panel["first"]).eq(1.0).all()


def test_sharing_keys_keep_types_and_decline_nested_values():
    options = [True, 1, 1.0, -0.0, 0.0, [1], [1], {"x": 1}, {"x": 1}, 1]
    specs = [
        FeatureSpec(id="market.momentum", alias=f"a{i}") for i in range(len(options))
    ]
    assert builder.shared_feature_outputs(
        specs,
        [FEATURE_REGISTRY["market.momentum"]] * len(specs),
        [{"value": v} for v in options],
    ) == {"a9": "a1"}
