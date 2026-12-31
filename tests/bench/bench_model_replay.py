"""Reproduce the daily model comparisons using a local OHLCV CSV.

    python tests/bench/bench_model_replay.py --bars daily.csv

Requires exchange_calendars. The input columns are ts_event, symbol, open,
high, low, close and volume. Dates must be UTC session labels. No provider
request is made. Temporary registered models live only in the isolated
benchmark directory. The continuous-history sample is a stress fixture,
with selection bias, and must not be treated as a historical investable
universe.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from standard_quant_tools.data.factory import DataFactory
from standard_quant_tools.data.metadata import DataSetMetadata
from standard_quant_tools.modeling import (
    DatasetSpec,
    ModelSpec,
    PredictionTransformSpec,
    artifacts,
    build_dataset,
    evaluate_model_portfolio,
    run_experiment,
    score_model,
)
from standard_quant_tools.modeling.registry.model_registry import load_manifest
from standard_quant_tools.modeling.validation.comparison import paired_comparison
from standard_quant_tools.modeling.validation.variance import qlike


def report(name, **values):
    print(
        json.dumps({"name": name, **values}, default=str, allow_nan=False), flush=True
    )


class LocalSample:
    def __init__(self, path: Path):
        import exchange_calendars as xcals

        fields = ["open", "high", "low", "close", "volume"]
        raw = pd.read_csv(path, usecols=["ts_event", "symbol", *fields])
        raw["ts_event"] = pd.to_datetime(raw.ts_event, utc=True).dt.tz_localize(None)
        if raw.empty or raw[["ts_event", "symbol"]].isna().any().any():
            raise ValueError(
                "Supply nonempty OHLCV data with a date and symbol on each row."
            )
        if (raw.ts_event != raw.ts_event.dt.normalize()).any() or raw.duplicated(
            ["ts_event", "symbol"]
        ).any():
            raise ValueError("Expected unique daily UTC session labels per symbol.")
        self.grid = pd.DatetimeIndex(
            xcals.get_calendar("XNYS").sessions_in_range(
                raw.ts_event.min(), raw.ts_event.max()
            )
        ).tz_localize(None)
        if len(self.grid) < 800:
            raise ValueError(
                "Supply at least 800 sessions to reproduce both experiments."
            )
        raw = (
            raw[raw.ts_event.isin(self.grid)]
            .sort_values("ts_event")
            .set_index("ts_event")
        )
        frames = {}
        for name, frame in raw.groupby("symbol"):
            prices = frame[fields].astype(float).rename(columns=str.title)
            if (
                len(prices) == len(self.grid)
                and np.isfinite(prices.to_numpy()).all()
                and (prices > 0).all().all()
            ):
                prices.attrs.update(
                    adjusted=False, split_adjusted=False, dividend_adjusted=False
                )
                frames[str(name)] = prices
        if len(frames) < 36:
            raise ValueError(
                "Need 36 symbols with complete positive bars on the requested grid."
            )
        selected = sorted(frames)[:: max(1, len(frames) // 36)][:36]
        self.frames = {key: frames[key] for key in selected}
        self.benchmark = "SPY" if "SPY" in frames else selected[0]
        self.benchmark_bars = frames[self.benchmark]
        report(
            "input",
            symbols=raw.symbol.nunique(),
            sessions=len(self.grid),
            selected=len(selected),
            scoring_date=self.grid[-1],
        )

    def get_metadata(self, symbol, interval="1d"):
        return DataSetMetadata(
            provider="databento",
            split_adjusted=False,
            dividend_adjusted=False,
            survivorship_free=False,
            point_in_time=False,
            frequency=interval,
            timezone="UTC",
        )

    def get_ohlcv(self, symbol, start, end, interval="1d"):
        if interval != "1d":
            raise ValueError("This benchmark expects daily bars.")
        bars = self.benchmark_bars if symbol == self.benchmark else self.frames[symbol]
        return bars.loc[start:end].copy()

    def build(self, features, target, sessions):
        spec = DatasetSpec(
            universe=list(self.frames),
            benchmark=self.benchmark,
            provider="databento",
            calendar="XNYS",
            start=self.grid[-sessions].date().isoformat(),
            end=self.grid[-12].date().isoformat(),
            return_alignment="aligned",
            features=features,
            target=target,
            missing={"policy": "drop"},
        )
        data = build_dataset(spec)
        data["dataset_spec"] = spec.model_dump()
        report(
            "panel",
            label=data["target_id"],
            rows=len(data["panel"]),
            columns=len(data["feature_ids"]),
            data_hash=data["data_hash"],
        )
        return data

    def run(self, data, label, estimator, *, long=False, params=None, **options):
        train, test = (300, 80) if long else (240, 70)
        spec = ModelSpec(
            task=options.pop("task", "regression"),
            estimator={"type": estimator, "params": params or {}},
            validation={
                "train_window": train,
                "test_window": test,
                "embargo": 6,
                "min_folds": 2,
            },
            budget={"max_parallelism": 1},
            **options,
        )
        result = run_experiment(data, spec, dataset_id="ds_replay_" + label)
        model_id = result["model_id"]
        manifest = load_manifest(model_id)
        panel = artifacts.load_artifact(result["oos_predictions_uri"])
        if panel.attrs.get("prediction_contract") != manifest.prediction_contract:
            raise AssertionError(
                "The prediction metadata did not survive serialization."
            )
        if not np.isfinite(panel.prediction).all():
            raise AssertionError("The model emitted nonfinite OOS scores.")
        scores = []
        formats = ["joblib"]
        if importlib.util.find_spec("skops") is not None:
            formats.append("skops")
        for fmt in formats:
            with patch.dict(os.environ, {"SQT_MODEL_FORMAT": fmt}):
                saved = score_model(
                    model_id,
                    self.grid[-1].date().isoformat(),
                    list(self.frames),
                    lookback_days=1300,
                )
                scored = artifacts.load_artifact(saved["predictions_uri"])
                if (
                    len(scored) != len(self.frames)
                    or not np.isfinite(scored.prediction).all()
                ):
                    raise AssertionError(f"Incomplete live scores in {fmt}.")
                scores.append(scored)
        if len(scores) > 1:
            pd.testing.assert_frame_equal(*scores, atol=1e-12, rtol=1e-10)
        metrics = result["oos_metrics"]
        keys = (
            "cs_rank_ic_mean",
            "mae",
            "mae__h5",
            "ndcg_at_5",
            "ndcg_at_10",
            "qlike",
            "baseline_mean_qlike",
            "variance_calibration_ratio",
            "interval_score",
            "interval_width",
            "interval_coverage",
            "interval_coverage_low",
            "interval_coverage_high",
        )
        report(
            label,
            folds=result["n_folds"],
            rows=len(panel),
            formats=formats,
            **{key: metrics[key] for key in keys if key in metrics},
        )
        joined = panel.merge(
            data["panel"], on=["date", "entity"], validate="one_to_one"
        )
        if len(joined) != len(panel):
            raise AssertionError("Not every prediction matched a row of realized data.")
        return model_id, joined


def compare(a, b, *, task="regression", horizon=1):
    """The comparison library reports B minus A. Supply the baseline first."""
    cols = ["date", "entity", "prediction", "target"]
    pd.testing.assert_frame_equal(a[cols[:2]], b[cols[:2]])
    return paired_comparison(
        a[cols],
        b[cols],
        task=task,
        horizon=horizon,
        block_size=10,
        n_bootstrap=2000,
        seed=101,
    )


def models(sample):
    names = [
        "market.intraday_return",
        "market.overnight_gap",
        "liquidity.dollar_volume",
        "risk.realized_volatility",
        "market.momentum",
        "technical.rsi",
        "peers.excess_return",
        "breadth.return_dispersion",
    ]
    features = [
        {"id": key, "lags": [1, 2, 3] if i < 2 else []} for i, key in enumerate(names)
    ]
    data = sample.build(features, {"type": "next_open_return", "horizons": [1, 5]}, 530)
    _, baseline = sample.run(data, "ridge", "ridge")
    steps = [
        {
            "type": "graph_aggregate",
            "params": {"on": names[3:5], "signals": names[:2], "neighbors": 4},
        },
        {"type": "zscore"},
    ]
    _, graph = sample.run(data, "graph", "ridge", preprocessing={"steps": steps})
    report("graph_vs_ridge", result=compare(baseline, graph))
    sample.run(data, "joint", "reduced_rank", auxiliary_targets=["h5"])
    sample.run(data, "mixture", "regime_mixture", params={"gate_feature": names[-1]})
    _, ranking = sample.run(data, "listnet", "listnet_linear", task="ranking")
    report("ranker_vs_ridge", result=compare(baseline, ranking, task="ranking"))
    sample.run(data, "spline", "spline")
    sample.run(data, "temporal", "causal_conv", params={"epochs": 4})
    sample.run(
        data,
        "scaled",
        "ridge",
        intervals={
            "method": "scaled",
            "scale_feature": names[3],
            "diagnostic_feature": names[3],
        },
    )
    for bins in (1, 5):
        sample.run(
            data,
            f"cqr_{bins}",
            "quantile_gradient_boosting",
            params={"n_estimators": 16, "max_depth": 2},
            intervals={
                "method": "cqr",
                "calibration_folds": 2,
                "diagnostic_feature": names[3],
                "calibration_bins": bins,
            },
        )


def risk(sample):
    features = [
        {"id": "risk.realized_variance", "params": {"window": n}, "alias": f"rv{n}"}
        for n in (1, 5, 22)
    ]
    features.extend(
        {"id": name}
        for name in (
            "risk.ewma_variance",
            "risk.downside_variance_share",
            "market.range_shock",
            "market.overnight_gap",
            "market.intraday_return",
            "market.momentum",
            "risk.realized_volatility",
            "technical.rsi",
            "breadth.return_dispersion",
            "liquidity.dollar_volume",
            "peers.excess_return",
            "risk.volatility_of_volatility",
        )
    )
    data = sample.build(
        features, {"type": "future_realized_variance", "horizon": 5}, 800
    )
    variance_id, frame = sample.run(data, "variance", "variance_log_link", long=True)
    report(
        "variance_baselines",
        top_three_share=frame.groupby("entity").target.sum().nlargest(3).sum()
        / frame.target.sum(),
        **{
            key: qlike(
                frame.target.to_numpy(), np.maximum(1e-14, frame[key].to_numpy())
            )
            for key in ("rv5", "rv22", "risk.ewma_variance")
        },
    )
    data = sample.build(features, {"type": "next_open_return", "horizon": 5}, 800)
    model_id, wide = sample.run(data, "ridge15", "ridge", long=True)
    # Restrict only feature_ids. Keep the same complete-case population.
    _, small = sample.run(
        dict(data, feature_ids=data["feature_ids"][:6]), "ridge6", "ridge", long=True
    )
    report("fifteen_vs_six", result=compare(small, wide, horizon=5))
    for blend in (0.0, 0.5):
        optimizer = {
            "ic": 0.025,
            "risk_lookback": 32,
            "sizing": "risk_aversion",
            "risk_aversion": 20.0,
        }
        if blend:
            optimizer["variance_forecast"] = {"model_id": variance_id, "blend": blend}
        transform = PredictionTransformSpec(
            method="mean_variance",
            rebalance_frequency="weekly",
            optimizer=optimizer,
            max_position_weight=0.07,
        )
        simulation = evaluate_model_portfolio(model_id, transform=transform)
        use = simulation["transform_diagnostics"].get("variance_forecast", {})
        report(
            "weekly",
            blend=blend,
            used=use.get("used"),
            fallbacks=use.get("historical_fallbacks"),
            **{
                k: simulation["metrics"][k]
                for k in (
                    "n_rebalances",
                    "annualized_volatility",
                    "max_drawdown",
                    "mean_turnover_pct",
                    "cumulative_return",
                )
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--section", choices=("all", "models", "risk"), default="all")
    options = parser.parse_args()
    sample = LocalSample(options.bars)
    with (
        TemporaryDirectory(prefix="model-replay-") as root,
        patch.dict(os.environ, {"SQT_RUNS_DIR": root}),
        patch.object(DataFactory, "get_provider", return_value=sample),
        threadpool_limits(limits=1),
    ):
        if options.section in ("models", "all"):
            models(sample)
        if options.section in ("risk", "all"):
            risk(sample)


if __name__ == "__main__":
    main()
