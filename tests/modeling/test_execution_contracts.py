"""Point-in-time model signals, constraints and the shared execution account."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.backtest.portfolio_engine import run_portfolio_simulation
from standard_quant_tools.backtest.valuation import bounded_valuation_calendar
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import (
    MeanVarianceSpec,
    PortfolioSimSpec,
    PredictionTransformSpec,
)
from standard_quant_tools.modeling import portfolio_eval as pe
from standard_quant_tools.modeling import replay_model_sleeves
from standard_quant_tools.modeling.bridge import oos_predictions_to_signal_panel
from standard_quant_tools.modeling.prediction_contract import prediction_contract


def _bars(name="AB", n=20):
    dates = pd.bdate_range("2024-01-02", periods=n)
    return {
        t: pd.DataFrame({"Open": 100.0, "Close": 100.0, "Volume": 1000.0}, index=dates)
        for t in name
    }


def _evaluate(
    monkeypatch, predictions, prices, task="regression", portfolio=None, **kwargs
):
    monkeypatch.setattr(pe.DataFactory, "get_provider", lambda *args: object())
    monkeypatch.setattr(pe, "fetch_universe_ohlcv", lambda *args: prices)
    return pe.evaluate_predictions_portfolio(
        predictions,
        task,
        interval="1d",
        calendar=None,
        provider_name="fake",
        start="2023-01-01",
        end="2025-01-01",
        run_id="test_decisions",
        transform=PredictionTransformSpec(
            max_position_weight=1.0,
            rebalance_frequency=kwargs.pop("rebalance_frequency", "daily"),
            **kwargs,
        ),
        portfolio=portfolio,
    )


def _signals(prices, start=6, end=13):
    dates = prices["A"].index[start:end]
    return pd.DataFrame(
        {
            "entity": ["A", "B"] * len(dates),
            "date": dates.repeat(2),
            "prediction": [0.7, 0.6] * len(dates),
        }
    )


def _bridge(monkeypatch, frame, task="ranking", **kwargs):
    from standard_quant_tools.modeling import bridge

    monkeypatch.setattr(bridge._artifacts, "load_artifact", lambda uri: frame)
    return oos_predictions_to_signal_panel("frame", task=task, **kwargs)


def test_intraday_signals_and_daylight_saving_offsets_are_distinct(monkeypatch):
    times = pd.date_range(
        "2024-11-03 00:30", periods=4, freq="h", tz="America/New_York"
    )
    frame = pd.DataFrame({"entity": "A", "date": times, "prediction": [1, -1, 1, -1]})
    signal = _bridge(monkeypatch, frame, "regression")
    assert list(signal["A"]) == [t.isoformat() for t in times]
    assert list(signal["A"].values()) == [1, -1, 1, -1]
    assert pe.select_rebalance_dates(times, "bar").equals(times)
    assert pe.select_rebalance_dates(times, "daily").equals(times[:1])
    assert pe.holding_period_bars("bar", 252 * 7) == 1
    assert pe.holding_period_bars("daily", 252 * 7) == 7


def test_rank_positions_invariant_to_location_and_survival_polarity(monkeypatch):
    frame = _signals(_bars())
    frame.attrs["prediction_contract"] = prediction_contract(
        "ranking", "forward_return:1"
    )
    first = _bridge(monkeypatch, frame)
    frame["prediction"] += 30
    assert first == _bridge(monkeypatch, frame)
    assert all(v == -1 for v in first["B"].values())
    frame.attrs.clear()
    with pytest.raises(ValidationError, match="score_direction"):
        _bridge(monkeypatch, frame, "survival")
    low = _bridge(monkeypatch, frame, "survival", score_direction="lower")
    assert all(v == -1 for v in low["A"].values())


@pytest.mark.parametrize(
    "target", ["future_realized_variance:3", "future_spread:3", "fill_probability:1"]
)
def test_execution_and_risk_forecasts_cannot_be_used_as_alpha(monkeypatch, target):
    frame = _signals(_bars())
    task = "classification" if "probability" in target else "regression"
    frame.attrs["prediction_contract"] = prediction_contract(task, target)
    with pytest.raises(ValidationError, match="forecast"):
        _bridge(monkeypatch, frame, task)
    with pytest.raises(ValidationError, match="forecast"):
        _evaluate(monkeypatch, frame, {}, task)
    with pytest.raises(ValidationError, match="conflicts"):
        _evaluate(monkeypatch, frame, {}, task, target_type="forward_return")


@pytest.mark.parametrize("method", ["purged_kfold", "cpcv"])
def test_noncausal_predictions_refused_before_pricing(monkeypatch, method):
    frame = _signals(_bars())
    frame.attrs["prediction_contract"] = {"validation_method": method}
    with pytest.raises(ValidationError, match=method):
        _evaluate(monkeypatch, frame, {})


def test_probability_threshold_active_window_and_uncertainty(monkeypatch):
    prices = _bars()
    frame = _signals(prices)
    result = _evaluate(
        monkeypatch,
        frame,
        prices,
        "classification",
        method="sign",
        proba_threshold=0.65,
    )
    weights = pe._artifacts.load_artifact(result["target_weights_uri"])
    assert (weights["A"] == 0.5).all() and (weights["B"] == -0.5).all()
    active = result["transform_diagnostics"]["active_window"]
    assert active["first_fill"] == prices["A"].index[7].date().isoformat()
    assert active["last_mark"] == prices["A"].index[13].date().isoformat()
    assert active["tail_bars"] == 6
    assert active["metrics"]["cumulative_return"] == pytest.approx(
        result["metrics"]["cumulative_return"]
    )
    assert active["metrics"]["cumulative_return"] < 0
    frame["upper"] = frame.prediction + 0.1
    frame["lower"] = frame.prediction - 0.1
    equal = _evaluate(monkeypatch, frame, prices, method="uncertainty_scaled")
    assert any("common scale cancels" in msg for msg in equal["warnings"])


def test_realized_ic_observes_the_actual_exit_timestamp():
    dates = pd.bdate_range("2024-01-02", periods=5)
    cols = list("ABCD")
    scores = pd.DataFrame([[1, 2, 3, 4]], index=dates[:1], columns=cols)
    closes = pd.DataFrame(100.0, index=dates, columns=cols)
    opens = closes.copy()
    opens.iloc[2] = [98, 99, 101, 102]
    closes.iloc[1] = [102, 101, 99, 98]
    oo = pe.realized_rank_ic(
        scores, closes, 1, opens=opens, target_type="next_open_return"
    )
    oc = pe.realized_rank_ic(
        scores, closes, 1, opens=opens, target_type="next_open_to_close_return"
    )
    assert oo.iloc[0]["known_at"] == 2 and oo.iloc[0]["ic"] == pytest.approx(1)
    assert oc.iloc[0]["known_at"] == 1 and oc.iloc[0]["ic"] == pytest.approx(-1)


def test_missing_rows_mark_without_synthetic_execution_and_expire(monkeypatch):
    prices = _bars()
    dates = prices["A"].index
    prices["B"] = prices["B"].drop(dates[7])
    prices["B"].loc[dates[8] :, "Close"] = 130
    aligned, tradable = bounded_valuation_calendar(prices, 1)
    assert aligned["B"].loc[dates[7], "Close"] == 100
    assert not tradable.loc[dates[7], "B"]
    output = _evaluate(
        monkeypatch,
        _signals(prices),
        prices,
        method="sign",
        portfolio=PortfolioSimSpec(calendar_policy="bounded_carry"),
    )
    assert output["transform_diagnostics"]["blocked_orders"]["B"] == 1
    prices["B"] = prices["B"].drop(dates[8])
    with pytest.raises(ValidationError, match="max_stale_bars"):
        bounded_valuation_calendar(prices, 1)


def test_asset_fees_and_adv_limits_use_the_decision_bar():
    prices = _bars()
    dates = prices["A"].index
    prices["B"].loc[dates[1], "Volume"] = 1e9
    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=dates[:1])
    prices["A"] = prices["A"].drop(columns="Volume")
    result = run_portfolio_simulation(
        prices,
        weights,
        initial_capital=10_000,
        commission_pct=0,
        slippage_pct=0,
        fill_price="next_open",
        asset_cost_pct={"A": 0.01},
        asset_adv_participation={"B": 0.01},
        include_positions=True,
    )
    assert result["final_equity"] == pytest.approx(9950.0)
    assert result["position_weights"].iloc[1]["B"] == pytest.approx(1000 / 9950)
    assert result["rebalance_log"].iloc[0]["n_capped"] == 1


def test_lookthrough_crosses_opposing_positions_and_charges_once():
    bars = _bars()
    dates = bars["A"].index[:2]
    alpha = pd.DataFrame({"A": 1.0, "B": 0.0}, index=dates)
    budgets = pd.DataFrame({"one": 0.5, "two": 0.5}, index=dates)
    offsets = replay_model_sleeves(bars, {"one": alpha, "two": -alpha}, budgets)
    assert (offsets["netting"]["gross_reduction"] == 1).all()
    assert (offsets["rebalance_log"].turnover_pct == 0).all()
    assert offsets["final_equity"] == PortfolioSimSpec().initial_capital
    same = replay_model_sleeves(bars, {"one": alpha, "two": alpha}, budgets)
    reference = run_portfolio_simulation(
        bars,
        alpha,
        initial_capital=PortfolioSimSpec().initial_capital,
        fill_price="next_open",
    )
    pd.testing.assert_series_equal(same["equity_curve"], reference["equity_curve"])


def test_staggered_sleeves_use_only_marked_holdings_at_decision():
    prices = _bars()
    dates = prices["A"].index
    prices["A"].loc[dates[2] :, "Close"] = 150.0
    weights = {
        "one": pd.DataFrame({"A": 0.5, "B": 0.5}, index=dates[:1]),
        "two": pd.DataFrame({"A": 0.0, "B": 1.0}, index=dates[2:3]),
    }
    budgets = pd.DataFrame({"one": 0.5, "two": 0.5}, index=dates[:1])
    result = replay_model_sleeves(prices, weights, budgets)
    assert result["target_weights"].loc[dates[0], "B"] == 0.25
    assert result["target_weights"].loc[dates[2], "A"] == pytest.approx(0.3)
    prices["A"].loc[dates[3] :, "Open"] = 200.0
    altered = replay_model_sleeves(prices, weights, budgets)
    pd.testing.assert_frame_equal(result["target_weights"], altered["target_weights"])


def _optimizer_case():
    names = list("ABCD")
    dates = pd.bdate_range("2024-01-02", periods=40)
    rng = np.random.default_rng(123)
    closes = pd.DataFrame(
        100 * np.exp(rng.normal(size=(40, 4)).cumsum(axis=0) * 0.01),
        columns=names,
        index=dates,
    )
    scores = pd.DataFrame(
        [[5, 2, -3, -4], [5, 2, -3, -4]], columns=names, index=dates[25:27]
    )
    spec = {
        "method": "mean_variance",
        "gross_exposure": 1.0,
        "net_exposure": 0.0,
        "max_position_weight": 0.5,
        "optimizer": MeanVarianceSpec(risk_lookback=15, ic=0.1, sizing="risk_aversion"),
    }
    return scores.astype(float), closes, spec


def test_forced_exit_alone_can_exhaust_turnover_cap():
    scores, prices, spec = _optimizer_case()
    scores.iloc[1, 0] = np.nan
    with pytest.raises(ValidationError, match="forced exits require turnover"):
        pe.mean_variance_weights(
            scores,
            scores.index,
            prices,
            PredictionTransformSpec(**spec, max_turnover=0.01),
            linear_cost=0,
            periods_per_year=252,
            fill_price="close",
        )


def test_per_name_costs_trade_caps_groups_and_factor_constraints():
    scores, prices, spec = _optimizer_case()
    spec = PredictionTransformSpec(
        **spec,
        max_trade_weight={"A": 0.15},
        groups={"first": ["A", "B"]},
        group_max={"first": 0.3},
        factor_loadings={t: {"factor": float(t == "A")} for t in scores},
        exposure_max={"factor": 0.1},
        asset_quadratic_cost={"B": 0.02},
    )
    weights, _, _ = pe.mean_variance_weights(
        scores,
        scores.index,
        prices,
        spec,
        linear_cost=0,
        periods_per_year=252,
        fill_price="close",
        asset_cost_pct={"C": 0.09},
    )
    assert (weights.A <= 0.100001).all()
    assert (weights.A + weights.B <= 0.300001).all()
    assert (weights.C.abs() < 0.0001).all()
    assert weights.A.iloc[0] > 0


@pytest.mark.parametrize("destination", ["signal_panel", "score_panel"])
def test_prediction_contract_round_trips_and_blocks_risk_in_both_conversions(
    destination,
):
    from standard_quant_tools.agent.models import ConvertReferenceInput
    from standard_quant_tools.agent.runtimes import handoff
    from standard_quant_tools.agent.runtimes.meta.tools import convert_reference

    frame = _signals(_bars())
    contract = prediction_contract("regression", "future_realized_variance:5")
    contract["validation_method"] = "walk_forward"
    frame.attrs["prediction_contract"] = contract
    ref = handoff.publish(
        frame, "predictions", "riskcontract", f"risk_{destination}", overwrite=True
    )
    resolved = handoff.resolve(ref, expect="predictions")
    assert resolved.attrs["prediction_contract"] == contract
    with pytest.raises(ValidationError, match="risk forecast"):
        convert_reference(
            ConvertReferenceInput(
                ref=ref,
                to_kind=destination,
                task="regression",
                run_id="riskcontract",
                name="result",
            )
        )


def test_intraday_signal_handoff_uses_requested_interval_and_all_bars(monkeypatch):
    from standard_quant_tools.agent.models import (
        ConvertReferenceInput,
        SignalPanelBacktestInput,
    )
    from standard_quant_tools.agent.runtimes import handoff
    from standard_quant_tools.agent.runtimes.backtest import tools
    from standard_quant_tools.agent.runtimes.meta.tools import convert_reference

    dates = pd.date_range(
        "2024-11-03 00:30", periods=6, freq="h", tz="America/New_York"
    )
    frame = pd.DataFrame(
        {"entity": "A", "date": dates, "prediction": [1, -1, 1, -1, 1, -1]}
    )
    frame.attrs["prediction_contract"] = prediction_contract(
        "regression", "forward_return:1"
    )
    ref = handoff.publish(
        frame, "predictions", "testintraday", "hourly", overwrite=True
    )
    converted = convert_reference(
        ConvertReferenceInput(
            ref=ref,
            to_kind="signal_panel",
            task="regression",
            run_id="testintraday",
            name="hourly_signal",
        )
    )
    signals = handoff.resolve(converted.ref, expect="signal_panel")
    assert len(signals["A"]) == 6

    def _fetch(tickers, start, end, interval):
        assert interval == "1h"
        return {
            "A": pd.DataFrame(
                {"Close": [100, 101, 100, 101, 100, 101], "Open": 100.0}, index=dates
            )
        }

    monkeypatch.setattr(tools, "fetch_ohlcv_panel_sync", _fetch)
    result = tools.run_signal_panel_backtest(
        SignalPanelBacktestInput(
            signal_panel_ref=converted.ref,
            tickers=["A"],
            start_date="2024-11-03",
            end_date="2024-11-04",
            interval="1h",
            periods_per_year=252 * 7,
            fill_price="next_open",
            slippage_pct=0,
            commission_pct=0,
        )
    )
    assert len(result.per_ticker["A"].equity_curve) == len(dates)
    assert result.per_ticker["A"].num_trades > 1


def test_allocation_runtime_replays_weight_and_price_references():
    from standard_quant_tools.agent.runtimes import handoff, resolve

    prices = _bars()
    dates = prices["A"].index[:2]

    def publish(frame, kind, name):
        return handoff.publish(frame, kind, "replaytest", name, overwrite=True)

    panel = pd.concat(
        [bars.assign(entity=t) for t, bars in prices.items()]
    ).sort_index()
    positions = pd.DataFrame({"A": 0.75, "B": 0.25}, index=dates)
    budgets = pd.DataFrame({"left": 0.5, "right": 0.5}, index=dates)
    refs = {
        "sleeve_weights_refs": {
            "left": publish(positions, "weight_panel", "long"),
            "right": publish(-positions, "weight_panel", "short"),
        },
        "allocations_ref": publish(budgets, "weight_panel", "allocations"),
        "price_panel_ref": publish(panel, "price_panel", "prices"),
        "run_id": "testbook",
    }
    result = resolve("allocation").dispatch("replay_model_sleeves", refs)
    assert result["cumulative_return"] == 0
    assert result["mean_gross_reduction"] == 1
    netted = handoff.resolve(result["netting_ref"], expect="analytic_frame")
    assert (netted["gross_after_netting"] == 0).all()
    curve = handoff.resolve(result["equity_curve_ref"], expect="equity_curve")
    assert len(curve) == len(prices["A"])
    holdings = handoff.resolve(result["position_weights_ref"], expect="weight_panel")
    assert not any(holdings["A"].values())

    invalid = {**refs, "price_panel_ref": refs["allocations_ref"]}
    with pytest.raises(ValidationError, match="price_panel"):
        resolve("allocation").dispatch("replay_model_sleeves", invalid)


def _membership_change(entity, when, member=True, announced=None):
    return {
        "entity": entity,
        "effective_time": when,
        "available_time": announced or when,
        "member": member,
    }


def test_score_cannot_reuse_a_prior_membership_episode(monkeypatch):
    from standard_quant_tools.modeling.scoring import score_model

    from .conftest import make_ohlcv, make_provider_mock
    from .test_scoring import _dataset_spec, _train_a_model_with_spec

    n = 450
    provider = make_provider_mock(lambda symbol: make_ohlcv(symbol, n))
    monkeypatch.setattr(pe.DataFactory, "get_provider", lambda *a, **kw: provider)
    model = _train_a_model_with_spec(
        _dataset_spec(
            universe=["AAA", "BBB"],
            pit_date_stamps="same_day",
            membership=[
                _membership_change("AAA", "2021-12-01"),
                _membership_change("BBB", "2021-12-01"),
                _membership_change("AAA", "2023-12-12", False, "2023-12-20T15:00:00Z"),
                _membership_change("AAA", "2023-12-22"),
            ],
        )
    )
    n = 500
    before = score_model(model, "2023-12-20T14:59:00+00:00", ["AAA", "BBB"])
    assert before["n_entities"] == 2
    after = score_model(model, "2023-12-20T15:00:00+00:00", ["AAA", "BBB"])
    assert after["missing_entities"] == ["AAA"]
    assert any("membership" in message for message in after["warnings"])
    with pytest.raises(ValidationError, match="current membership periods"):
        score_model(model, "2023-12-23", ["AAA"])
    n = 545
    assert score_model(model, "2024-02-05", ["AAA"])["n_entities"] == 1


def test_membership_decision_on_nanosecond_grid_respects_publication_boundary():
    from standard_quant_tools.modeling.dataset.membership import membership_periods

    from .test_decision_time import _spec

    spec = _spec(
        pit_date_stamps="same_day",
        membership=[
            _membership_change("AAA", "2023-01-01"),
            _membership_change(
                "AAA", "2023-01-02", False, "2023-01-02T15:00:00.000350Z"
            ),
        ],
    )
    dates = pd.date_range("2023-01-02T15:00:00.000349999Z", periods=3, freq="ns")
    assert membership_periods(dates, spec)["AAA"].tolist() == [1, 0, 0]


def test_turnover_excludes_departed_names_and_counts_actual_positions():
    scores = pd.DataFrame(
        [[1.0, -1.0, -1.0], [np.nan, 1.0, -1.0]],
        columns=list("ABC"),
        index=pd.bdate_range("2023", periods=2),
    )

    def run(cap):
        spec = PredictionTransformSpec(
            method="sign", max_position_weight=0.5, max_turnover=cap
        )
        return pe.transform_predictions_to_weights(scores, spec)

    with pytest.raises(ValidationError, match="forced exits require turnover"):
        run(0.2)
    weights, diag = run(0.6)
    assert weights.loc[scores.index[1], "A"] == 0
    assert weights.diff().iloc[-1].abs().sum() == pytest.approx(0.6)
    assert diag["mean_n_long"] == pytest.approx(0.5)
    assert diag["mean_n_short"] == pytest.approx(2)
    scores.iloc[1] = 0.0
    weights, diag = run(0.2)
    assert diag["n_dates_with_no_position"] == 0
    assert diag["mean_n_long"] == 1
    assert weights.iloc[1].abs().sum() == pytest.approx(0.8)


@pytest.mark.parametrize("optimizer", [False, True])
def test_registered_membership_exit_between_scheduled_weights_survives_replay(
    monkeypatch, optimizer
):
    from types import SimpleNamespace

    from .test_decision_time import _spec

    raw, closes, mv = _optimizer_case()
    dates = closes.index
    decision = dates[25]
    exit_date = dates[27]
    second = dates[29]
    final_exit = dates[33]
    prices = {
        name: pd.DataFrame({"Open": closes[name], "Close": closes[name], "Volume": 1e6})
        for name in closes
    }
    changes = [_membership_change(t, "2023-12-01") for t in closes]
    changes.append(
        _membership_change("A", dates[26].isoformat(), False, exit_date.isoformat())
    )
    changes.extend(_membership_change(t, final_exit.isoformat(), False) for t in "BCD")
    dataset = _spec(
        universe=list(closes),
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        membership=changes,
        pit_date_stamps="same_day",
    )
    # No predictions on either exit. The second removal is after the
    # final forecast, when there are no eligible entities left.
    frame = pd.DataFrame(
        [
            (date, name, value)
            for date in dates[25:32]
            if date != exit_date
            for name, value in raw.iloc[0].items()
            if name != "A" or date < exit_date
        ],
        columns=["date", "entity", "prediction"],
    )
    uri = pe._artifacts.save_artifact(frame, run_id="member_test", name="oos")
    manifest = SimpleNamespace(
        task="regression",
        target_id="forward_return:1",
        validation_method="walk_forward",
        validation_report={"target_horizon": 1},
        dataset_warnings=[],
        oos_predictions_uri=uri,
        content_hashes={},
        dataset_id="members",
        dataset_spec_hash="test",
        estimator_type="ridge",
    )
    monkeypatch.setattr(pe, "load_manifest", lambda model_id: manifest)
    monkeypatch.setattr(pe, "load_dataset_spec", lambda model_id: dataset.model_dump())
    monkeypatch.setattr(pe, "resolve_model_artifact", lambda model_id, name: name)
    monkeypatch.setattr(pe.DataFactory, "get_provider", lambda *args: object())
    monkeypatch.setattr(pe, "fetch_universe_ohlcv", lambda *args: prices)
    options = mv if optimizer else {"method": "sign", "max_position_weight": 0.5}
    transform = PredictionTransformSpec(**options, rebalance_frequency="weekly")
    portfolio = PortfolioSimSpec(
        fill_price="next_open", commission_pct=0, slippage_pct=0
    )
    result = pe.evaluate_model_portfolio("member_test", transform, portfolio)
    weights = pe._artifacts.load_artifact(result["target_weights_uri"])
    assert weights.index.tolist() == [decision, exit_date, second, final_exit]
    assert weights.loc[decision, "A"] > 0
    assert weights.loc[exit_date, "A"] == 0
    pd.testing.assert_series_equal(
        weights.loc[decision, list("BCD")],
        weights.loc[exit_date, list("BCD")],
        check_names=False,
    )
    assert weights.loc[final_exit].abs().sum() == 0
    assert result["transform_diagnostics"]["membership_exit_dates"] == [
        str(exit_date.date()),
        str(final_exit.date()),
    ]
    replay = replay_model_sleeves(
        prices,
        {"one": weights},
        pd.DataFrame({"one": [1.0]}, index=[decision]),
        portfolio=portfolio,
    )
    assert replay["position_weights"].loc[exit_date, "A"] > 0
    assert replay["position_weights"].loc[dates[28], "A"] == 0
    assert replay["position_weights"].loc[dates[34]].abs().sum() == 0
    pd.testing.assert_series_equal(
        replay["equity_curve"],
        pe._artifacts.load_artifact(result["equity_curve_uri"]).squeeze(axis=1),
        check_freq=False,
        check_names=False,
        rtol=1e-12,
        atol=1e-10,
    )


def test_schedule_uses_first_forecast_that_has_a_market_bar(monkeypatch):
    prices = _bars()
    dates = prices["A"].index
    frame = _signals(prices, 0, 10)
    prices["B"] = prices["B"].drop(dates[0])
    result = _evaluate(
        monkeypatch, frame, prices, method="sign", rebalance_frequency="weekly"
    )
    weights = pe._artifacts.load_artifact(result["target_weights_uri"])
    assert weights.index[0] == dates[1]


@pytest.mark.parametrize(
    "recorded,match",
    [
        ({"role": "risk"}, "risk forecast"),
        ({"role": "execution"}, "execution forecast"),
        (
            {
                "target_id": "forward_return:5",
                "target_type": "future_realized_variance",
            },
            "conflicts",
        ),
        ({"target_id": "forward_return:5", "horizon": 2}, "horizon"),
    ],
)
def test_partial_or_contradictory_contract_cannot_authorize_a_trade(
    monkeypatch, recorded, match
):
    frame = _signals(_bars())
    frame.attrs["prediction_contract"] = recorded
    with pytest.raises(ValidationError, match=match):
        _bridge(monkeypatch, frame, task="regression")


@pytest.mark.parametrize(
    "panel,weights,message",
    [
        ({"A": {"2024-02-01": 2.0}}, None, "requires every value"),
        ({"B": {"2024-02-01": 1.0}}, None, "missing entries"),
        ({"A": {"2024-02-01": 1.0}}, {"A": 0.5}, "must sum to"),
    ],
)
def test_referenced_signal_panel_must_pass_inline_validation_before_fetch(
    monkeypatch, panel, weights, message
):
    from standard_quant_tools.agent.models import SignalPanelBacktestInput
    from standard_quant_tools.agent.runtimes import handoff
    from standard_quant_tools.agent.runtimes.backtest import tools

    ref = handoff.publish(
        panel, "signal_panel", "testrevalidate", "signals", overwrite=True
    )
    monkeypatch.setattr(
        tools,
        "fetch_ohlcv_panel_sync",
        lambda *args, **options: pytest.fail("fetched prices"),
    )
    request = SignalPanelBacktestInput(
        tickers=["A"],
        start_date="2024-02-01",
        end_date="2024-02-03",
        signal_panel_ref=ref,
        weights=weights,
        signal_type="direction",
    )
    with pytest.raises(ValueError, match=message):
        tools.run_signal_panel_backtest(request)
