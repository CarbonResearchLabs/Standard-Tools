"""An option-chain handoff becomes importable point-in-time predictors."""

import json

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import handoff, resolve
from standard_quant_tools.analysis import black_scholes_price, build_option_chain
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.dataset.market_records import market_feature_records
from standard_quant_tools.modeling.dataset.point_in_time import asof_join


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    now = pd.Timestamp("2025-06-02 15:30:00", tz="UTC")
    rows = []
    for days in (20, 40, 70):
        for strike in (90, 97, 100, 102, 110):
            kind = "put" if strike < 100 else "call"
            mid = black_scholes_price(
                100, strike, days / 365, 0, 0.25, option_type=kind
            )
            rows.append(
                {
                    "underlying": "XYZ",
                    "contract_id": f"{days}-{strike}",
                    "quote_time": now,
                    "available_time": now,
                    "expiry_time": now + pd.Timedelta(days=days),
                    "strike": strike,
                    "exercise_style": "european",
                    "option_type": kind,
                    "multiplier": 100,
                    "bid": mid,
                    "ask": mid,
                }
            )
    result = build_option_chain(
        pd.DataFrame(rows),
        as_of=now,
        underlying="XYZ",
        spot=100,
        risk_free_rate=0,
        max_quote_age="30s",
    )
    ref = handoff.publish(result["panel"], "option_chain", "snapshot", "options")
    return now, {"chain_ref": ref, "run_id": "snapshot", "name": "surface"}


def test_the_runtime_publishes_a_wide_point_in_time_feature_record(snapshot):
    now, args = snapshot
    runtime = resolve("derivatives")
    result = runtime.dispatch("analyze_option_surface", args)
    json.dumps(result, allow_nan=False)
    assert "features" not in result
    assert result["surface_ref"] == "sqt://option_surface/snapshot/surface"
    assert result["n_quotes"] == 15
    assert result["n_expiries"] == 3
    assert result["tenors"][0]["atm_iv"] == pytest.approx(0.25, abs=1e-7)
    assert result["tenors"][2]["status"] == "outside_expiries"
    assert result["tenors"][2]["skew"] is None
    ref = result["surface_ref"]
    frame = handoff.resolve(ref, expect="option_surface")
    assert len(frame) == 1
    assert np.isnan(frame.at[0, "atm_iv_90d"])
    assert frame.at[0, "atm_term_slope_30d_60d"] == pytest.approx(0, abs=1e-7)
    assert frame.at[0, "skew_30d"] == pytest.approx(0, abs=1e-7)
    assert frame.at[0, "curvature_30d"] == pytest.approx(0, abs=1e-7)
    records = market_feature_records([ref], fields=["atm_iv_30d"])
    panel = pd.DataFrame(
        {"entity": ["XYZ", "XYZ"], "date": [now - pd.Timedelta(seconds=1), now]}
    )
    joined = asof_join(panel, records, fields=["atm_iv_30d"])
    assert pd.isna(joined.iloc[0].atm_iv_30d)
    assert joined.iloc[1].atm_iv_30d == pytest.approx(0.25, abs=1e-7)
    with pytest.raises(ValidationError, match="already published"):
        runtime.dispatch("analyze_option_surface", args)


def test_no_coverage_does_not_consume_the_publish_name(snapshot):
    _, args = snapshot
    runtime = resolve("derivatives")
    with pytest.raises(ValidationError, match="ATM support"):
        runtime.dispatch("analyze_option_surface", {**args, "tenors_days": [365]})
    assert runtime.dispatch("analyze_option_surface", args)["n_expiries"] == 3


def test_a_surface_is_not_a_chain(snapshot):
    _, args = snapshot
    runtime = resolve("derivatives")
    out = runtime.dispatch("analyze_option_surface", args)
    with pytest.raises(ValidationError, match="option_chain"):
        runtime.dispatch(
            "analyze_option_surface",
            {**args, "chain_ref": out["surface_ref"], "name": "another"},
        )
