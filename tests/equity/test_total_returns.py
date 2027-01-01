"""Shareholder returns, from ex-date arithmetic to a reusable handoff."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import handoff, resolve
from standard_quant_tools.data.adjustment import return_basis_of
from standard_quant_tools.equity import build_equity_total_returns
from standard_quant_tools.error import ValidationError


def _ledger():
    return [
        {
            "symbol": "ABC",
            "splits": [{"date": "2026-03-03", "ratio": 2.0}],
            "dividends": [
                {"date": "2026-03-03", "amount": 1.0},
                {"date": "2026-03-04", "amount": 1.0},
            ],
        }
    ]


def _bars(prices=(100.0, 49.0, 48.0, 52.0)):
    f = pd.DataFrame(
        {"Close": prices, "Volume": 100, "entity": "ABC"},
        index=pd.date_range("2026-03-02", periods=len(prices)),
    )
    f.attrs.update(split_adjusted=False, dividend_adjusted=False)
    return f


def test_combined_split_and_cash_preserve_holder_wealth():
    bars = _bars()
    out = build_equity_total_returns(
        bars, _ledger(), price_basis="raw", dividend_basis="ex_date"
    )
    assert out["applied_splits"] == 1 and out["applied_dividends"] == 2
    assert return_basis_of(out["returns"]) == "total_return"
    np.testing.assert_allclose(out["returns"].ABC, [np.nan, 0.0, 0.0, 52.0 / 48.0 - 1])
    assert list(bars.Close) == [100.0, 49.0, 48.0, 52.0]


def test_split_adjusted_matches_raw_without_a_second_credit():
    bars = _bars((50.0, 49.0, 48.0, 52.0))
    bars.attrs["split_adjusted"] = True
    out = build_equity_total_returns(
        bars, _ledger(), price_basis="split_adjusted", dividend_basis="split_adjusted"
    )
    assert out["applied_splits"] == 0
    np.testing.assert_allclose(out["returns"].ABC, [np.nan, 0.0, 0.0, 52.0 / 48.0 - 1])


def test_reverse_split_and_unaffected_ticker():
    bars = pd.concat(
        [_bars((10.0, 50.0, 51.0)), _bars((20.0, 21.0, 22.0)).assign(entity="XYZ")]
    )
    actions = [
        {"symbol": "XYZ"},
        {"symbol": "ABC", "splits": [{"date": "2026-03-03", "ratio": 0.2}]},
    ]
    result = build_equity_total_returns(
        bars, actions, price_basis="raw", dividend_basis="ex_date"
    )
    np.testing.assert_allclose(result["returns"].iloc[1], [0.0, 0.05])


def test_missing_day_breaks_the_path():
    out = build_equity_total_returns(
        _bars((100.0, np.nan, 48.0, 52.0)),
        _ledger(),
        price_basis="raw",
        dividend_basis="ex_date",
    )
    assert out["skipped_action_dates"] == 2
    assert out["returns"].ABC.iloc[:3].isna().all()


def test_later_events_do_not_rescale_previous_returns():
    later = build_equity_total_returns(
        _bars(), _ledger(), price_basis="raw", dividend_basis="ex_date"
    )
    early = build_equity_total_returns(
        _bars(),
        _ledger(),
        price_basis="raw",
        dividend_basis="ex_date",
        as_of="2026-03-03",
    )
    assert early["outside_action_dates"] == 1
    pd.testing.assert_frame_equal(early["returns"], later["returns"].iloc[:2])


@pytest.mark.parametrize(
    "action",
    [
        "duplicate",
        "wrong_symbol",
        "no_date",
        "missing_amount",
        "negative_split",
        "infinite",
        "off_session",
    ],
)
def test_bad_action_records_are_refused(action):
    actions = _ledger()
    ledger = actions[0]
    if action == "duplicate":
        ledger["dividends"] *= 2
    if action == "wrong_symbol":
        ledger["symbol"] = "XYZ"
    if action == "no_date":
        del ledger["splits"][0]["date"]
    if action == "missing_amount":
        ledger["dividends"][0]["amount"] = None
    if action == "negative_split":
        ledger["splits"][0]["ratio"] = -1.0
    if action == "infinite":
        ledger["dividends"][0]["amount"] = np.inf
    bars = _bars()
    if action == "off_session":
        bars = bars.drop(bars.index[1])
    with pytest.raises(ValidationError):
        build_equity_total_returns(
            bars, actions, price_basis="raw", dividend_basis="ex_date"
        )


def test_conflicting_adjustment_metadata_blocks_double_counting():
    bars = _bars()
    with pytest.raises(ValidationError, match="contradicts"):
        build_equity_total_returns(
            bars,
            _ledger(),
            price_basis="split_adjusted",
            dividend_basis="split_adjusted",
        )
    bars.attrs["dividend_adjusted"] = True
    with pytest.raises(ValidationError, match="already"):
        build_equity_total_returns(
            bars, _ledger(), price_basis="raw", dividend_basis="ex_date"
        )


def test_tool_receives_the_existing_corporate_action_response(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    ref = handoff.publish(_bars(), "price_panel", "cash", "bars")
    result = resolve("equity").dispatch(
        "build_equity_total_returns",
        {
            "price_panel_ref": ref,
            "actions": _ledger(),
            "price_basis": "raw",
            "dividend_basis": "ex_date",
            "run_id": "cash",
            "name": "returns",
        },
    )
    actual = handoff.resolve(result["returns_ref"], expect="returns_panel")
    np.testing.assert_allclose(actual.ABC, [np.nan, 0.0, 0.0, 52.0 / 48.0 - 1])
    assert return_basis_of(actual) == "total_return"


@pytest.mark.parametrize("declared", [None, "split_adjusted"])
def test_later_split_makes_adjusted_dividend_invalid_on_raw_prices(declared):
    bars = _bars((100.0, 98.0, 49.0))
    actions = [
        {
            "symbol": "ABC",
            "dividends": [{"date": "2026-03-03", "amount": 1.0}],
            "splits": [{"date": "2026-03-04", "ratio": 2.0}],
        }
    ]
    with pytest.raises(ValidationError, match="dividend_basis"):
        build_equity_total_returns(
            bars, actions, price_basis="raw", dividend_basis=declared
        )
    actions[0]["dividends"][0]["amount"] = 2.0
    corrected = build_equity_total_returns(
        bars, actions, price_basis="raw", dividend_basis="ex_date"
    )
    np.testing.assert_allclose(corrected["returns"].ABC, [np.nan, 0.0, 0.0])


def test_empty_actions_need_no_cash_basis():
    bars = _bars((100.0, 103.0))
    result = build_equity_total_returns(bars, [{"symbol": "ABC"}], price_basis="raw")
    assert result["returns"].ABC.iloc[-1] == pytest.approx(0.03)
    with pytest.raises(ValidationError, match="warnings"):
        build_equity_total_returns(
            bars, [{"symbol": "ABC", "warnings": None}], price_basis="raw"
        )
