"""Exact maturities and publication clocks for implied-realized comparisons."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from standard_quant_tools.analysis.options import black_scholes_price
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.derivative_variance import (
    implied_realized_variance_panel as compare,
)


@pytest.fixture
def sample():
    # Weekend daylight saving transition leaves 95 elapsed hours.
    grid = pd.DatetimeIndex(
        ["2024-03-07 16:00", "2024-03-08 16:00", "2024-03-11 16:00"],
        tz="America/New_York",
    )
    quotes = pd.DataFrame(
        {
            "entity": ["A"],
            "quote_time": [grid[0]],
            "available_time": [grid[0]],
            "expiry_time": [grid[2]],
            "implied_volatility": [0.2],
            "bid_iv": [0.19],
            "ask_iv": [0.22],
        }
    )
    tape = pd.DataFrame(
        {
            "entity": ["A"] * len(grid),
            "observation_time": grid,
            "available_time": grid,
            "price": [100.0, 103.0, 101.0],
        }
    )
    return quotes, tape, grid


def test_units_and_duration_are_exact_across_dst(sample):
    quotes, tape, grid = sample
    original_quotes, original_tape = quotes.copy(), tape.copy()
    result = compare(quotes, tape.iloc[::-1], observation_grid=grid)
    row = result["panel"].iloc[0]
    years = 95 / (365 * 24)
    squared = np.log(103 / 100) ** 2 + np.log(101 / 103) ** 2
    assert row.status == "ok"
    assert row.year_fraction == pytest.approx(years)
    assert row.implied_variance == pytest.approx(0.04)
    assert row.implied_total_variance == pytest.approx(0.04 * years)
    assert row.bid_implied_variance == pytest.approx(0.19**2)
    assert row.ask_implied_variance == pytest.approx(0.22**2)
    assert row.bid_variance_spread == pytest.approx(0.19**2 - squared / years)
    assert row.ask_variance_spread == pytest.approx(0.22**2 - squared / years)
    assert row.realized_total_variance == pytest.approx(squared)
    assert row.realized_variance == pytest.approx(squared / years)
    assert row.variance_spread == pytest.approx(0.04 - squared / years)
    assert row.label_available_time == grid[-1]
    assert result["diagnostics"]["mean_quote_variance_spread"] == pytest.approx(
        row.variance_spread
    )
    assert_frame_equal(quotes, original_quotes)
    assert_frame_equal(tape, original_tape)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_price_quote_uses_existing_solver_for_an_interior_midpoint(sample, option_type):
    quotes, tape, grid = sample
    years = 95 / (365 * 24)
    mid = black_scholes_price(100.0, 100.0, years, 0.03, 0.27, option_type, 0.01)
    priced = quotes.drop(columns=["implied_volatility", "bid_iv", "ask_iv"]).assign(
        bid=mid - 0.01,
        ask=mid + 0.01,
        strike=100.0,
        risk_free_rate=0.03,
        dividend_yield=0.01,
        option_type=option_type,
    )
    result = compare(priced, tape, observation_grid=grid)
    row = result["panel"].iloc[0]
    assert row.implied_volatility == pytest.approx(0.27)
    assert row.bid_implied_variance < row.implied_variance < row.ask_implied_variance
    with pytest.raises(ValidationError, match="bid"):
        compare(priced.assign(bid=mid + 0.02), tape, observation_grid=grid)
    with pytest.raises(ValidationError, match="no-arbitrage"):
        compare(priced.assign(bid=120.0, ask=121.0), tape, observation_grid=grid)


@pytest.mark.parametrize(
    "i,reason", [(0, "missing_entry"), (1, "missing_interior"), (2, "missing_expiry")]
)
def test_a_gap_never_uses_another_entity_or_an_off_grid_mark(sample, i, reason):
    quotes, tape, grid = sample
    other = tape.assign(entity="B")
    extra = tape.iloc[[i]].copy()
    extra["observation_time"] -= pd.Timedelta(seconds=1)
    incomplete = pd.concat([tape.drop(index=i), other, extra])
    answer = compare(quotes, incomplete, observation_grid={"A": grid})
    row = answer["panel"].iloc[0]
    assert row.status == reason
    assert row.expected_observations == 3
    assert row.observed_observations == 2
    assert pd.isna(row.realized_variance)
    assert pd.isna(row.variance_spread)
    assert pd.isna(row.label_available_time)
    assert answer["diagnostics"]["complete_quotes"] == 0
    assert answer["diagnostics"]["mean_quote_variance_spread"] is None


@pytest.mark.parametrize(
    "kind,reason", [("quote", "quote_unavailable"), ("spot", "entry_unavailable")]
)
def test_late_entry_is_not_a_tradeable_comparison(sample, kind, reason):
    quotes, tape, grid = sample
    late = quotes if kind == "quote" else tape
    late.loc[0, "available_time"] += pd.Timedelta(microseconds=1)
    row = compare(quotes, tape, observation_grid=grid)["panel"].iloc[0]
    assert row.status == reason
    assert pd.isna(row.realized_variance)
    assert pd.isna(row.variance_spread)


def test_publication_time_controls_realized_outcome_even_after_expiry(sample):
    quotes, tape, grid = sample
    late = grid[-1] + pd.Timedelta(hours=4)
    tape.loc[1, "available_time"] = late
    at_expiry = compare(quotes, tape, observation_grid=grid, as_of=grid[-1])
    assert at_expiry["panel"].status.tolist() == ["missing_interior"]
    assert at_expiry["panel"].realized_variance.isna().all()
    assert (
        compare(quotes, tape, observation_grid=grid, as_of=late)[
            "panel"
        ].label_available_time.iloc[0]
        == late
    )
    earlier = compare(quotes, tape, observation_grid=grid, as_of=grid[0])
    assert earlier["panel"].status.tolist() == ["pending"]
    assert earlier["panel"].variance_spread.isna().all()
    assert compare(
        quotes, tape, observation_grid=grid, as_of=grid[0] - pd.Timedelta(days=1)
    )["panel"].empty


def test_contracts_share_only_the_matching_underlying_path(sample):
    quotes, tape, grid = sample
    quotes = pd.concat(
        [
            quotes.assign(contract_id="X"),
            quotes.assign(contract_id="Y", implied_volatility=0.21),
        ]
    )
    answer = compare(quotes, tape, observation_grid=grid)
    assert answer["diagnostics"]["distinct_complete_windows"] == 1
    assert answer["diagnostics"]["complete_quotes"] == 2
    assert answer["panel"].realized_variance.nunique() == 1
    assert answer["panel"].implied_variance.nunique() == 2


@pytest.mark.parametrize(
    "case",
    [
        "naive",
        "grid_order",
        "off_grid",
        "duplicate_mark",
        "duplicate_quote",
        "missing_price",
        "negative_price",
        "crossed_iv",
        "outside_iv",
        "negative_iv",
        "missing_iv_side",
        "early_quote",
        "early_mark",
        "past_expiry",
        "maturity",
    ],
)
def test_invalid_time_identity_price_or_quote_fails_closed(sample, case):
    quotes, tape, grid = sample
    if case == "naive":
        quotes["quote_time"] = quotes.quote_time.dt.tz_localize(None)
    elif case == "grid_order":
        grid = grid[::-1]
    elif case == "off_grid":
        grid = grid[:-1]
    elif case == "duplicate_mark":
        tape = pd.concat([tape, tape.iloc[:1]])
    elif case == "duplicate_quote":
        quotes = pd.concat([quotes, quotes])
    elif case == "missing_price":
        tape.loc[0, "price"] = np.nan
    elif case == "negative_price":
        tape.loc[0, "price"] = -1.0
    elif case == "crossed_iv":
        quotes.loc[0, "bid_iv"] = 0.23
    elif case == "outside_iv":
        quotes.loc[0, "implied_volatility"] = 0.18
    elif case == "negative_iv":
        quotes.loc[0, "implied_volatility"] = -0.18
    elif case == "missing_iv_side":
        quotes = quotes.drop(columns="ask_iv")
    elif case == "early_quote":
        quotes.loc[0, "available_time"] -= pd.Timedelta(seconds=1)
    elif case == "early_mark":
        tape.loc[1, "available_time"] -= pd.Timedelta(seconds=1)
    elif case == "past_expiry":
        quotes.loc[0, "expiry_time"] = grid[0]
    elif case == "maturity":
        quotes.loc[0, "expiry_time"] -= pd.Timedelta(seconds=1)
    with pytest.raises(ValidationError):
        compare(quotes, tape, observation_grid=grid)
