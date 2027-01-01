"""Decision-time chain selection, filtering and batch pricing."""

import math

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.analysis import options_batch
from standard_quant_tools.analysis.derivatives import option_greeks
from standard_quant_tools.analysis.option_chain import build_option_chain
from standard_quant_tools.analysis.options import (
    black_scholes_price,
    implied_volatility,
)
from standard_quant_tools.error import ValidationError

DECISION = "2025-02-03T15:00:00Z"
EVENT = "2025-02-03T14:59:58Z"
RECEIPT = "2025-02-03T14:59:59Z"
EXPIRY = "2025-04-18T16:00:00-04:00"


def _row(key="001", **overrides):
    return {
        "contract_id": key,
        "underlying": "XYZ",
        "strike": 100.0,
        "option_type": "call",
        "exercise_style": "european",
        "multiplier": 100,
        "expiry_time": EXPIRY,
        "quote_time": EVENT,
        "available_time": RECEIPT,
        "bid": 3.6,
        "ask": 3.8,
        **overrides,
    }


def _build(rows, **kwargs):
    options = dict(
        as_of=DECISION,
        max_quote_age="30s",
        spot=100,
        underlying="XYZ",
        risk_free_rate=0.025,
        dividend_yield=0.01,
    )
    return build_option_chain(pd.DataFrame(rows), **{**options, **kwargs})


def _quotes(*rows):
    return pd.DataFrame(rows)[
        ["contract_id", "bid", "ask", "quote_time", "available_time"]
    ]


def _terms(key, timestamp, **fields):
    row = _row(key, available_time=timestamp, **fields)
    return {k: v for k, v in row.items() if k not in {"quote_time", "bid", "ask"}}


def test_same_price_units_and_greeks_as_scalar_solvers_on_calls_and_puts():
    quotes = []
    for i, kind in enumerate(("call", "put")):
        expiry = pd.Timestamp(EXPIRY) + pd.Timedelta(days=28 * i)
        years = (expiry - pd.Timestamp(DECISION)).total_seconds() / (365 * 86400)
        strike = 104.0 - i * 7.0
        price = black_scholes_price(100, strike, years, 0.025, 0.3, kind, 0.01)
        quotes.append(
            _row(
                str(i),
                option_type=kind,
                expiry_time=expiry,
                strike=strike,
                bid=price - 0.01,
                ask=price + 0.01,
                multiplier=1000,
            )
        )
    result = _build(quotes)
    assert result["diagnostics"]["usable_expiries"] == 2
    for row in result["panel"].itertuples(index=False):
        assert row.status == "ok"
        assert row.is_call == (row.option_type == "call")
        assert row.mid_iv == pytest.approx(0.3, abs=1e-7)
        assert row.bid_iv < row.mid_iv < row.ask_iv
        assert row.forward == pytest.approx(100 * math.exp(0.015 * row.time_to_expiry))
        assert row.log_moneyness == pytest.approx(math.log(row.strike / row.forward))
        assert row.as_of == pd.Timestamp(DECISION)
        assert row.quote_age_seconds == 2.0
        for side in ("bid", "mid", "ask"):
            solved = implied_volatility(
                getattr(row, side),
                100,
                row.strike,
                row.time_to_expiry,
                0.025,
                row.option_type,
                0.01,
            )
            assert getattr(row, side + "_iv") == solved["implied_volatility"]
        greek = option_greeks(
            spot=100,
            strike=row.strike,
            time_to_expiry=row.time_to_expiry,
            volatility=row.mid_iv,
            risk_free_rate=0.025,
            option_type=row.option_type,
            dividend_yield=0.01,
        )
        for field in ("delta", "gamma", "theta", "vega"):
            assert getattr(row, field) == pytest.approx(greek[field])


def test_single_batch_for_three_sides_and_one_greek_call(monkeypatch):
    from unittest.mock import patch

    rows = [_row(str(i), strike=95 + i / 10) for i in range(100)]
    rows.append(_row("bad", bid=5.0))
    with (
        patch.object(
            options_batch,
            "implied_volatility_batch",
            wraps=options_batch.implied_volatility_batch,
        ) as invert,
        patch.object(
            options_batch,
            "black_scholes_greeks_batch",
            wraps=options_batch.black_scholes_greeks_batch,
        ) as greek,
    ):
        native = _build(rows)
    assert invert.call_count == greek.call_count == 1
    assert invert.call_args.args[0].shape == (3, 100)
    monkeypatch.setattr(options_batch, "HAS_CPP", False)
    fallback = _build(rows)
    pd.testing.assert_frame_equal(native["panel"], fallback["panel"], check_exact=True)


def test_only_visible_rows_affect_results_and_no_old_quote_is_resurrected():
    first = _row("a", quote_time="2025-02-03T14:59:55Z", available_time=DECISION)
    bad = _row("a", bid=6.0)
    future = _row("a", strike=110, available_time="2025-02-03T15:00:00.000000001Z")
    good = _row("b", available_time=DECISION)
    rows = [first, bad, good]
    before = _build(rows)
    after = _build([future, good, first, bad])
    pd.testing.assert_frame_equal(before["panel"], after["panel"])
    assert before["diagnostics"] == after["diagnostics"]
    assert before["panel"]["status"].tolist() == ["crossed", "ok"]
    assert after["diagnostics"]["available_quotes"] == 3
    assert after["panel"].loc[0, "bid"] == 6


def test_quote_corrections_follow_publication_clock_and_are_order_independent():
    latest = _row(bid=3.7, available_time=DECISION)
    result = _build([latest, _row()])
    assert result["panel"].loc[0, "bid"] == 3.7
    with pytest.raises(ValidationError, match="Ambiguous quotes"):
        _build([_row(), _row(ask=3.9)])


def test_announcement_of_new_terms_does_not_relabel_an_old_quote():
    quotes = _quotes(_row("a"), _row("b"), _row("c"))
    available = "2025-01-01T00:00:00Z"
    future = "2025-02-03T15:00:01Z"
    definitions = pd.DataFrame(
        [
            _terms("a", available),
            _terms("a", future, strike=80),
            _terms("b", available),
            _terms("b", RECEIPT, strike=85),
            _terms("c", future),
        ]
    )
    panel = _build(quotes, definitions=definitions)["panel"].set_index("contract_id")
    assert panel.loc["a", "status"] == "ok"
    assert panel.loc["a", "strike"] == 100
    assert panel.loc["b", "status"] == "terms_after_quote"
    assert panel.loc["c", "status"] == "missing_definition"
    assert pd.isna(panel.loc["c", "strike"])
    assert pd.isna(panel.loc["c", "is_call"])
    assert panel.loc[["b", "c"], "mid_iv"].isna().all()


def test_expired_or_unpublished_definitions_cannot_create_a_valid_chain():
    with pytest.raises(ValidationError, match="missing_definition"):
        _build(
            _quotes(_row()),
            definitions=pd.DataFrame([_terms("001", "2025-05-01T12:00Z")]),
        )
    with pytest.raises(ValidationError, match="Ambiguous definitions"):
        _build(_quotes(_row()), definitions=pd.DataFrame([_terms("001", EVENT)] * 2))
    with pytest.raises(ValidationError, match="either quotes or definitions"):
        _build([_row()], definitions=pd.DataFrame([_terms("001", EVENT)]))


def test_exercise_style_is_an_explicit_choice():
    rows = [_row("e"), _row("a", exercise_style="American")]
    normal = _build(rows)
    assert normal["diagnostics"]["status_counts"] == {
        "ok": 1,
        "american_requires_opt_in": 1,
    }
    assert pd.isna(normal["panel"].loc[0, "mid_iv"])
    opted = _build(rows, approximate_american=True, min_contracts=2)
    assert opted["panel"]["european_approximation"].tolist() == [True, False]
    assert opted["diagnostics"]["american_approximations"] == 1
    assert any("early exercise" in w.lower() for w in opted["warnings"])


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"bid": 0}, "invalid_quote"),
        ({"bid": np.nan}, "invalid_quote"),
        ({"bid": True}, "invalid_quote"),
        ({"ask": np.inf}, "invalid_quote"),
        ({"ask": "bad"}, "invalid_quote"),
        ({"bid": 3.9}, "crossed"),
        ({"ask": 4.2}, "wide_spread"),
        ({"strike": 0}, "invalid_terms"),
        ({"strike": np.inf}, "invalid_terms"),
        ({"multiplier": -1}, "invalid_terms"),
        ({"exercise_style": "other"}, "invalid_terms"),
        ({"option_type": "other"}, "invalid_terms"),
        ({"expiry_time": DECISION}, "expired"),
        ({"quote_time": "2025-02-03T14:59:29.999999999Z"}, "stale"),
        ({"bid": 150, "ask": 151}, "iv_unavailable"),
    ],
)
def test_bad_quotes_remain_visible_with_a_reason(change, expected):
    panel = _build([_row(), _row("002", **change)], max_relative_spread=0.1)["panel"]
    assert panel["status"].tolist() == ["ok", expected]
    assert pd.isna(panel.loc[1, "delta"])
    if expected == "iv_unavailable":
        assert panel.loc[1, "mid_iv_reason"] == "above_upper_bound"


def test_complex_cells_in_mixed_object_columns_do_not_pass_as_real_prices():
    quotes = pd.DataFrame([_row("bad"), _row("good"), _row("terms")])
    quotes["bid"] = pd.Series([1 + 9j, 3.6, "3.6"], dtype=object)
    quotes["strike"] = pd.Series([100, "100", np.complex64(100 + 1j)], dtype=object)
    panel = _build(quotes)["panel"]
    assert panel["status"].tolist() == ["invalid_quote", "ok", "invalid_terms"]
    assert pd.isna(panel.loc[0, "bid"]) and pd.isna(panel.loc[2, "strike"])
    assert panel.loc[1, "bid"] == 3.6 and panel.loc[1, "strike"] == 100.0


def test_freshness_is_inclusive_and_measured_from_event_time():
    rows = [_row(quote_time="2025-02-03T14:58:00Z", available_time=DECISION)]
    assert _build(rows, max_quote_age="2min")["diagnostics"]["usable_contracts"] == 1
    with pytest.raises(ValidationError, match="stale"):
        _build(rows, max_quote_age="119s")


def test_lower_bound_volatility_ceiling_is_excluded_from_smiles_and_greeks():
    rows = [_row(), _row("deep", strike=70, bid=30, ask=30)]
    panel = _build(rows, risk_free_rate=0, dividend_yield=0)["panel"]
    assert panel.loc[1, "status"] == "iv_unavailable"
    assert panel.loc[1, "mid_iv_reason"] == "at_lower_bound"
    assert panel.loc[1, ["mid_iv", "delta", "gamma"]].isna().all()


def test_categorical_ids_are_sorted_by_value_and_keep_leading_zeros():
    frame = pd.DataFrame([_row("1"), _row("001")])
    frame["contract_id"] = pd.Categorical(frame.contract_id, categories=["1", "001"])
    assert _build(frame)["panel"].contract_id.tolist() == ["001", "1"]


def test_ambiguous_contract_identity_is_refused():
    with pytest.raises(ValidationError, match="Inconsistent embedded terms"):
        _build([_row(), _row(strike=105, available_time=DECISION)])
    with pytest.raises(ValidationError, match="underlying"):
        _build([_row(), _row("002", underlying="OTHER")])
    with pytest.raises(ValidationError, match="contract_id"):
        _build([_row(123)])


@pytest.mark.parametrize("field", ["available_time", "quote_time", "expiry_time"])
def test_tape_requires_explicit_zones(field):
    with pytest.raises(ValidationError, match="timezone-aware"):
        _build([_row(**{field: "2025-02-03 15:00:00"})])


def test_invalid_clocks_and_insufficient_coverage_are_refused():
    with pytest.raises(ValidationError, match="cannot precede"):
        _build([_row(quote_time=DECISION)])
    with pytest.raises(ValidationError, match="No quotes were available"):
        _build([_row()], as_of="2025-02-01T12:00:00Z")
    with pytest.raises(ValidationError, match="min_contracts=2"):
        _build([_row()], min_contracts=2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_quote_age", "2"),
        ("max_quote_age", "0s"),
        ("as_of", "2025-02-03"),
        ("underlying", " "),
        ("spot", 0),
        ("spot", np.inf),
        ("risk_free_rate", np.nan),
        ("dividend_yield", True),
        ("min_contracts", True),
        ("min_contracts", -1),
        ("max_relative_spread", -1),
        ("approximate_american", "true"),
    ],
)
def test_invalid_settings_are_named(field, value):
    with pytest.raises(ValidationError, match=field):
        _build([_row()], **{field: value})


def test_exact_ties_follow_explicit_feed_sequence_only():
    rows = [
        _row(quote_sequence=5),
        _row(quote_sequence=7, ask=3.9),
        _row(quote_sequence=999, quote_time="2025-02-03T14:59:57Z", ask=5.1),
        _row(quote_sequence=1, available_time=DECISION, ask=4.0),
    ]
    assert _build(rows[:-1])["panel"].iloc[0].ask == 3.9
    assert _build(rows)["panel"].iloc[0].ask == 4.0
    pd.testing.assert_frame_equal(_build(rows)["panel"], _build(rows[::-1])["panel"])
    with pytest.raises(ValidationError, match="Ambiguous quotes"):
        _build([_row(quote_sequence=1), _row(quote_sequence=1, ask=3.9)])


@pytest.mark.parametrize("sequence", [-1, True, 0.3, "5", None])
def test_sequence_must_be_a_nonnegative_integer(sequence):
    with pytest.raises(ValidationError, match="quote_sequence"):
        _build([_row(quote_sequence=sequence)])


def test_vendor_missing_multiplier_cannot_become_a_position_size():
    result = _build([_row(), _row("002", multiplier=2**31 - 1)])
    assert list(result["panel"].status) == ["ok", "invalid_terms"]


@pytest.mark.parametrize("dtype", ["Int64", "uint64"])
def test_global_sequence_proof_keeps_tie_and_replay_checks(dtype):
    tape = pd.DataFrame([_row(), _row(ask=4.0), _row("002")])
    tape["quote_sequence"] = pd.Series([1, 2, 3], dtype=dtype)
    expected = _build(tape)["panel"]
    assert expected.iloc[0].ask == 4.0
    pd.testing.assert_frame_equal(_build(tape.iloc[::-1])["panel"], expected)
    # A repeated sequence is legal on a different key.
    tape.loc[2, "quote_sequence"] = 1
    expected.loc[1, "quote_sequence"] = 1
    pd.testing.assert_frame_equal(_build(tape)["panel"], expected)
    with pytest.raises(ValidationError, match="Ambiguous quotes"):
        _build(pd.concat([tape, tape.iloc[[0]]], ignore_index=True))


def test_dictionary_ids_and_unrelated_definition_revisions():
    tape = _quotes(_row("001"), _row("1"))
    defs = pd.DataFrame(
        [
            _terms("1", EVENT),
            _terms("other", EVENT),
            _terms("other", EVENT),
            _terms("001", EVENT),
        ]
    )
    tape["contract_id"] = tape.contract_id.astype("string")
    defs["contract_id"] = defs.contract_id.astype("category")
    result = _build(tape, definitions=defs)["panel"]
    assert result.contract_id.tolist() == ["001", "1"]
    with pytest.raises(ValidationError, match="Ambiguous definitions"):
        _build(tape, definitions=pd.concat([defs, defs.iloc[[0]]], ignore_index=True))
