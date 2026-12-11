"""
A split the bars themselves show, inferred on two independent pieces of
evidence and adjusted only when asked.

Measured on a real Databento panel of 30 Nasdaq names for 2019-2025 (see the
CHANGELOG entry of 2026-12-11): the rule found all twelve splits the issuers
declared -- AAPL 4:1, NVDA 4:1 and 10:1, AMZN and GOOGL 20:1, AVGO, LRCX
10:1, ISRG, CSX, PANW 3:1, PANW 2:1, ORLY 15:1 -- on the dates the bars
moved, and declined the one split-sized move that was not a split: META's
+1404% on 2022-06-09, the day the company took a ticker an ETF had used,
with forty times the ETF's share volume.

Each class plants a move whose truth is known: a split (price down by the
ratio, every later session's volume up by it), a crash (price down, volume
level unchanged), a reverse split, a 3:2, a ticker that changed hands, a
split with too little history around it to tell, and one the caller
declared.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.modeling.dataset.builder import (
    build_dataset,
    dataset_spec_hash,
)
from standard_quant_tools.modeling.dataset.splits import (
    infer_splits,
    inferred_split_warnings,
)
from standard_quant_tools.modeling.specs import CorporateActionSpec

from .test_price_jump_screen import (  # noqa: F401 -- `serve` is a fixture
    SPLIT_DATE,
    SPLIT_ENTITY,
    _adjusted,
    _frames,
    _hand_adjusted,
    _spec,
    _unadjusted,
    serve,
)


def _status(records, entity=SPLIT_ENTITY):
    rows = [r for r in records if r["entity"] == entity]
    assert len(rows) == 1, rows
    return rows[0]


def _crash(frame: pd.DataFrame, day: str, fall: float) -> pd.DataFrame:
    """A genuine fall: every close from `day` on is `fall` lower, and the
    volume is what it was."""
    out = frame.copy()
    after = out.index >= pd.Timestamp(day)
    for column in ("Open", "High", "Low", "Close"):
        out.loc[after, column] = out.loc[after, column] * (1.0 - fall)
    return out


class TestTheRule:
    def test_a_split_is_inferred_on_its_own_date(self):
        frames = {SPLIT_ENTITY: _unadjusted(_adjusted(SPLIT_ENTITY), SPLIT_DATE, 4.0)}
        record = _status(infer_splits(frames))
        assert record["status"] == "inferred"
        assert record["ex_date"] == SPLIT_DATE
        assert record["split_ratio"] == 4.0
        assert record["volume_factor"] == pytest.approx(4.0, rel=0.5)

    def test_a_crash_of_the_same_size_is_not(self):
        """Down 75%, the size of a 4:1 split, and the shares traded per
        session where they were: a fall, not a split."""
        frames = {SPLIT_ENTITY: _crash(_adjusted(SPLIT_ENTITY), SPLIT_DATE, 0.75)}
        record = _status(infer_splits(frames))
        assert record["split_ratio"] == 4.0, "the price alone matches a 4:1"
        assert record["status"] == "volume_unconfirmed"

    def test_a_reverse_split_is_inferred(self):
        frames = {SPLIT_ENTITY: _unadjusted(_adjusted(SPLIT_ENTITY), SPLIT_DATE, 0.1)}
        record = _status(infer_splits(frames))
        assert record["status"] == "inferred"
        assert record["split_ratio"] == pytest.approx(0.1)

    def test_a_three_for_two_is_not_inferred(self):
        """A 33% fall is an ordinary bad day often enough that a volume
        coincidence would make it a split."""
        frames = {SPLIT_ENTITY: _unadjusted(_adjusted(SPLIT_ENTITY), SPLIT_DATE, 1.5)}
        record = _status(infer_splits(frames))
        assert record["status"] == "below_min_ratio"

    def test_a_ticker_changing_hands_is_named_as_another_security(self):
        """META's day: the price x15 at a 1:15 reverse split's ratio, and the
        volume x40 where a reverse split divides it."""
        frame = _adjusted(SPLIT_ENTITY)
        after = frame.index >= pd.Timestamp(SPLIT_DATE)
        frame.loc[~after, ["Open", "High", "Low", "Close"]] /= 15.0
        frame.loc[~after, "Volume"] /= 40.0
        record = _status(infer_splits({SPLIT_ENTITY: frame}))
        assert record["status"] == "another_security"
        notes = inferred_split_warnings([record], applied=False)
        assert any("TICKER CHANGING HANDS" in n for n in notes)

    def test_too_little_history_to_tell_is_said(self):
        frame = _unadjusted(_adjusted(SPLIT_ENTITY), "2022-01-10", 4.0)
        record = _status(infer_splits({SPLIT_ENTITY: frame}))
        assert record["status"] == "too_few_sessions"

    def test_a_declared_split_stands_in_its_place(self):
        frames = {SPLIT_ENTITY: _unadjusted(_adjusted(SPLIT_ENTITY), SPLIT_DATE, 4.0)}
        declared = [
            CorporateActionSpec(
                entity=SPLIT_ENTITY, ex_date="2023-08-31", split_ratio=4.0
            )
        ]
        record = _status(infer_splits(frames, declared))
        assert record["status"] == "declared"

    def test_smooth_bars_infer_nothing(self):
        assert infer_splits({"AAA": _adjusted("AAA")}) == []


class TestTheBuild:
    def test_asked_the_inferred_split_is_adjusted_like_a_declared_one(self, serve):
        frames = _frames(split=(SPLIT_ENTITY, SPLIT_DATE, 4.0))
        serve(frames)
        built = build_dataset(_spec(infer_splits=True))
        record = _status(built["corporate_actions_inferred"])
        assert record["status"] == "inferred"
        # The label that spanned the split is the hand-adjusted one now.
        panel = built["panel"]
        spanning = panel[
            (panel["entity"] == SPLIT_ENTITY)
            & (panel["date"] < pd.Timestamp(SPLIT_DATE))
            & (panel["label_end_date"] >= pd.Timestamp(SPLIT_DATE))
        ]
        assert len(spanning) and spanning["target"].abs().max() < 0.2
        assert not any(w.startswith("PRICE JUMPS") for w in built["warnings"])
        assert any(
            "inferred from the bars and adjusted" in w for w in built["warnings"]
        )

    def test_the_adjusted_bars_are_the_hand_adjusted_ones(self, serve):
        """Applied through the declared path, so an inferred split and the
        same split declared build the same panel."""
        frames = _frames(split=(SPLIT_ENTITY, SPLIT_DATE, 4.0))
        serve(frames)
        inferred = build_dataset(_spec(infer_splits=True))
        declared = build_dataset(
            _spec(
                corporate_actions=[
                    CorporateActionSpec(
                        entity=SPLIT_ENTITY, ex_date=SPLIT_DATE, split_ratio=4.0
                    )
                ]
            )
        )
        pd.testing.assert_frame_equal(inferred["panel"], declared["panel"])

    def test_not_asked_the_bars_stay_as_served_and_the_split_is_named(self, serve):
        serve(_frames(split=(SPLIT_ENTITY, SPLIT_DATE, 4.0)))
        built = build_dataset(_spec())
        assert any(w.startswith("PRICE JUMPS") for w in built["warnings"])
        assert any(
            "NOT adjusted" in w and "infer_splits=True" in w for w in built["warnings"]
        )

    def test_a_crash_is_left_in_the_bars_and_named(self, serve):
        frames = _frames(split=None)
        frames[SPLIT_ENTITY] = _crash(frames[SPLIT_ENTITY], SPLIT_DATE, 0.75)
        serve(frames)
        built = build_dataset(_spec(infer_splits=True))
        assert _status(built["corporate_actions_inferred"])["status"] == (
            "volume_unconfirmed"
        )
        assert any("NOT inferred to be splits" in w for w in built["warnings"])
        assert any(w.startswith("PRICE JUMPS") for w in built["warnings"])

    def test_a_split_in_the_benchmark_is_inferred_under_its_own_name(self, serve):
        serve(_frames(split=None, benchmark_split=(SPLIT_DATE, 4.0)))
        built = build_dataset(_spec(infer_splits=True))
        assert _status(built["corporate_actions_inferred"], "SPY")["status"] == (
            "inferred"
        )

    def test_adjusted_bars_are_not_read(self, serve):
        serve(_frames(split=None), adjusted=True)
        built = build_dataset(_spec(infer_splits=True))
        assert built["corporate_actions_inferred"] == []

    def test_the_spec_hash_is_unchanged_when_it_is_off(self):
        assert dataset_spec_hash(_spec()) == dataset_spec_hash(
            _spec(infer_splits=False)
        )
        assert dataset_spec_hash(_spec()) != dataset_spec_hash(_spec(infer_splits=True))


def test_the_unadjusted_helper_plants_what_a_feed_serves():
    """The fixture's own check: a planted split's volume level moves by the
    ratio, which is the evidence the rule reads."""
    raw = _unadjusted(_adjusted(SPLIT_ENTITY), SPLIT_DATE, 4.0)
    back = _hand_adjusted(raw, SPLIT_DATE, 4.0)
    np.testing.assert_allclose(back["Close"], _adjusted(SPLIT_ENTITY)["Close"])
