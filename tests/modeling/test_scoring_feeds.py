"""
A model is scored on bars from the feed it was trained on.

Databento chooses a daily feed by where the WINDOW starts: before the
summary feed's first date (2024-07-01) a venue tape answers the whole
window, after it the consolidated summary does, at about three times the
volume and with the session's own close (see the CHANGELOG entry of
2026-12-11). A model trained on a panel from 2022 learned the tape; scored
with the default 400-day lookback on a recent date it was fed the summary,
and nothing said so. Scoring now pins the training feed, and refuses when
the bars still come from another.

The provider here routes exactly as Databento does -- by the window's start,
unless a feed is pinned -- and stamps each frame with the feed that served
it, so the test exercises the pin through the real build, the async fetch
and its context included.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from standard_quant_tools.data.databento_provider import _PINNED_BAR_FEED
from standard_quant_tools.data.factory import DataFactory
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling import artifacts as _artifacts
from standard_quant_tools.modeling.dataset.builder import build_dataset
from standard_quant_tools.modeling.engine import run_experiment
from standard_quant_tools.modeling.scoring import (
    _refuse_feed_change,
    _training_bar_feed,
    score_model,
)
from standard_quant_tools.modeling.specs import (
    EstimatorSpec,
    ModelSpec,
    ValidationSpec,
)

from .conftest import make_ohlcv, mock_metadata
from .test_scoring import _dataset_spec

TAPE = "XNAS.ITCH"
SUMMARY = "EQUS.SUMMARY"
SUMMARY_START = pd.Timestamp("2024-07-01")


def _routing_provider(*, honour_pins: bool = True) -> MagicMock:
    served = []

    def fetch(symbol, start, end, interval="1d"):
        pinned = _PINNED_BAR_FEED.get() if honour_pins else None
        feed = pinned or (TAPE if pd.Timestamp(start) < SUMMARY_START else SUMMARY)
        frame = make_ohlcv(symbol, n=820)
        frame = frame[
            (frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))
        ]
        frame = frame.copy()
        frame.attrs["dataset"] = feed
        frame.attrs["provider"] = "databento"
        served.append((symbol, feed))
        return frame

    provider = MagicMock()
    provider.get_ohlcv.side_effect = fetch
    provider.get_ohlcv_async = AsyncMock(side_effect=fetch)
    provider.get_metadata.side_effect = lambda symbol, interval="1d": mock_metadata(
        symbol, interval
    )
    provider.served = served
    return provider


@pytest.fixture
def routing(monkeypatch):
    holder = {"provider": _routing_provider()}
    monkeypatch.setattr(
        DataFactory, "get_provider", lambda *a, **kw: holder["provider"]
    )
    return holder


def _trained_on_the_tape(routing) -> str:
    """Built and trained the way build_model_dataset and run_model_experiment
    do it, the feed per entity included -- that record is what scoring
    pins."""
    spec = _dataset_spec(provider="databento", start="2022-01-01", end="2023-12-31")
    built = build_dataset(spec)
    assert set(built["data_sources"].values()) == {f"databento:{TAPE}"}
    uri = _artifacts.save_artifact(built["panel"], run_id="ds_feeds", name="panel")
    from pathlib import Path

    _artifacts.save_json(Path(uri).parent, "dataset_spec", spec.model_dump())
    dataset = {
        "panel": built["panel"],
        "feature_ids": built["feature_ids"],
        "target_id": built["target_id"],
        "data_hash": built["data_hash"],
        "spec_hash": built["spec_hash"],
        "dataset_spec": spec.model_dump(),
        "data_sources": built["data_sources"],
    }
    model_spec = ModelSpec(
        task="regression",
        estimator=EstimatorSpec(type="ridge", params={"alpha": 1.0}),
        validation=ValidationSpec(train_window=150, test_window=30, embargo=5),
        random_seed=1,
    )
    return run_experiment(dataset, model_spec, dataset_id="ds_feeds")["model_id"]


class TestScoringPinsTheTrainingFeed:
    def test_a_recent_window_is_served_by_the_tape_the_model_learned(self, routing):
        model_id = _trained_on_the_tape(routing)
        routing["provider"] = _routing_provider()
        out = score_model(
            model_id, as_of="2025-01-31", universe=["AAA", "BBB"], lookback_days=150
        )
        assert out["n_entities"] == 2
        # Unpinned, a window opening in September 2024 is the summary's.
        assert {feed for _, feed in routing["provider"].served} == {TAPE}

    def test_bars_from_another_feed_are_refused_by_name(self, routing):
        """A provider that cannot hold the pin -- here, one that ignores it
        -- serves the summary, and the scores are refused rather than
        computed on volumes the model was never fitted on."""
        model_id = _trained_on_the_tape(routing)
        routing["provider"] = _routing_provider(honour_pins=False)
        with pytest.raises(ValidationError, match="different feed") as caught:
            score_model(
                model_id, as_of="2025-01-31", universe=["AAA", "BBB"], lookback_days=150
            )
        assert TAPE in str(caught.value) and SUMMARY in str(caught.value)


class TestWhatIsPinned:
    def test_one_feed_is_pinned(self):
        feeds = {"AAA": f"databento:{TAPE}", "BBB": f"databento:{TAPE}"}
        assert (
            _training_bar_feed("databento", feeds, ["AAA"], "m", "score_model") == TAPE
        )

    def test_nothing_is_pinned_for_a_provider_that_does_not_route(self):
        assert (
            _training_bar_feed("yfinance", {"AAA": "yfinance"}, ["AAA"], "m", "s")
            is None
        )

    def test_nothing_is_pinned_without_a_record(self):
        assert _training_bar_feed("databento", {}, ["AAA"], "m", "s") is None

    def test_training_bars_from_two_feeds_are_refused(self):
        feeds = {"AAA": f"databento:{TAPE}", "BBB": f"databento:{SUMMARY}"}
        with pytest.raises(ValidationError, match="more than one"):
            _training_bar_feed("databento", feeds, ["AAA", "BBB"], "m", "score_model")

    def test_only_the_scored_entities_feeds_count(self):
        """A universe that leaves out the entity from the other feed has one
        feed to pin."""
        feeds = {"AAA": f"databento:{TAPE}", "BBB": f"databento:{SUMMARY}"}
        assert _training_bar_feed("databento", feeds, ["AAA"], "m", "s") == TAPE


class TestTheRefusal:
    def test_the_same_feed_passes(self):
        _refuse_feed_change({"AAA": "databento:X"}, {"AAA": "databento:X"}, "m", "s")

    def test_an_entity_the_model_never_saw_is_not_compared(self):
        _refuse_feed_change({"AAA": "databento:X"}, {"ZZZ": "databento:Y"}, "m", "s")

    def test_another_feed_is_named(self):
        with pytest.raises(ValidationError, match="AAA: trained on databento:X"):
            _refuse_feed_change(
                {"AAA": "databento:X"}, {"AAA": "databento:Y"}, "m", "s"
            )
