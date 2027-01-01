"""Public helpers also used outside tool dispatch."""

import logging
from datetime import date

import pandas as pd
import pytest

from standard_quant_tools import native_build_status
from standard_quant_tools.audit.context import configure_logging
from standard_quant_tools.data.databento_provider import DatabentoProvider
from standard_quant_tools.error import ValidationError
from standard_quant_tools.validation import validate_dataframe


def test_native_status_repr_identifies_selected_backend():
    status = native_build_status()
    assert repr(status) == f"NativeBuildStatus({status.label!r}, used={status.used})"


def test_custom_handler_records_request_context(tmp_path):
    logger = logging.getLogger("standard_quant_tools")
    original = logger.level
    path = tmp_path / "requests.log"
    handler = configure_logging(logging.WARNING, path)
    try:
        logger.warning("test record")
        handler.flush()
        text = path.read_text(encoding="utf-8")
        assert "WARNING" in text and "[" in text and "test record" in text
    finally:
        logger.removeHandler(handler)
        logger.setLevel(original)
        handler.close()


def test_validation_accepts_frame_by_name_and_rejects_unusable_input():
    @validate_dataframe(required_columns=["close"])
    def last(*, prices):
        return prices["close"].iloc[-1]

    assert last(prices=pd.DataFrame({"close": [1, 2]})) == 2
    with pytest.raises(ValidationError, match="empty"):
        last(prices=pd.DataFrame(columns=["close"]))
    with pytest.raises(ValidationError, match="close"):
        last(prices=pd.DataFrame({"open": [1]}))


def test_default_coverage_queries_each_configured_feed_once(monkeypatch):
    provider = DatabentoProvider(
        client=object(), dataset="XNAS.ITCH", depth_dataset="XNAS.ITCH"
    )
    lookups = []

    def available(feed):
        lookups.append(feed)
        return date(2024, 1, 1), date(2024, 12, 31)

    monkeypatch.setattr(provider, "_available_range", available)
    result = provider.get_dataset_coverage()
    assert result["XNAS.ITCH"] == ("2024-01-01", "2024-12-31")
    assert lookups == list(result)
