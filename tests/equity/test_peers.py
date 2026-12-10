"""Peer comparison: medians, MAD z-scores and percentiles checked by hand,
group filtering, and refusals."""

import pytest

from standard_quant_tools.equity.peers import compare_peers
from standard_quant_tools.error import ValidationError

TABLE = {
    "T": {"pe": 15.0, "roe": 0.10},
    "A": {"pe": 10.0, "roe": 0.10},
    "B": {"pe": 12.0, "roe": 0.10},
    "C": {"pe": 14.0, "roe": 0.20},
    "D": {"pe": 20.0, "roe": 0.05},
    "E": {"pe": 30.0, "roe": 0.30},
}


def test_median_mad_percentile_by_hand():
    out = compare_peers(TABLE, "T", higher_is_better={"pe": False, "roe": True})
    pe = out["metrics"]["pe"]
    assert out["peers"] == ["A", "B", "C", "D", "E"]
    assert pe["peer_median"] == 14.0
    assert pe["peer_count"] == 5
    # deviations 4, 2, 0, 6, 16 -> MAD 4
    assert pe["robust_z"] == pytest.approx(1.0 / (1.4826 * 4.0), abs=1e-12)
    # 3 of the 5 others below 15 -> 3/5
    assert pe["percentile"] == pytest.approx(0.6, abs=1e-12)
    assert pe["relative"] == pytest.approx(15 / 14 - 1, abs=1e-12)
    assert pe["favorable"] is False
    assert not any("peer(s)" in w for w in out["warnings"])


def test_ties_are_averaged_and_target_at_median_is_neutral():
    roe = compare_peers(TABLE, "T", higher_is_better={"roe": True})["metrics"]["roe"]
    # values .05, .1, .1, .1(target), .2, .3: 1 below, 3 equal -> (1 + 1) / 5
    assert roe["percentile"] == pytest.approx(0.4, abs=1e-12)
    assert roe["peer_median"] == pytest.approx(0.10)
    assert roe["robust_z"] == pytest.approx(0.0, abs=1e-12)
    assert roe["favorable"] is None


def test_zero_mad_gives_no_z():
    table = {"T": {"x": 2.0}, **{f"P{i}": {"x": 1.0} for i in range(5)}}
    m = compare_peers(table, "T")["metrics"]["x"]
    assert m["robust_z"] is None
    assert m["percentile"] == 1.0


def test_groups_filter_the_peer_set_and_few_values_give_no_percentile():
    table = dict(TABLE)
    table["B"] = {"pe": None, "roe": 0.10}
    groups = {
        "T": "tech",
        "A": "tech",
        "B": "tech",
        "C": "util",
        "D": "util",
        "E": "util",
    }
    out = compare_peers(table, "T", groups=groups)
    assert out["group"] == "tech"
    assert out["peers"] == ["A", "B"]
    pe = out["metrics"]["pe"]
    assert pe["peer_count"] == 1
    assert pe["peer_median"] == 10.0
    assert pe["percentile"] is None  # only T and A
    assert out["metrics"]["roe"]["percentile"] == pytest.approx(0.5)
    assert any("only 2 peer(s)" in w for w in out["warnings"])


def test_relative_needs_both_positive():
    table = {"T": {"g": -0.1}, "A": {"g": 0.1}, "B": {"g": 0.2}, "C": {"g": 0.3}}
    m = compare_peers(table, "T")["metrics"]["g"]
    assert m["relative"] is None
    assert m["percentile"] == 0.0


def test_refusals():
    with pytest.raises(ValidationError, match="target='Z'"):
        compare_peers(TABLE, "Z")
    with pytest.raises(ValidationError, match="groups"):
        compare_peers(TABLE, "T", groups={"A": "tech"})
    with pytest.raises(ValidationError, match="not a number"):
        compare_peers({"T": {"x": "high"}, "A": {"x": 1.0}}, "T")
    with pytest.raises(ValidationError, match="empty"):
        compare_peers({}, "T")
