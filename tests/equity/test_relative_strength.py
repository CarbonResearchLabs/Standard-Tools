"""Relative strength: planted leader, hand-computed excess and group values,
percentile scores, no lookahead, invariances and refusals."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.equity.relative_strength import relative_strength
from standard_quant_tools.error import ValidationError

ROWS = 300
WINDOWS = (63, 126, 252)


def _panel(seed, names, rows=ROWS, sigma=0.01, market=True):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        rng.normal(0.0, sigma, size=(rows, len(names))),
        index=pd.bdate_range("2021-01-01", periods=rows),
        columns=names,
    )
    if market:
        frame["MKT"] = rng.normal(0.0003, 0.01, size=rows)
    return frame


def _compound(values):
    return np.prod(1.0 + values) - 1.0


def test_planted_outperformer_ranks_first_with_a_full_score():
    returns = _panel(1, [f"N{i}" for i in range(8)] + ["LEAD"])
    returns["LEAD"] += 0.004
    out = relative_strength(returns, benchmark="MKT")
    top = out["latest"][0]
    assert top["ticker"] == "LEAD"
    assert top["rank"] == 1
    assert top["score"] == 1.0
    assert [row["rank"] for row in out["latest"]] == list(range(1, 10))
    assert out["benchmark"] == "MKT"
    assert "MKT" not in out["score"].columns


def test_excess_equals_hand_compounded_difference():
    returns = _panel(2, ["X", "Y", "Z"])
    out = relative_strength(returns, benchmark="MKT")
    for w in WINDOWS:
        expected = _compound(returns["X"].to_numpy()[-w:]) - _compound(
            returns["MKT"].to_numpy()[-w:]
        )
        assert out["excess"][w].iloc[-1]["X"] == pytest.approx(expected, rel=1e-12)
        row = next(r for r in out["latest"] if r["ticker"] == "X")
        assert row[f"excess_{w}"] == pytest.approx(expected, rel=1e-12)
        # Mid-history too: the window ending 40 rows back.
        t = ROWS - 41
        mid = _compound(returns["Y"].to_numpy()[t - w + 1 : t + 1]) - _compound(
            returns["MKT"].to_numpy()[t - w + 1 : t + 1]
        )
        assert out["excess"][w].iloc[t]["Y"] == pytest.approx(mid, rel=1e-12)


def test_equal_weight_benchmark_is_the_mean_of_all_columns():
    returns = _panel(3, ["X", "Y", "Z"], market=False)
    out = relative_strength(returns, windows=[20])
    market = returns.mean(axis=1).to_numpy()[-20:]
    expected = _compound(returns["Z"].to_numpy()[-20:]) - _compound(market)
    assert out["excess"][20].iloc[-1]["Z"] == pytest.approx(expected, rel=1e-12)
    assert out["benchmark"] == "equal_weight"
    assert any("equal-weighted" in w for w in out["warnings"])


def test_score_is_the_mean_of_percentile_ranks_with_ties_averaged():
    returns = _panel(4, ["A", "B", "C"], market=False)
    returns["D"] = returns["A"]  # identical to A: tied on every window
    out = relative_strength(returns, windows=[10, 20])
    last = out["score"].iloc[-1]
    assert last["A"] == last["D"]
    expected = 0.0
    for w in (10, 20):
        ranks = out["excess"][w].iloc[-1].rank(method="average")
        expected += (ranks["B"] - 1.0) / 3.0
    assert last["B"] == pytest.approx(expected / 2.0, rel=1e-12)
    assert out["score"].min().min() >= 0.0
    assert out["score"].max().max() <= 1.0


def test_score_is_nan_until_the_longest_window_is_full():
    out = relative_strength(_panel(5, ["X", "Y"]), benchmark="MKT")
    assert out["score"].iloc[:251].isna().all().all()
    assert out["score"].iloc[251:].notna().all().all()
    assert out["excess"][63].iloc[62:].notna().all().all()


def test_group_relative_values_are_hand_checked_and_a_group_of_one_is_none():
    returns = _panel(6, ["T1", "T2", "T3", "B1", "B2", "SOLO", "LOOSE"])
    groups = {
        "T1": "tech",
        "T2": "tech",
        "T3": "tech",
        "B1": "bank",
        "B2": "bank",
        "SOLO": "energy",
        "GONE": "tech",
    }
    out = relative_strength(returns, windows=[63], benchmark="MKT", groups=groups)
    rows = {r["ticker"]: r for r in out["latest"]}

    def window_return(name):
        return _compound(returns[name].to_numpy()[-63:])

    tech = np.median([window_return(t) for t in ("T1", "T2", "T3")])
    bank = np.median([window_return(t) for t in ("B1", "B2")])
    assert rows["T2"]["excess_vs_group_63"] == pytest.approx(
        window_return("T2") - tech, rel=1e-12
    )
    assert rows["B1"]["excess_vs_group_63"] == pytest.approx(
        window_return("B1") - bank, rel=1e-12
    )
    assert rows["B1"]["group"] == "bank"
    assert rows["SOLO"]["excess_vs_group_63"] is None
    assert rows["SOLO"]["group"] == "energy"
    assert rows["LOOSE"]["group"] is None
    assert rows["LOOSE"]["excess_vs_group_63"] is None
    text = " ".join(out["warnings"])
    assert "today's" in text
    assert "energy" in text and "no peer" in text
    assert "LOOSE" in text
    assert "GONE" in text


def test_iid_noise_gives_no_systematic_leader():
    names = [f"N{i}" for i in range(8)]
    leaders = {
        relative_strength(_panel(s, names), benchmark="MKT")["latest"][0]["ticker"]
        for s in range(20, 28)
    }
    assert len(leaders) >= 3


def test_permuting_columns_permutes_the_outputs():
    returns = _panel(7, ["A", "B", "C", "D"])
    order = ["C", "MKT", "A", "D", "B"]
    base = relative_strength(returns, benchmark="MKT")
    perm = relative_strength(returns[order], benchmark="MKT")
    names = [c for c in order if c != "MKT"]
    pd.testing.assert_frame_equal(perm["score"], base["score"][names])
    for w in WINDOWS:
        pd.testing.assert_frame_equal(perm["excess"][w], base["excess"][w][names])
    assert perm["latest"] == base["latest"]


def test_scaling_returns_keeps_the_ranking_of_well_separated_names():
    returns = _panel(8, [f"N{i}" for i in range(5)], sigma=0.002)
    returns[[f"N{i}" for i in range(5)]] += np.linspace(-0.002, 0.002, 5)
    base = relative_strength(returns, benchmark="MKT")
    half = relative_strength(returns * 0.5, benchmark="MKT")
    assert [r["ticker"] for r in base["latest"]] == [
        r["ticker"] for r in half["latest"]
    ]
    pd.testing.assert_frame_equal(base["score"], half["score"])


def test_no_lookahead():
    returns = _panel(9, ["A", "B", "C"])
    t = ROWS - 25
    base = relative_strength(returns, benchmark="MKT")
    bumped = returns.copy()
    bumped.iloc[t + 1 :] = np.random.default_rng(10).normal(
        0.0, 0.05, size=bumped.iloc[t + 1 :].shape
    )
    after = relative_strength(bumped, benchmark="MKT")
    pd.testing.assert_frame_equal(
        base["score"].iloc[: t + 1], after["score"].iloc[: t + 1]
    )
    for w in WINDOWS:
        pd.testing.assert_frame_equal(
            base["excess"][w].iloc[: t + 1], after["excess"][w].iloc[: t + 1]
        )
        assert (
            not base["excess"][w].iloc[t + 1 :].equals(after["excess"][w].iloc[t + 1 :])
        )


def test_missing_returns_below_coverage_give_none_not_zero():
    returns = _panel(11, ["X", "Y", "Z"])
    returns.iloc[-30:, 0] = np.nan  # 30 of the last 63 missing
    out = relative_strength(returns, benchmark="MKT")
    row = next(r for r in out["latest"] if r["ticker"] == "X")
    assert row["excess_63"] is None
    assert row["score"] is None and row["rank"] is None
    assert out["latest"][-1]["ticker"] == "X"
    assert row["excess_252"] is not None


def test_warnings_always_name_survivorship_and_few_names():
    out = relative_strength(_panel(12, ["X", "Y"]), benchmark="MKT")
    text = " ".join(out["warnings"])
    assert "survivorship" in text
    assert "fewer than 10" in text


def test_refusals():
    returns = _panel(13, ["X", "Y"])
    with pytest.raises(ValidationError, match="outside"):
        relative_strength(returns, windows=[4])
    with pytest.raises(ValidationError, match="300 rows"):
        relative_strength(returns, windows=[301])
    with pytest.raises(ValidationError, match="whole number"):
        relative_strength(returns, windows=[63.0])
    with pytest.raises(ValidationError, match="whole number"):
        relative_strength(returns, windows=[True])
    with pytest.raises(ValidationError, match="repeats"):
        relative_strength(returns, windows=[63, 63])
    with pytest.raises(ValidationError, match="empty"):
        relative_strength(returns, windows=[])
    with pytest.raises(ValidationError, match="benchmark"):
        relative_strength(returns, benchmark="SPY")
    with pytest.raises(ValidationError, match="dict"):
        relative_strength(returns, groups=[("X", "tech")])
    bad = returns.copy()
    bad.iloc[3, 0] = -np.inf
    with pytest.raises(ValidationError, match="infinite"):
        relative_strength(bad)
    with pytest.raises(ValidationError, match="sorted"):
        relative_strength(returns.iloc[::-1])
