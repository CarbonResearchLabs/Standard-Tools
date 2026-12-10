"""Weighted composites: exact contributions, normalised weights, missing-value
policies, correlation warnings and refusals."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.equity.composite import combine_scores
from standard_quant_tools.error import ValidationError


def _panels(seed=0, n_dates=10, n_names=30, factors=("value", "momentum", "quality")):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-03-01", periods=n_dates)
    cols = [f"T{i:02d}" for i in range(n_names)]
    return {
        f: pd.DataFrame(rng.normal(size=(n_dates, n_names)), index=idx, columns=cols)
        for f in factors
    }


@pytest.mark.parametrize("standardize", ["zscore", "rank", "none"])
@pytest.mark.parametrize("missing", ["require_all", "renormalize"])
def test_contributions_sum_exactly_to_composite(standardize, missing):
    panels = _panels(1)
    panels["value"].iloc[-1, :5] = np.nan
    out = combine_scores(
        panels,
        {"value": 0.5, "momentum": -0.3, "quality": 0.2},
        standardize=standardize,
        missing=missing,
        top_n=30,
    )
    rows = out["breakdown"]["rows"]
    assert rows
    for r in rows:
        total = sum(v for v in r["contributions"].values() if v is not None)
        assert abs(total - r["composite"]) <= 1e-12
    date = pd.Timestamp(out["breakdown"]["date"])
    for r in rows:
        assert out["composite"].loc[date, r["ticker"]] == r["composite"]


def test_weights_are_normalised_to_unit_absolute_sum():
    out = combine_scores(_panels(2), {"value": 2.0, "momentum": -1.0, "quality": 1.0})
    w = out["weights"]
    assert sum(abs(v) for v in w.values()) == pytest.approx(1.0)
    assert w["value"] == pytest.approx(0.5) and w["momentum"] == pytest.approx(-0.25)
    assert any("negative weight" in m for m in out["warnings"])


def test_a_planted_best_name_ranks_first():
    panels = _panels(3)
    for f in panels:
        panels[f]["T17"] = panels[f].max(axis=1) + 1.0
    out = combine_scores(panels, {"value": 1, "momentum": 1, "quality": 1})
    assert out["breakdown"]["rows"][0]["ticker"] == "T17"
    assert out["breakdown"]["rows"][0]["rank"] == 1
    assert (out["composite"].idxmax(axis=1) == "T17").all()


def test_renormalize_versus_require_all_on_a_missing_value():
    panels = _panels(4)
    last = panels["value"].index[-1]
    panels["momentum"].loc[last, "T03"] = np.nan
    w = {"value": 0.5, "momentum": 0.25, "quality": 0.25}
    strict = combine_scores(panels, w, missing="require_all", top_n=30)
    loose = combine_scores(panels, w, missing="renormalize", top_n=30)
    assert np.isnan(strict["composite"].loc[last, "T03"])
    assert "T03" not in [r["ticker"] for r in strict["breakdown"]["rows"]]
    assert any("require_all" in m for m in strict["warnings"])
    z = {
        f: (p.loc[last] - p.loc[last].mean()) / p.loc[last].std()
        for f, p in panels.items()
    }
    expected = (0.5 * z["value"]["T03"] + 0.25 * z["quality"]["T03"]) / 0.75
    assert loose["composite"].loc[last, "T03"] == pytest.approx(expected, abs=1e-12)
    row = next(r for r in loose["breakdown"]["rows"] if r["ticker"] == "T03")
    assert row["contributions"]["momentum"] is None
    assert any("1 name(s) were scored on only some" in m for m in loose["warnings"])
    # fully scored names agree between the two policies
    other = loose["composite"].drop(columns="T03")
    pd.testing.assert_frame_equal(other, strict["composite"].drop(columns="T03"))


def test_correlated_factors_warn_of_double_counting():
    panels = _panels(5, factors=("a", "b"))
    rng = np.random.default_rng(9)
    panels["b"] = panels["a"] + 0.1 * rng.normal(size=panels["a"].shape)
    out = combine_scores(panels, {"a": 1, "b": 1})
    assert out["factor_correlations"]["a|b"] > 0.9
    assert any("counted twice" in m for m in out["warnings"])
    # inverted: they now offset rather than double count
    out2 = combine_scores(panels, {"a": 1, "b": -1})
    assert not any("counted twice" in m for m in out2["warnings"])


def test_explain_date_default_and_explicit():
    panels = _panels(6)
    for f in panels:
        panels[f].iloc[-1] = np.nan
    out = combine_scores(panels, {"value": 1, "momentum": 1, "quality": 1}, top_n=5)
    assert out["breakdown"]["date"] == str(panels["value"].index[-2].date())
    assert len(out["breakdown"]["rows"]) == 5
    d = str(panels["value"].index[2].date())
    out2 = combine_scores(
        panels, {"value": 1, "momentum": 1, "quality": 1}, explain_date=d
    )
    assert out2["breakdown"]["date"] == d


def test_per_date_independence():
    panels = _panels(7)
    w = {"value": 1, "momentum": 2, "quality": -1}
    a = combine_scores(panels, w)["composite"]
    changed = {f: p.copy() for f, p in panels.items()}
    changed["value"].iloc[0] *= 50
    b = combine_scores(changed, w)["composite"]
    pd.testing.assert_frame_equal(a.iloc[1:], b.iloc[1:])


@pytest.mark.parametrize(
    "weights, kwargs, match",
    [
        ({"value": 1, "momentum": 1}, {}, "quality"),
        ({"value": 1, "momentum": 1, "quality": 1, "size": 1}, {}, "size"),
        ({"value": 0, "momentum": 0, "quality": 0}, {}, "all zero"),
        ({"value": np.nan, "momentum": 1, "quality": 1}, {}, "finite"),
        (
            {"value": 1, "momentum": 1, "quality": 1},
            {"standardize": "minmax"},
            "standardize",
        ),
        ({"value": 1, "momentum": 1, "quality": 1}, {"missing": "fill"}, "missing"),
        (
            {"value": 1, "momentum": 1, "quality": 1},
            {"explain_date": "1999-01-01"},
            "explain_date",
        ),
        ({"value": 1, "momentum": 1, "quality": 1}, {"top_n": 0}, "top_n"),
    ],
)
def test_refusals(weights, kwargs, match):
    with pytest.raises(ValidationError, match=match):
        combine_scores(_panels(8), weights, **kwargs)
