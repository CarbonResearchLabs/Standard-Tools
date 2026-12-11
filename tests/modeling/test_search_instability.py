"""
Selecting on the inner folds' spread as well as their mean.

A candidate that won one inner fold and lost the rest has a high mean and
a high spread; one that is a little worse on average and the same on every
fold is the one a careful researcher would keep. Planted: two candidates,
the first excellent on one inner fold and useless on the others, the second
moderate on all of them, with the first's mean the higher. At penalty zero
the first wins; once the spread is priced, the second does. Every
candidate's record carries both numbers and whether it is on the frontier
of mean against spread.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.modeling.specs import SearchSpec
from standard_quant_tools.modeling.validation.search import (
    _candidate,
    _mark_frontier,
    search_best_params,
)


def _frame(n_entities=20, n_dates=80, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.bdate_range("2022-01-03", periods=n_dates), n_entities)
    entities = np.tile([f"E{i:02d}" for i in range(n_entities)], n_dates)
    return pd.DataFrame(
        {
            "date": dates,
            "entity": entities,
            "target": rng.normal(size=n_entities * n_dates),
            "f": rng.normal(size=n_entities * n_dates),
        }
    )


def _fit_predict(params, inner_train, inner_test, fold_index):
    """`spiky` predicts the target exactly on the first inner fold and
    noise elsewhere; `steady` predicts a fifth of it on every fold."""
    y = inner_test["target"].to_numpy()
    noise = np.random.default_rng(fold_index).normal(size=len(y))
    if params["kind"] == "spiky":
        return (y if fold_index == 0 else noise), None
    return 0.2 * y + noise, None


def _search(penalty):
    spec = SearchSpec(
        param_grid={"kind": ["spiky", "steady"]},
        inner_splits=4,
        instability_penalty=penalty,
    )
    return search_best_params(
        task="regression",
        search_spec=spec,
        base_params={},
        train_frame=_frame(),
        feature_ids=["f"],
        random_seed=0,
        fit_predict=_fit_predict,
    )


class TestTheSpreadIsPriced:
    def test_without_a_penalty_the_higher_mean_wins(self):
        params, report = _search(0.0)
        assert params["kind"] == "spiky"
        by_kind = {c["params"]["kind"]: c for c in report["candidates"]}
        assert by_kind["spiky"]["mean_score"] > by_kind["steady"]["mean_score"]
        assert by_kind["spiky"]["score_std"] > by_kind["steady"]["score_std"]

    def test_with_a_penalty_the_steadier_candidate_wins(self):
        params, report = _search(1.0)
        assert params["kind"] == "steady"
        assert report["instability_penalty"] == 1.0

    def test_both_are_on_the_frontier_when_neither_dominates(self):
        _, report = _search(0.0)
        assert all(c["on_frontier"] for c in report["candidates"])


class TestTheRecords:
    def test_the_objective_is_the_mean_less_the_penalty_times_the_spread(self):
        record = _candidate({"a": 1}, [0.1, 0.3, float("nan"), None], 2.0)
        assert record["mean_score"] == pytest.approx(0.2)
        assert record["score_std"] == pytest.approx(0.1)
        assert record["score"] == pytest.approx(0.2 - 2.0 * 0.1)
        assert record["n_folds_scored"] == 2

    def test_a_dominated_candidate_is_off_the_frontier(self):
        results = [
            _candidate({"k": "best"}, [0.3, 0.3], 0.0),
            _candidate({"k": "worse"}, [0.1, 0.3], 0.0),
            _candidate({"k": "unscored"}, [float("nan")], 0.0),
        ]
        _mark_frontier(results)
        assert [r["on_frontier"] for r in results] == [True, False, False]
