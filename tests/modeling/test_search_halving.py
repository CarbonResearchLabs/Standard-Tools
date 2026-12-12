"""
Successive halving in a grid or random search.

`early_pruning` under grid or random scores every candidate on the first
inner fold, then only the better half by running mean on each next one.
Planted: eight candidates whose skill is their index, so the halving keeps
the top half each time and the best one finishes. The fit count is the one
the plan states before anything is fitted, a pruned candidate cannot win on
the mean of the early folds it reached, and the search's selection inside
an experiment is the same one an exhaustive search makes when skill is
monotone.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.modeling.specs import ModelSpec, SearchSpec
from standard_quant_tools.modeling.validation.search import (
    n_search_fits,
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


def _search(fit_predict, grid, pruning=True, inner_splits=4):
    calls = []

    def counted(params, inner_train, inner_test, fold_index):
        calls.append((params["skill"], fold_index))
        return fit_predict(params, inner_test, fold_index)

    spec = SearchSpec(
        param_grid={"skill": grid}, inner_splits=inner_splits, early_pruning=pruning
    )
    params, report = search_best_params(
        task="regression",
        search_spec=spec,
        base_params={},
        train_frame=_frame(),
        feature_ids=["f"],
        random_seed=0,
        fit_predict=counted,
    )
    return params, report, calls, spec


def _skilled(params, inner_test, fold_index):
    """A prediction whose correlation with the target grows with skill."""
    y = inner_test["target"].to_numpy()
    noise = np.random.default_rng(100 + fold_index).normal(size=len(y))
    return params["skill"] * y + noise, None


class TestTheHalving:
    def test_the_better_half_goes_on_and_the_best_finishes(self):
        params, report, calls, spec = _search(
            _skilled, [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2]
        )
        assert params["skill"] == 1.2
        per_fold = [sorted(s for s, f in calls if f == k) for k in range(4)]
        assert [len(p) for p in per_fold] == [8, 4, 2, 1]
        assert per_fold[1] == [0.3, 0.5, 0.8, 1.2]
        assert len(calls) == n_search_fits(spec, 4) == 15
        assert report["n_trials_pruned"] == 7
        pruned = {c["params"]["skill"]: c["pruned"] for c in report["candidates"]}
        assert pruned[1.2] is False and pruned[0.0] is True

    def test_without_pruning_every_candidate_sees_every_fold(self):
        _, report, calls, spec = _search(_skilled, [0.0, 0.5, 1.2], pruning=False)
        assert len(calls) == n_search_fits(spec, 4) == 12
        assert "n_trials_pruned" not in report

    def test_a_pruned_candidate_cannot_win_on_its_early_folds(self):
        """`lucky` (-1) is exact on the first fold and noise after it;
        `fading` (2) is good on the first two folds and noise after them;
        the other two are noise. After the first fold lucky and fading go
        on; after the second fading leads (about 0.7 against 0.5) and lucky
        is pruned. Fading's four-fold mean then falls to about 0.35, below
        the two-fold mean lucky was pruned with -- which covers folds the
        finalist was also scored on, and none it was not. Fading is chosen."""

        def planted(params, inner_test, fold_index):
            y = inner_test["target"].to_numpy()
            noise = np.random.default_rng(200 + fold_index).normal(size=len(y))
            if params["skill"] == -1.0 and fold_index == 0:
                return y, None
            if params["skill"] == 2.0 and fold_index < 2:
                return y + noise, None
            return noise, None

        params, report, _, _ = _search(planted, [-1.0, 0.0, 0.1, 2.0])
        records = {c["params"]["skill"]: c for c in report["candidates"]}
        assert records[-1.0]["pruned"] is True
        assert records[-1.0]["n_folds_scored"] == 2
        assert records[-1.0]["mean_score"] > records[2.0]["mean_score"]
        assert params["skill"] == 2.0


class TestThePlanCountsIt:
    @pytest.mark.parametrize(
        "n_candidates, n_inner, expected",
        [(8, 4, 15), (5, 3, 5 + 3 + 2), (1, 5, 5), (6, 1, 6)],
    )
    def test_the_count_is_exact(self, n_candidates, n_inner, expected):
        spec = SearchSpec(
            param_grid={"alpha": [float(i + 1) for i in range(n_candidates)]},
            early_pruning=True,
        )
        assert n_search_fits(spec, n_inner) == expected

    def test_a_plan_with_halving_counts_fewer_fits(self):
        from standard_quant_tools.modeling.plan import fit_count

        grid = {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}

        def spec(pruning):
            return ModelSpec(
                task="regression",
                estimator={"type": "ridge"},
                validation={"train_window": 200, "test_window": 20},
                search=SearchSpec(
                    param_grid=grid, inner_splits=4, early_pruning=pruning
                ),
            )

        full, halved = fit_count(spec(False), 3), fit_count(spec(True), 3)
        # Four searches (three folds and the refit's), each 24 fits
        # exhaustive and 6 + 3 + 2 + 1 = 12 halved.
        assert full - halved == 4 * (24 - 12)
