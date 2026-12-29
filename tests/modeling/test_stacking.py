"""
A learned combination, fitted walk-forward on outcomes already known.

Planted answers: one base model that carries the target and one that is
noise -- the stack must weight the first and say so; two that are both
noise -- it must say the weights describe nothing; and the timing rule --
an outcome whose label had not ended before a block may not move that
block's weights, which a mutation to `<=` breaks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.ensemble import combine_predictions
from standard_quant_tools.modeling.stacking import (
    stack_walk_forward,
    stacking_verdict,
)

from .test_ensemble import registry  # noqa: F401 -- fixture

DATES = pd.bdate_range("2021-01-04", periods=300)
ENTITIES = [f"E{i:02d}" for i in range(20)]
HORIZON = 5


def _panel(seed=0, skill=(0.6, 0.0)):
    """Base predictions whose rank correlation with the target is set by
    `skill`, the target, and a label end HORIZON sessions ahead."""
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([DATES, ENTITIES], names=["date", "entity"])
    target = pd.Series(rng.normal(size=len(index)), index=index)
    base = pd.DataFrame(
        {
            f"m{k}": s * target.to_numpy()
            + np.sqrt(1 - s**2) * rng.normal(size=len(index))
            for k, s in enumerate(skill)
        },
        index=index,
    )
    ends = pd.Series(
        pd.DatetimeIndex(list(DATES[HORIZON:]) + [pd.NaT] * HORIZON).repeat(
            len(ENTITIES)
        ),
        index=index,
    )
    return base, target, ends


def _ic(prediction: pd.Series, target: pd.Series) -> float:
    frame = pd.DataFrame({"p": prediction, "y": target.reindex(prediction.index)})
    return float(
        frame.groupby(level=0).apply(lambda g: g["p"].rank().corr(g["y"].rank())).mean()
    )


class TestWhatItLearns:
    def test_model_name_cannot_collide_with_evidence_target(self):
        base, target, ends = _panel()
        expected = stack_walk_forward(base, target, ends, refit_every=300)
        named = base.rename(columns={"m0": "__y"})
        result = stack_walk_forward(named, target, ends, refit_every=300)
        assert result["training_evidence"]["__y"] == expected["training_evidence"]["m0"]
        pd.testing.assert_series_equal(
            result["predictions"], expected["predictions"], check_exact=True
        )

    def test_the_skilled_model_gets_the_weight(self):
        base, target, ends = _panel()
        out = stack_walk_forward(base, target, ends, min_history_dates=40)
        assert out["final_weights"]["m0"] > 0.9
        assert stacking_verdict(out) == "use_stacked"

    def test_the_stack_beats_the_equal_rank_mean(self):
        base, target, ends = _panel()
        out = stack_walk_forward(base, target, ends, min_history_dates=40)
        stacked = out["predictions"]
        equal = base.rank(pct=True).mean(axis=1).reindex(stacked.index)
        assert _ic(stacked, target) > _ic(equal, target) + 0.05

    def test_noise_is_named_as_noise(self):
        base, target, ends = _panel(skill=(0.0, 0.0))
        out = stack_walk_forward(base, target, ends, min_history_dates=40)
        assert stacking_verdict(out) == "prefer_rank_mean"

    def test_a_model_is_ignored_not_inverted(self):
        base, target, ends = _panel(skill=(0.6, -0.6))
        out = stack_walk_forward(base, target, ends, min_history_dates=40)
        assert out["final_weights"]["m1"] == 0.0


class TestTiming:
    def test_evidence_uses_only_the_final_fits_matured_rows(self, monkeypatch):
        from standard_quant_tools.modeling import stacking

        base, target, ends = _panel()
        calls = []
        original = stacking._training_evidence

        def observed(x, y, overlap):
            calls.append(x.index)
            return original(x, y, overlap)

        monkeypatch.setattr(stacking, "_training_evidence", observed)
        result = stack_walk_forward(base, target, ends, refit_every=50)
        assert len(result["fits"]) > 1
        assert len(calls) == 1
        last = result["fits"][-1]
        pd.testing.assert_index_equal(calls[0], base.index[ends < last["fit_date"]])

    def test_an_outcome_not_yet_known_cannot_move_the_weights(self):
        """Every label ending ON or after a block's first date is scrambled;
        that block's predictions must not change. A fit on `<=` reads the
        labels ending on the block's own first date and fails this. Both
        models carry skill, so both weights are positive and move with the
        data -- a model weighted exactly zero would hide the leak."""
        base, target, ends = _panel(skill=(0.5, 0.3))
        out = stack_walk_forward(
            base, target, ends, min_history_dates=40, refit_every=300
        )
        first = out["fits"][0]["fit_date"]
        scrambled = target.copy()
        late = ends.to_numpy() >= np.datetime64(first)
        scrambled[late] = np.random.default_rng(9).normal(size=int(late.sum()))
        again = stack_walk_forward(
            base, scrambled, ends, min_history_dates=40, refit_every=300
        )
        pd.testing.assert_series_equal(
            out["predictions"], again["predictions"], check_exact=True
        )

    def test_the_first_fit_waits_for_matured_labels(self):
        base, target, ends = _panel()
        out = stack_walk_forward(base, target, ends, min_history_dates=40)
        # 40 dates of labels ended before the first fit: the 40th date's
        # label ends HORIZON sessions after it.
        assert out["fits"][0]["fit_date"] == DATES[40 + HORIZON]
        assert out["rows_before_first_fit"] == (40 + HORIZON) * len(ENTITIES)
        assert out["predictions"].index.get_level_values(0).min() == DATES[45]

    def test_too_little_history_is_refused(self):
        base, target, ends = _panel()
        with pytest.raises(ValidationError, match="matured labels"):
            stack_walk_forward(base, target, ends, min_history_dates=400)


class TestThroughTheCombiner:
    def _register(self, registry, base):  # noqa: F811
        for model in base.columns:
            frame = base[model].rename("prediction").reset_index()
            registry(model, frame)

    def test_stacked_needs_outcomes(self, registry):  # noqa: F811
        base, _, _ = _panel()
        self._register(registry, base)
        with pytest.raises(ValidationError, match="outcomes"):
            combine_predictions(["m0", "m1"], method="stacked")

    def test_outcomes_without_stacked_are_refused(self, registry):  # noqa: F811
        base, target, ends = _panel()
        self._register(registry, base)
        outcomes = pd.DataFrame(
            {"target": target, "label_end_date": ends}
        ).reset_index()
        with pytest.raises(ValidationError, match="fits nothing"):
            combine_predictions(["m0", "m1"], method="rank_mean", outcomes=outcomes)

    def test_the_result_carries_a_verdict(self, registry):  # noqa: F811
        base, target, ends = _panel()
        self._register(registry, base)
        outcomes = pd.DataFrame(
            {"target": target, "label_end_date": ends}
        ).reset_index()
        out = combine_predictions(
            ["m0", "m1"], method="stacked", outcomes=outcomes, min_history_dates=40
        )
        assert out["stacking"]["verdict"] == "use_stacked"
        assert out["predictions"]["date"].min() == DATES[45]
        assert out["n_rows"] == (len(DATES) - 45) * len(ENTITIES)
