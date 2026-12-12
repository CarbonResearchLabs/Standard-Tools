"""
The modeling pipeline's per-date `residualize`, and the parameters a step
takes as a list or a map.

Planted: a feature that is twice each name's beta plus its own signal. After
residualizing on beta, the feature's per-date correlation with beta is zero
and the signal is what is left -- the same numbers the equity runtime's
`residualize` gives for the same frame, because it is the same arithmetic.
Each date reads only its own cross-section, so the rows of one date come
out the same whatever other dates sit beside them. And `group_demean` --
whose `groups` map a spec could not pass until the schema learned a map --
runs inside an experiment from a spec.
"""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as SpecError

from standard_quant_tools.equity.normalize import normalize_scores
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.engine import run_experiment
from standard_quant_tools.modeling.preprocessing.base import FoldContext
from standard_quant_tools.modeling.preprocessing.pipeline import build_step
from standard_quant_tools.modeling.specs import ModelSpec, StepSpec, ValidationSpec

DATES = pd.bdate_range("2023-01-02", periods=40)
NAMES = [f"N{i:02d}" for i in range(15)]


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([DATES, NAMES], names=["date", "entity"])
    beta = rng.uniform(0.5, 1.5, size=len(index))
    signal = rng.normal(size=len(index))
    frame = pd.DataFrame(
        {"momentum": 2.0 * beta + signal, "beta": beta, "signal": signal}, index=index
    ).reset_index()
    return frame


def _residualize(frame, columns=("momentum", "beta"), **params):
    step = build_step("residualize", {"on": ["beta"], **params})
    ctx = FoldContext(
        dates=frame["date"].to_numpy(), entities=frame["entity"].to_numpy()
    )
    return step.transform(frame[list(columns)], step.fit(frame, ctx), ctx)


class TestTheArithmetic:
    def test_beta_is_taken_out_on_every_date(self):
        frame = _panel()
        out = _residualize(frame)
        for _, day in pd.concat([out, frame[["date"]]], axis=1).groupby("date"):
            assert abs(np.corrcoef(day["momentum"], day["beta"])[0, 1]) < 1e-9
        # What is left is the signal, less its own chance exposure to beta on
        # each 15-name date: two of fifteen degrees of freedom are fitted, so
        # the correlation is near sqrt(13/15), about 0.93.
        assert np.corrcoef(out["momentum"], frame["signal"])[0, 1] > 0.85
        np.testing.assert_array_equal(out["beta"], frame["beta"])

    def test_it_is_the_equity_runtime_s_residualize(self):
        frame = _panel(1)
        wide = frame.pivot(index="date", columns="entity", values="momentum")
        exposure = frame.pivot(index="date", columns="entity", values="beta")
        equity = normalize_scores(
            wide, ["residualize"], exposures={"beta": exposure}, min_names=5
        )["scores"]
        ours = (
            pd.concat([frame[["date", "entity"]], _residualize(frame)], axis=1)
            .pivot(index="date", columns="entity", values="momentum")
            .loc[equity.index, equity.columns]
        )
        np.testing.assert_allclose(
            ours.to_numpy(), equity.to_numpy(), rtol=0, atol=1e-12
        )

    def test_a_date_reads_only_its_own_cross_section(self):
        frame = _panel(2)
        whole = _residualize(frame)
        one_day = frame[frame["date"] == DATES[7]]
        alone = _residualize(one_day.reset_index(drop=True))
        np.testing.assert_allclose(
            whole[frame["date"] == DATES[7]].to_numpy(), alone.to_numpy(), atol=1e-12
        )

    def test_a_thin_date_is_missing_rather_than_fitted(self):
        frame = _panel()
        thin = frame[frame["entity"].isin(NAMES[:4])].reset_index(drop=True)
        assert _residualize(thin, min_names=5)["momentum"].isna().all()


class TestTheSpecIsChecked:
    def test_on_must_be_a_list_of_names(self):
        with pytest.raises(SpecError, match="list of column names"):
            StepSpec(type="residualize", params={"on": "beta"})

    def test_a_column_the_step_does_not_see_is_refused(self):
        frame = _panel()
        step = build_step("residualize", {"on": ["absent"]})
        ctx = FoldContext(
            dates=frame["date"].to_numpy(), entities=frame["entity"].to_numpy()
        )
        with pytest.raises(ValidationError, match="not among the columns"):
            step.transform(frame[["momentum", "beta"]], {}, ctx)

    def test_group_demean_takes_its_groups_from_a_spec(self):
        assert StepSpec(type="group_demean", params={"groups": {"A": "Tech"}})
        with pytest.raises(SpecError, match="map each entity to a label"):
            StepSpec(type="group_demean", params={"groups": {"A": 3}})


def test_both_steps_run_inside_an_experiment():
    frame = _panel(3)
    frame["target"] = frame["signal"] + 0.5 * np.random.default_rng(4).normal(
        size=len(frame)
    )
    frame = frame.drop(columns=["signal"])
    position = {d: i for i, d in enumerate(DATES)}
    frame["label_end_date"] = [
        DATES[min(position[d] + 1, len(DATES) - 1)] for d in frame["date"]
    ]
    groups = {name: ("A" if i % 2 else "B") for i, name in enumerate(NAMES)}
    out = run_experiment(
        {
            "panel": frame,
            "feature_ids": ["momentum", "beta"],
            "target_id": "forward_return:1",
            "data_hash": "residualize",
        },
        ModelSpec(
            task="regression",
            estimator={"type": "ridge"},
            validation=ValidationSpec(
                scheme="expanding", train_window=20, test_window=5, embargo=1
            ),
            preprocessing={
                "steps": [
                    {"type": "residualize", "params": {"on": ["beta"]}},
                    {"type": "group_demean", "params": {"groups": groups}},
                ]
            },
        ),
        dataset_id="residualize",
        register=False,
    )
    # The residual is the planted signal, which predicts the target.
    assert out["oos_metrics"]["cs_ic_mean"] > 0.5


def _experiment(frame, steps, estimator="ridge"):
    return run_experiment(
        {
            "panel": frame,
            "feature_ids": ["momentum", "beta"],
            "target_id": "forward_return:1",
            "data_hash": "residualize",
        },
        ModelSpec(
            task="regression",
            estimator={"type": estimator},
            validation=ValidationSpec(
                scheme="expanding", train_window=20, test_window=5, embargo=1
            ),
            preprocessing={"steps": steps},
        ),
        dataset_id="residualize",
        register=False,
    )


class TestANameAloneInItsGroup:
    """A group of one is NaN by design. Ridge cannot fit through it, and the
    refusal used to be the library's traceback, naming neither the step nor
    the fix. Found by an agent probe that put one name in its own sector."""

    def _frame(self):
        frame = _panel(5)
        frame["target"] = frame["signal"]
        frame = frame.drop(columns=["signal"])
        position = {d: i for i, d in enumerate(DATES)}
        frame["label_end_date"] = [
            DATES[min(position[d] + 1, len(DATES) - 1)] for d in frame["date"]
        ]
        groups = {name: "A" for name in NAMES}
        groups[NAMES[0]] = "alone"
        return frame, [{"type": "group_demean", "params": {"groups": groups}}]

    def test_the_refusal_names_the_columns_and_the_fix(self):
        frame, steps = self._frame()
        with pytest.raises(ValidationError) as caught:
            _experiment(frame, steps)
        message = str(caught.value)
        assert "momentum" in message and "group of one" in message
        assert '"impute"' in message

    def test_an_impute_step_after_it_fits(self):
        frame, steps = self._frame()
        out = _experiment(frame, steps + [{"type": "impute"}])
        assert out["oos_metrics"]["cs_ic_mean"] > 0.5
