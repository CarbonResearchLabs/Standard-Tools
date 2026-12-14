"""
Prequential learning: each date predicted by a model that has learned only
from labels closed before it.

Without forgetting, recursive least squares is the ridge regression of every
label learned so far, so each date's predictions are checked against that
regression solved directly on exactly the rows whose labels had closed. A
label that had not closed by a date cannot move that date's predictions:
rewriting every such label changes nothing up to the date. With a half-life,
the coefficients follow a relationship that flips sign mid-sample, which the
unforgetting learner cannot. And every checkpoint names the one before it.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.prequential import run_prequential

HORIZON = 5


def _panel(n_dates=120, n_entities=12, seed=0, flip_at=None):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    rows = []
    for i, date in enumerate(dates):
        x = rng.normal(size=(n_entities, 2))
        slope = 1.0 if flip_at is None or i < flip_at else -1.0
        y = slope * x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.5, size=n_entities)
        end = dates[min(i + HORIZON, n_dates - 1)]
        for e in range(n_entities):
            rows.append((date, f"E{e:02d}", x[e, 0], x[e, 1], y[e], end))
    return pd.DataFrame(
        rows, columns=["date", "entity", "f0", "f1", "target", "label_end_date"]
    )


class TestNoForgettingIsRidge:
    def test_each_date_matches_the_ridge_of_the_labels_closed_before_it(self):
        panel = _panel()
        ridge = 2.0
        out = run_prequential(panel, ["f0", "f1"], params={"ridge": ridge})
        predicted = out["predictions"]
        for date in predicted["date"].unique()[::17]:
            learned = panel[panel["label_end_date"] < date]
            design = np.column_stack(
                [np.ones(len(learned)), learned[["f0", "f1"]].to_numpy()]
            )
            beta = np.linalg.solve(
                design.T @ design + ridge * np.eye(3),
                design.T @ learned["target"].to_numpy(),
            )
            rows = panel[panel["date"] == date]
            expected = beta[0] + rows[["f0", "f1"]].to_numpy() @ beta[1:]
            got = predicted[predicted["date"] == date]["prediction"].to_numpy()
            np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-10)

    def test_nothing_is_predicted_before_ten_rows_per_coefficient(self):
        out = run_prequential(_panel(), ["f0", "f1"])
        assert out["rows_before_first_prediction"] == 30
        first = pd.Timestamp(out["first_prediction_date"])
        panel = _panel()
        assert (panel["label_end_date"] < first).sum() >= 30


class TestAnOpenLabelCannotReachBack:
    @pytest.mark.parametrize("learner", ["rls", "sgd"])
    def test_rewriting_unclosed_labels_changes_nothing_up_to_the_date(self, learner):
        panel = _panel(seed=3)
        params = {"random_state": 0} if learner == "sgd" else {}
        cut = panel["date"].unique()[70]
        before = run_prequential(panel, ["f0", "f1"], learner=learner, params=params)
        rewritten = panel.copy()
        unclosed = rewritten["label_end_date"] >= cut
        rewritten.loc[unclosed, "target"] = 1e3
        after = run_prequential(rewritten, ["f0", "f1"], learner=learner, params=params)
        keep = lambda f: f[f["date"] <= cut]["prediction"].to_numpy()  # noqa: E731
        np.testing.assert_array_equal(
            keep(before["predictions"]), keep(after["predictions"])
        )
        # And the rewrite does reach the dates after it.
        assert not np.allclose(
            before["predictions"]["prediction"].iloc[-50:],
            after["predictions"]["prediction"].iloc[-50:],
        )


class TestForgettingFollowsABreak:
    def test_a_half_life_tracks_a_slope_that_flips(self):
        panel = _panel(n_dates=240, flip_at=120)
        late = lambda out: out["predictions"][  # noqa: E731
            out["predictions"]["date"] >= panel["date"].unique()[160]
        ]

        def corr(out):
            frame = late(out)
            return np.corrcoef(frame["prediction"], frame["target"])[0, 1]

        remembering = run_prequential(panel, ["f0", "f1"])
        forgetting = run_prequential(panel, ["f0", "f1"], params={"halflife": 10})
        assert corr(forgetting) > 0.6
        assert corr(forgetting) > corr(remembering) + 0.3
        assert forgetting["checkpoints"][-1]["coefficients"][1] < -0.5


class _RowByRowKalman:
    """Recursive least squares one row at a time, in covariance form: the
    inverse precision divided by the decay once a date, then a Kalman gain
    per row. The reference the information form must agree with."""

    def __init__(self, n_features, ridge, halflife):
        k = n_features + 1
        self.beta = np.zeros(k)
        self.precision_inverse = np.eye(k) / float(ridge)
        self.decay = 1.0 if halflife is None else 0.5 ** (1.0 / float(halflife))

    def learn(self, X, y):
        self.precision_inverse /= self.decay
        P, beta = self.precision_inverse, self.beta
        for x_row, target in zip(np.column_stack([np.ones(len(X)), X]), y):
            Px = P @ x_row
            gain = Px / (1.0 + x_row @ Px)
            beta += gain * (target - x_row @ beta)
            P -= np.outer(gain, Px)

    def predict(self, X):
        return self.beta[0] + X @ self.beta[1:]

    def coefficients(self):
        return [float(v) for v in self.beta]


class TestTheUpdateIsTheKalmanFilter:
    @pytest.mark.parametrize("params", [{}, {"ridge": 0.3, "halflife": 7}])
    def test_a_date_at_a_time_matches_a_row_at_a_time(self, params, monkeypatch):
        from standard_quant_tools.modeling import prequential

        panel = _panel(n_dates=150, flip_at=80, seed=5)
        fast = run_prequential(panel, ["f0", "f1"], params=params)
        monkeypatch.setattr(prequential, "_RecursiveLeastSquares", _RowByRowKalman)
        slow = run_prequential(panel, ["f0", "f1"], params=params)
        np.testing.assert_allclose(
            fast["predictions"]["prediction"],
            slow["predictions"]["prediction"],
            # The row-by-row form loses a few digits as a short half-life
            # shrinks the precision; the two agree well inside this.
            rtol=1e-7,
            atol=1e-8,
        )
        for a, b in zip(fast["checkpoints"], slow["checkpoints"]):
            np.testing.assert_allclose(a["coefficients"], b["coefficients"], rtol=1e-7)
            assert a["n_rows_learned"] == b["n_rows_learned"]


class TestLineageAndRefusals:
    def test_each_checkpoint_names_the_one_before(self):
        out = run_prequential(_panel(), ["f0", "f1"], checkpoint_every=21)
        chain = out["checkpoints"]
        assert len(chain) == 6  # five full blocks of 21 dates and the last
        assert chain[0]["previous_hash"] is None
        for prev, cur in zip(chain, chain[1:]):
            assert cur["previous_hash"] == prev["state_hash"]
            assert cur["n_rows_learned"] >= prev["n_rows_learned"]
        assert len(chain[-1]["coefficients"]) == 3

    def test_a_fitted_step_is_refused_and_a_stateless_one_runs(self):
        with pytest.raises(ValidationError, match="stateless"):
            run_prequential(_panel(), ["f0", "f1"], steps=[("zscore", {})])
        out = run_prequential(
            _panel(), ["f0", "f1"], steps=[("cross_sectional_rank", {})]
        )
        assert out["n_rows_predicted"] > 0

    def test_a_learner_s_parameters_are_checked(self):
        with pytest.raises(ValidationError, match="ridge and halflife"):
            run_prequential(_panel(), ["f0"], params={"alpha": 1.0})
        with pytest.raises(ValidationError):
            run_prequential(_panel(), ["f0"], learner="sgd", params={"bogus": 1})

    def test_a_label_that_closes_before_it_opens_is_refused(self):
        panel = _panel()
        panel.loc[5, "label_end_date"] = panel.loc[5, "date"] - pd.Timedelta(days=1)
        with pytest.raises(ValidationError, match="before their own date"):
            run_prequential(panel, ["f0", "f1"])
