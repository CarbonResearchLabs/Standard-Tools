"""The public residual callback and the interval fitter share one split policy."""

import numpy as np
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.validation.conformal import (
    conformal_radius,
    held_out_residuals,
)


def test_one_prediction_per_held_out_row_even_for_column_vectors():
    days = np.repeat(np.arange(30), 2)
    seen = np.zeros(days.size, dtype=int)

    def predict(train, test):
        assert not (train & test).any()
        assert not np.isin(days[train] + 1, days[test]).any()
        seen[test] += 1
        return days[test], days[test, None] + 1

    scores = held_out_residuals(predict, days, days + 1, n_folds=3, embargo=1)
    np.testing.assert_array_equal(seen, np.ones_like(seen))
    np.testing.assert_array_equal(scores, np.ones_like(days))


def test_incomplete_prediction_block_cannot_broadcast():
    with pytest.raises(ValidationError, match="per held-out row"):
        held_out_residuals(
            lambda train, test: (np.zeros(test.sum()), np.ones(1)),
            np.arange(32),
            None,
            n_folds=4,
        )


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.5, 0.99])
def test_radius_selects_the_correct_rank_without_reordering_the_scores(alpha):
    values = np.random.default_rng(13).random(501)
    before = values.copy()
    rank = min(len(values), int(np.ceil((len(values) + 1) * (1 - alpha))))
    assert conformal_radius(values, alpha) == sorted(before)[rank - 1]
    np.testing.assert_array_equal(before, values)


@pytest.mark.parametrize("alpha", [0, 1, float("nan")])
def test_radius_rejects_invalid_coverage(alpha):
    with pytest.raises(ValidationError, match="alpha"):
        conformal_radius(np.arange(20), alpha)


@pytest.mark.parametrize("bad", [-1, np.inf, np.nan])
def test_radius_rejects_malformed_scores(bad):
    with pytest.raises(ValidationError, match="finite nonnegative"):
        conformal_radius(np.array([1, 2, 3, bad]), 0.2)
