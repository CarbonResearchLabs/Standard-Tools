"""
probability_of_backtest_overfitting computes each split's Sharpe ratios for
every configuration at once. They, and so every rank, logit and the PBO,
must be what calling `_sharpe` on each configuration's column gives.
"""

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.backtesting import overfitting
from standard_quant_tools.backtesting.overfitting import (
    probability_of_backtest_overfitting,
)


def _reference(trial_returns, n_splits=8):
    """The split loop with one `_sharpe` call per configuration."""
    frame = pd.DataFrame(trial_returns).astype(float).dropna(how="all")
    chunks = np.array_split(np.arange(len(frame)), n_splits)
    values = frame.to_numpy()
    ranks, below, logits = [], [], []
    for combination in itertools.combinations(range(n_splits), n_splits // 2):
        train = np.concatenate([chunks[c] for c in combination])
        test = np.concatenate(
            [chunks[c] for c in range(n_splits) if c not in combination]
        )
        ins = np.array(
            [overfitting._sharpe(values[train, j]) for j in range(values.shape[1])]
        )
        oos = np.array(
            [overfitting._sharpe(values[test, j]) for j in range(values.shape[1])]
        )
        if not np.isfinite(ins).any() or not np.isfinite(oos).any():
            continue
        best = int(np.nanargmax(ins))
        finite = np.isfinite(oos)
        if finite.sum() < 2 or not finite[best]:
            continue
        beaten = int((oos[finite] < oos[best]).sum())
        others = int(finite.sum()) - 1
        rank = beaten / others
        ranks.append(rank)
        below.append(
            1.0 if 2 * beaten < others else 0.5 if 2 * beaten == others else 0.0
        )
        clipped = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(math.log(clipped / (1 - clipped)))
    return {
        "n_combinations": len(ranks),
        "pbo": float(np.mean(below)),
        "median_logit": float(np.median(logits)),
        "median_out_of_sample_rank": float(np.median(ranks)),
    }


def _grid(n_rows, n_configs, seed):
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0003, 0.01, (n_rows, 1))
    return pd.DataFrame(
        0.7 * common + rng.normal(0, 0.007, (n_rows, n_configs)),
        index=pd.bdate_range("2014-01-01", periods=n_rows),
    )


@pytest.mark.parametrize(
    "n_rows,n_configs,n_splits", [(80, 3, 4), (400, 12, 8), (1000, 25, 6)]
)
def test_pbo_equals_the_per_column_loop(n_rows, n_configs, n_splits):
    frame = _grid(n_rows, n_configs, seed=n_rows + n_configs)
    got = probability_of_backtest_overfitting(frame, n_splits=n_splits)
    want = _reference(frame, n_splits)
    for key, value in want.items():
        assert got[key] == value, key


def test_gaps_flat_and_constant_configurations():
    frame = _grid(400, 8, seed=4)
    frame.iloc[:60, 1] = np.nan  # starts late: its first splits are NaN
    frame.iloc[:, 2] = 0.0004  # constant: never measurable
    frame.iloc[200:, 3] = 0.001  # flat over the later half only
    frame.iloc[5, 4] = np.nan  # one missing bar
    got = probability_of_backtest_overfitting(frame, n_splits=8)
    want = _reference(frame, 8)
    for key, value in want.items():
        assert got[key] == value, key


def test_column_sharpes_equal_sharpe_bit_for_bit():
    rng = np.random.default_rng(12)
    block = rng.normal(0.0, 0.01, (30, 777))
    block[3] = 0.002
    block[4, 10] = np.nan
    block[5] *= 1e-9
    block[6, :] = 1e-300
    bound = 2.0 * float(np.nanmax(np.abs(block))) * overfitting.DISPERSION_RTOL
    got = overfitting._column_sharpes(np.ascontiguousarray(block), bound)
    want = np.array([overfitting._sharpe(row) for row in block])
    np.testing.assert_array_equal(got, want)
