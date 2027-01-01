"""Hold the compiled antithetic pair reduction to individual path values."""

import numpy as np
import pytest

from standard_quant_tools.analysis.option_paths import _python_pairs

_cpp = pytest.importorskip("standard_quant_tools._sqt_core")


@pytest.mark.parametrize("averages", [False, True])
@pytest.mark.parametrize("n,steps", [(1, 1), (23, 31), (3000, 128)])
def test_path_reductions(averages, n, steps):
    rng = np.random.default_rng(27)
    z = rng.normal(size=(n, steps * 2))[:, ::2]
    scales = rng.uniform(0.01, 0.06, size=steps)
    drift = np.cumsum(rng.uniform(-0.005, 0.003, size=steps))
    inputs = (z, drift, scales, averages)
    expected = _python_pairs(*inputs)
    got = _cpp.option_path_pairs(*inputs)
    np.testing.assert_allclose(got, expected, rtol=2e-13, atol=1e-14)
    np.testing.assert_array_equal(
        got[:1], _cpp.option_path_pairs(z[:1], drift, scales, averages)
    )


@pytest.mark.parametrize(
    "z,drift,scale",
    [
        ([], [], []),
        ([1.0], [0.01], [0.2]),
        ([[0.1]], [], [0.2]),
        ([[0.1]], [0.01], [-0.1]),
        ([[np.nan]], [0.0], [0.1]),
        ([[1.0]], [np.inf], [0.1]),
        ([[1.0]], [0.0], [np.nan]),
        ([[1e10]], [0.0], [1.0]),
        (np.empty((1, 4097)), np.zeros(4097), np.ones(4097)),
    ],
)
def test_refuses_bad_inputs(z, drift, scale):
    with pytest.raises(ValueError):
        _cpp.option_path_pairs(z, drift, scale, False)
