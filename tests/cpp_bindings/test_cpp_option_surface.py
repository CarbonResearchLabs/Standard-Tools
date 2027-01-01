"""Exercise the interpolation kernel on ragged chains and malformed buffers."""

import numpy as np
import pytest

from standard_quant_tools.analysis.option_surface import _python_grid

_cpp = pytest.importorskip("standard_quant_tools._sqt_core")
if not hasattr(_cpp, "option_surface_grid"):
    pytest.skip("extension predates the surface kernel", allow_module_level=True)


@pytest.mark.parametrize("seed", [5, 12, 80, 919])
def test_ragged_slices_match_the_reference_including_missing_cells(seed):
    rng = np.random.default_rng(seed)
    days = np.cumsum(rng.uniform(0.1, 30, size=24))
    strikes = [np.sort(rng.uniform(-0.2, 0.2, size=rng.integers(1, 100))) for _ in days]
    offsets = np.cumsum([0, *map(len, strikes)], dtype=np.int64)
    x = np.concatenate(strikes)
    y = rng.uniform(0.001, 0.5, size=len(x))
    targets = np.sort(np.r_[days[::4], np.linspace(0.01, days[-1] + 1, 100)])
    grid = np.linspace(-0.25, 0.25, 101)
    args = x, y, offsets, days, targets, grid
    expected = _python_grid(*args)
    actual = _cpp.option_surface_grid(*args)
    assert len(actual) == 3
    for observed, reference in zip(actual, expected):
        np.testing.assert_allclose(
            observed, reference, rtol=1e-13, atol=1e-15, equal_nan=True
        )


def _example():
    return [
        np.array([-0.05, 0.0, 0.05, -0.05, 0.05]),
        np.array([0.01, 0.02, 0.024, 0.02, 0.04]),
        np.array([0, 3, 5], dtype=np.int64),
        np.array([30.0, 60.0]),
        np.array([10.0, 30.0, 45.0, 60.0, 100.0]),
        np.array([-0.09, -0.05, 0.0, 0.05, 0.09]),
    ]


def test_hand_computed_interpolation_and_absent_wings():
    observed, target, calendar = _cpp.option_surface_grid(*_example())
    assert observed.shape == (2, 5)
    assert np.isnan(target[[0, -1]]).all()
    assert np.isnan(target[:, [0, -1]]).all()
    np.testing.assert_allclose(target[2, 1:4], [0.015, 0.025, 0.032])
    assert calendar[0, :2].tolist() == [3, 0]


def test_near_equal_union_knots_use_the_same_snapping_as_the_grid():
    # A tiny displacement of the far slice's endpoints is inside the
    # snap tolerance. Both endpoints of each slice must be compared.
    inputs = _example()
    inputs[0][3:] += 5e-13
    expected = _python_grid(*inputs)
    actual = _cpp.option_surface_grid(*inputs)
    assert actual[2][0, 0] == 5
    for observed, reference in zip(actual, expected):
        np.testing.assert_allclose(observed, reference, atol=1e-16, rtol=1e-14)


@pytest.mark.parametrize("i", range(6))
def test_non_vectors_refused_before_the_read(i):
    inputs = _example()
    inputs[i] = inputs[i].reshape(1, -1)
    with pytest.raises(ValueError, match="1-D"):
        _cpp.option_surface_grid(*inputs)


@pytest.mark.parametrize(
    "i,bad",
    [
        (0, [0.1, 0, 0.05, -0.05, 0.05]),
        (1, [0, 0.1, 0.2, 0.3, 0.2]),
        (1, [0.1, 0.2, 0.3, np.nan, 0.2]),
        (1, [1]),
        (2, [0, -1, 5]),
        (2, [0, 0, 5]),
        (2, [0, 6, 5]),
        (2, [0, 1, 4]),
        (2, [0, 5]),
        (3, [20, 20]),
        (3, [-1, 10]),
        (4, [10, np.inf]),
        (4, []),
        (5, [0, -0.1]),
    ],
)
def test_invalid_buffers_are_refused(i, bad):
    inputs = _example()
    inputs[i] = np.asarray(bad, dtype=inputs[i].dtype)
    with pytest.raises(ValueError):
        _cpp.option_surface_grid(*inputs)
