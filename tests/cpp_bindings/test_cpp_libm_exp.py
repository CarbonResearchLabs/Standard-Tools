"""
`libm_exp`: the C library's exp, elementwise.

It exists to give `math.exp`'s bits without a Python call per value, so
every test here compares against `math.exp` with `==`, never a tolerance.
"""

import math

import numpy as np
import pytest

try:
    from standard_quant_tools import _sqt_core  # type: ignore[attr-defined]

    HAS_CPP = hasattr(_sqt_core, "libm_exp")
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="libm_exp not built")


def _math_exp(values):
    out = []
    for v in values:
        try:
            out.append(math.exp(v))
        except OverflowError:
            out.append(math.inf)
    return np.array(out, dtype=float)


def _same_bits(a, b):
    return np.array_equal(
        np.asarray(a, dtype=float).view(np.int64),
        np.asarray(b, dtype=float).view(np.int64),
    )


class TestEveryValueIsMathExps:
    @pytest.mark.parametrize("scale", [1e-8, 1e-3, 0.05, 1.0, 30.0, 700.0])
    def test_random_values_at_every_scale(self, scale):
        x = np.random.default_rng(7).normal(0.0, scale, 20_000)
        assert _same_bits(_sqt_core.libm_exp(x), _math_exp(x))

    def test_the_log_returns_a_hedge_simulation_draws(self):
        rng = np.random.default_rng(11)
        dt = 1.0 / 252
        x = (0.05 - 0.5 * 0.2**2) * dt + 0.2 * np.sqrt(dt) * rng.standard_normal(50_000)
        assert _same_bits(_sqt_core.libm_exp(x), _math_exp(x))

    def test_edges(self):
        x = np.array(
            [
                0.0,
                -0.0,
                1.0,
                -1.0,
                709.78,
                -745.13,
                -746.0,
                -1e300,
                5e-324,
                np.nan,
                -np.inf,
            ]
        )
        got = _sqt_core.libm_exp(x)
        want = _math_exp(x)
        assert np.isnan(got[-2])
        assert _same_bits(np.delete(got, -2), np.delete(want, -2))

    def test_an_overflow_is_infinity_not_an_error(self):
        got = _sqt_core.libm_exp(np.array([710.0, np.inf]))
        assert np.all(np.isposinf(got))


class TestShape:
    def test_empty_in_empty_out(self):
        assert _sqt_core.libm_exp(np.array([], dtype=float)).shape == (0,)

    def test_a_strided_column_is_read_as_its_values(self):
        panel = np.random.default_rng(3).normal(0, 0.01, (300, 7))
        column = panel[:, 4]
        assert _same_bits(_sqt_core.libm_exp(column), _math_exp(column))

    def test_integers_are_converted(self):
        assert _same_bits(_sqt_core.libm_exp(np.array([0, 1, 2])), _math_exp([0, 1, 2]))


class TestTheHedgeSimulationUsesIt:
    def test_native_and_fallback_paths_agree_to_the_bit(self, monkeypatch):
        from standard_quant_tools.analysis import derivatives

        kwargs = dict(
            spot=100.0,
            strike=100.0,
            time_to_expiry=0.5,
            implied_vol=0.2,
            realized_vol=0.25,
            n_hedges=63,
            n_paths=400,
            transaction_cost_bps=2.0,
            seed=5,
        )
        native = derivatives.simulate_delta_hedge(**kwargs)
        monkeypatch.setattr(derivatives, "HAS_CPP", False)
        fallback = derivatives.simulate_delta_hedge(**kwargs)
        compared = 0
        for key, value in native.items():
            if isinstance(value, float):
                assert _same_bits([value], [fallback[key]]), key
                compared += 1
        assert compared >= 3
