"""Diagnostics and active-set choices at portfolio constraint boundaries."""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.portfolio import rebalance_optimizer as solver
from standard_quant_tools.portfolio.position_sizing import size_position
from standard_quant_tools.portfolio.tail_risk import decompose_tail_risk


def test_kelly_interval_explains_missing_endpoints():
    result = size_position(
        10000, 100, 1, win_rate=0.5, avg_win_pct=0, avg_loss_pct=0.05, n_trades=20
    )
    assert result["kelly_notional_fraction_interval_95"] == [None, None]
    assert any("unbounded below" in warning for warning in result["warnings"])


def test_tail_scenarios_name_both_sides_of_a_mismatch():
    with pytest.raises(ValidationError, match="missing.*extra"):
        decompose_tail_risk(
            pd.DataFrame({"extra": np.linspace(-1, 1, 100)}), {"missing": 1.0}
        )


def test_bland_release_uses_lowest_weight_before_any_row():
    candidates = np.array([[0, 0, 1], [0, 1, 0], [2, 0, 0], [0, 0, 7]], float)
    assert solver._lowest_wrong(candidates) == (1, 1)
    candidates[:2] = 0
    assert solver._lowest_wrong(candidates) == (2, 0)
    candidates[2] = 0
    assert solver._lowest_wrong(candidates) == (3, 2)


def test_two_equalities_need_independent_free_weights():
    pieces = solver._build_pieces(
        np.zeros(3), np.ones(3), np.zeros(3), np.zeros(3, dtype=bool), False
    )
    rows = [
        solver._Row("budget", None, np.ones(3), 1.0, 1.0),
        solver._Row("group", None, np.array([0.0, 0.0, 1.0]), 0.25, 0.25),
    ]
    problem = solver._Problem(pieces, rows, [])
    point, face = solver._face_at(problem, np.zeros(3), 1e-12)
    result = solver._support(problem, face, point)
    assert result is not None and result.held.tolist() == [False, True, False]
    assert face.held.all()
