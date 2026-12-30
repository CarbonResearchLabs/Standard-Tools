"""
Walks that refit on the same windows estimate each covariance once, and
report what they reported when every fit made its own.
"""

import contextlib

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.allocation import selection, sleeves, walk_forward
from standard_quant_tools.portfolio import covariance


def _frame():
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2021-01-01", periods=380)
    frame = pd.DataFrame(
        rng.normal(0.0004, 0.01, (380, 5)), index=dates, columns=list("ABCDE")
    )
    state = pd.Series(rng.normal(size=380), index=dates).rolling(5, min_periods=1)
    return frame, frame.assign(vix=state.mean())


_RULES = [
    sleeves.SleeveRule(method="risk_parity"),
    sleeves.SleeveRule(
        method="inverse_volatility", covariance_method="ewma_shrunk", halflife=30
    ),
    sleeves.SleeveRule(method="hrp", max_weight=0.4),
    sleeves.SleeveRule(method="min_variance", long_only=False, max_weight=0.6),
    sleeves.SleeveRule(method="max_sharpe", target_volatility=0.1, max_leverage=2.0),
]
_REGIME = sleeves.SleeveRule(
    method="risk_parity",
    regime=sleeves.RegimeSpec(state_column="vix", labels="quantile"),
)


def _same(a, b):
    if isinstance(a, dict):
        assert list(a) == list(b)
        for key in a:
            _same(a[key], b[key])
    elif isinstance(a, pd.Index):
        assert type(a) is type(b) and a.equals(b) and a.dtype == b.dtype
    elif isinstance(a, (pd.DataFrame, pd.Series)):
        assert type(a) is type(b)
        if isinstance(a, pd.DataFrame):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        else:
            pd.testing.assert_series_equal(a, b, check_exact=True)
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    elif isinstance(a, float):
        assert np.float64(a).tobytes() == np.float64(b).tobytes()
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    else:
        assert a == b


def _calls():
    frame, with_state = _frame()
    settings = dict(estimation_window=120, rebalance_every=10, n_bootstrap=40)
    out = {
        f"evaluate_{rule.method}": lambda rule=rule: walk_forward.evaluate_allocation_rule(
            frame, rule, n_trials=2, cost_bps=5, **settings
        )
        for rule in _RULES
    }
    out["evaluate_regime"] = lambda: walk_forward.evaluate_allocation_rule(
        with_state,
        _REGIME,
        n_trials=1,
        estimation_window=150,
        rebalance_every=21,
        n_bootstrap=40,
    )
    candidates = [(f"{rule.method}{i}", rule) for i, rule in enumerate(_RULES)]
    out["select"] = lambda: selection.select_allocation_rule(
        frame, candidates, n_trials=2, selection_window=60, **settings
    )
    out["select_regime"] = lambda: selection.select_allocation_rule(
        with_state,
        candidates[:2] + [("regime", _REGIME)],
        n_trials=2,
        estimation_window=150,
        rebalance_every=21,
        n_bootstrap=40,
        selection_window=63,
    )
    return out


@pytest.mark.parametrize("name", sorted(_calls()))
def test_shared_estimates_change_nothing(monkeypatch, name):
    call = _calls()[name]
    estimates = []
    original = covariance._estimate_covariance_array

    def counted(*args, **kwargs):
        estimates.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(covariance, "_estimate_covariance_array", counted)
    shared = call()
    n_shared = len(estimates)
    estimates.clear()
    for module in (selection, walk_forward):
        monkeypatch.setattr(module, "_shared_covariances", contextlib.nullcontext)
    alone = call()
    assert n_shared < len(estimates)
    _same(shared, alone)


def test_a_repeat_is_a_copy_the_caller_may_change():
    frame, _ = _frame()
    window = frame.iloc[:120]
    rule = sleeves.SleeveRule()
    with sleeves._shared_covariances():
        first, notes = sleeves._covariance_frame(window, rule, 252)
        first.iloc[0, 0] = -1.0
        notes.append("changed")
        again, again_notes = sleeves._covariance_frame(window.copy(), rule, 252)
    fresh, fresh_notes = sleeves._covariance_frame(window, rule, 252)
    pd.testing.assert_frame_equal(again, fresh, check_exact=True)
    assert again_notes == fresh_notes


def test_gapped_windows_are_estimated_each_time():
    frame, _ = _frame()
    window = frame.iloc[:120].copy()
    window.iloc[3, 1] = np.nan
    rule = sleeves.SleeveRule()
    with sleeves._shared_covariances():
        sleeves._covariance_frame(window, rule, 252)
        assert sleeves._SHARED_COVARIANCES.get() == {}
