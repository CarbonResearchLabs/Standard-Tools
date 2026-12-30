"""
`has_no_dispersion` answers from the range where the standard deviation
cannot change the answer, and the EVT forecast fits its tail from the
losses and threshold it already has. Both must answer as the full
computations do, at the scales and on the inputs where they could part.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.metrics import risk_metrics, var_forecast
from standard_quant_tools.metrics.risk_metrics import (
    DISPERSION_RTOL,
    evt_tail_risk,
    has_no_dispersion,
)
from standard_quant_tools.metrics.var_forecast import forecast_var_series


def _reference(values, std=None):
    """The test with the standard deviation always computed."""
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size < 2:
        return True
    if std is None:
        std = float(np.nanstd(array, ddof=1))
    if not np.isfinite(std) or std <= 0:
        return True
    scale = float(np.nanmax(np.abs(array))) if array.size else 0.0
    return scale > 0 and float(np.ptp(array)) <= scale * DISPERSION_RTOL


def _arrays():
    rng = np.random.default_rng(3)
    out = [
        np.full(50, 0.001),
        np.full(50, -0.002),
        np.zeros(50),
        np.array([1.0]),
        np.array([]),
        np.array([1.0, np.nan, 3.0]),
        np.array([np.inf, 1.0]),
        np.array([-np.inf, -np.inf]),
        np.array([-0.0, 0.0, -0.0]),
        np.array([1e-160, 2e-160, 3e-160]),
        np.array([5e-324, 1e-323]),
        np.array([1e300, -1e300]),
        np.array([1.0, 1.0 + 2**-52]),
        rng.integers(0, 3, 30),
        [1.0, 2.0, 2.0],
        pd.Series([0.1, 0.2, 0.1]),
        np.arange(12.0).reshape(3, 4),
    ]
    for scale in (
        1e-170,
        1e-150,
        1e-141,
        1e-140,
        1e-139,
        1.0,
        1e139,
        1e140,
        1e141,
        1e155,
    ):
        out.append(rng.normal(size=20) * scale)
    for width in (1e-13, 1e-12, 1e-11):
        out.append(1.0 + rng.normal(size=20) * width)
    return out


@pytest.mark.parametrize("index", range(len(_arrays())))
@pytest.mark.parametrize("std", [None, 0.0, 1.0, float("nan")])
def test_dispersion_matches_the_full_computation(index, std):
    values = _arrays()[index]
    with warnings.catch_warnings(record=True) as fast_warnings:
        warnings.simplefilter("always")
        fast = has_no_dispersion(values, std)
    with warnings.catch_warnings(record=True) as full_warnings:
        warnings.simplefilter("always")
        full = _reference(values, std)
    assert fast is full
    assert [str(w.message) for w in fast_warnings] == [
        str(w.message) for w in full_warnings
    ]


def test_all_missing_still_warns_and_answers_true():
    with pytest.warns(RuntimeWarning):
        assert has_no_dispersion(np.array([np.nan, np.nan]))


def _series():
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2020-01-01", periods=420)
    return {
        "t": pd.Series(rng.standard_t(4, 420) * 0.01, index=dates),
        "ties": pd.Series(np.round(rng.normal(0, 0.01, 420), 3), index=dates),
        "flat_start": pd.Series(
            np.r_[np.zeros(150), rng.normal(0, 0.01, 270)], index=dates
        ),
    }


def _result(fn):
    try:
        out = fn()
    except Exception as exc:  # noqa: BLE001 -- the refusal is the result
        return type(exc).__name__, str(exc)
    frame = out.pop("forecasts")
    return frame.to_numpy().tobytes(), list(frame.index), repr(out)


@pytest.mark.parametrize("name", sorted(_series()))
@pytest.mark.parametrize("confidence,tail_fraction", [(0.99, 0.1), (0.995, 0.05)])
def test_evt_forecast_matches_the_public_tail_fit(
    monkeypatch, name, confidence, tail_fraction
):
    returns = _series()[name]

    def run():
        return forecast_var_series(
            returns,
            method="evt_garch",
            window=200,
            confidence=confidence,
            tail_fraction=tail_fraction,
            refit_every=7,
        )

    fast = _result(run)

    def through_the_public_fit(losses, threshold, confidence, tail_fraction, method):
        return evt_tail_risk(
            pd.Series(-losses), confidence=confidence, tail_fraction=tail_fraction
        )

    monkeypatch.setattr(var_forecast, "_evt_beyond", through_the_public_fit)
    assert fast == _result(run)


@pytest.mark.parametrize("method", ["pwm", "mle"])
def test_public_tail_fit_is_unchanged_by_the_split(method):
    returns = _series()["t"]
    returns.iloc[5] = np.nan
    out = evt_tail_risk(returns, confidence=0.99, tail_fraction=0.1, method=method)
    losses = -returns.dropna().to_numpy()
    threshold = float(np.percentile(losses, 90.0))
    assert out == risk_metrics._evt_beyond(losses, threshold, 0.99, 0.1, method)
