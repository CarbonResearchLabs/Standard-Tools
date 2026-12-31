"""Time the registered panel estimators on 15,030 observations and eight features.

    python tests/bench/bench_model_fits.py
    python tests/bench/bench_model_fits.py --bars daily.csv --repeats 5

The optional local CSV needs ts_event, symbol, high, low and close (one
positive bar per name and timestamp). The default uses seeded simulated
daily bars. Measure a warmed median, one thread, default parameters and
no network or I/O in the timed region. Labels include a five-session
return, mean future variance and the first 2% decline within ten sessions,
right-censored on day ten. These timings measure fit cost only.
"""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from standard_quant_tools.modeling.estimators.registry import (
    estimator_cost,
    get_estimator_class,
)
from standard_quant_tools.modeling.validation.ranking import (
    group_sizes,
    relevance_grades,
)

ROWS = 15_030


def _inputs(path):
    if path:
        bars = pd.read_csv(path, parse_dates=["ts_event"])
        panel = bars.pivot(
            index="ts_event", columns="symbol", values=["high", "low", "close"]
        )
        close = np.log(panel["close"])
        spread = np.log(panel["high"] / panel["low"])
    else:
        rng = np.random.default_rng(2026)
        close = pd.DataFrame(rng.normal(0.0002, 0.016, (520, 30)).cumsum(axis=0))
        spread = close.diff().abs() + rng.exponential(0.008, close.shape)
    history = [x.shift(k) for x in (close.diff(), spread) for k in range(4)]
    labels = [close.shift(-k) - close for k in range(1, 11)]
    block = np.stack([x.to_numpy() for x in history + labels], axis=2)
    dates, names = np.nonzero(np.isfinite(block).all(axis=2))
    if len(dates) < ROWS:
        raise ValueError(
            f"Need {ROWS:,} complete histories and forward windows, got {len(dates):,}."
        )
    block = block[dates[-ROWS:], names[-ROWS:]]
    return block[:, :8].copy(), block[:, 8:], dates[-ROWS:]


def run(path, repeats):
    X, forward, dates = _inputs(path)
    names = [f + (f"__lag{k}" if k else "") for f in ("ret", "range") for k in range(4)]
    y = forward[:, 4]
    variance = np.mean(np.diff(forward[:, :5], axis=1, prepend=0.0) ** 2, axis=1)
    hits = forward <= np.log(0.98)
    event = hits.any(axis=1)
    duration = np.where(event, hits.argmax(axis=1) + 1, 10)
    cases = [
        (
            "ranking",
            "listnet_linear",
            relevance_grades(y, dates),
            {"group": group_sizes(dates)},
        ),
        ("regression", "variance_log_link", variance, {}),
        ("regression", "spline", y, {}),
        ("classification", "spline", (y > 0).astype(int), {}),
        ("survival", "discrete_hazard", np.column_stack([duration, event]), {}),
        ("regression", "causal_conv", y, {"feature_names": names}),
        ("regression", "reduced_rank", forward[:, [4, 0, 9]], {}),
        ("regression", "regime_mixture", y, {}),
    ]
    with threadpool_limits(limits=1):
        for task, name, target, kwargs in cases:
            cls = get_estimator_class(task, name)
            times = []
            for _ in range(repeats + 1):
                model = cls()
                start = perf_counter()
                model.fit(X, target, **kwargs)
                times.append(perf_counter() - start)
            scores = model.predict(X)
            if scores.shape != y.shape or not np.isfinite(scores).all():
                raise ValueError(f"{name} produced invalid scores")
            cost = estimator_cost(task, name)
            print(
                f"{task:15} {name:19} {1000 * median(times[1:]):9.2f} ms  {cost.fit_cost}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", help="local long-form daily OHLC CSV")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run(args.bars, args.repeats)
