"""
Where one company stands among its peers on each metric: the peer median,
the target's percentile, a robust z-score and the gap to the median.

WHY MEDIANS AND MAD. A peer group is small -- often five to fifteen names
-- and fundamental ratios have heavy tails: one peer with near-zero
earnings has a P/E of 400 and moves a mean and a standard deviation
further than every other peer together. So the centre is the median and
the spread the median absolute deviation, scaled by 1.4826 so it matches a
standard deviation on normal data:

    peer median      m   = median of the peers' values (target excluded)
    MAD              MAD = median |x_i - m| over the peers
    robust z         z   = (x_target - m) / (1.4826 MAD)    (None if MAD = 0)
    percentile       share of the peers-plus-target set below the target,
                     ties counted half: (below + (equal - 1)/2) / (n - 1),
                     0 for the lowest and 1 for the highest; None with
                     fewer than 3 values
    relative         x_target / m - 1, only when both are positive (a
                     ratio of opposite signs has no meaning)
    favorable        with `higher_is_better`, whether the target beats the
                     median in the good direction; None at the median

THE PEER SET. With `groups` (ticker -> group, e.g. an industry), the peers
are the tickers in the target's group; without, every other ticker. A
metric value that is None or not finite is missing for that ticker and is
left out of that metric only. Fewer than 5 peers is warned: a percentile
among three names moves in steps of a third.

Refused, naming the value: an empty table, a target not in it, a target
with no group when `groups` is given, and a value that is not a number.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from standard_quant_tools.error import ValidationError

__all__ = ["compare_peers", "MAD_SCALE"]

#: 1 / Phi^-1(0.75): makes the MAD a consistent estimator of sigma.
MAD_SCALE = 1.4826


def _number(value: Any, ticker: str, metric: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValidationError(
            f"table[{ticker!r}][{metric!r}]={value!r} is a bool, not a number."
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"table[{ticker!r}][{metric!r}]={value!r} is not a number; pass a "
            "float or None for missing.",
            exc,
        ) from exc
    return number if math.isfinite(number) else None


def _percentile(target: float, values: List[float]) -> float:
    below = sum(1 for x in values if x < target)
    equal = sum(1 for x in values if x == target)  # includes the target
    return (below + (equal - 1) / 2.0) / (len(values) - 1)


def compare_peers(
    table: Dict[str, Dict[str, Optional[float]]],
    target: str,
    groups: Optional[Dict[str, str]] = None,
    higher_is_better: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """
    The target's standing among its peers on every metric in `table`
    (ticker -> {metric: value}).

    Returns ``{"target", "group", "peers", "metrics": {metric: {"target",
    "peer_median", "peer_count", "percentile", "robust_z", "relative"[,
    "favorable"]}}, "warnings"}``.
    """
    if not isinstance(table, dict) or not table:
        raise ValidationError(
            f"table={table!r} is empty or not a dict; pass ticker -> "
            "{metric: value}."
        )
    if target not in table:
        known = sorted(table)[:10]
        raise ValidationError(
            f"target={target!r} is not in the table; its tickers include "
            f"{known}. Add the target's row or fix the ticker."
        )
    for ticker, row in table.items():
        if not isinstance(row, dict):
            raise ValidationError(
                f"table[{ticker!r}] is a {type(row).__name__}, not a dict of "
                "metric -> value."
            )

    warnings: List[str] = []
    group = None
    if groups is not None:
        if target not in groups:
            raise ValidationError(
                f"target={target!r} has no entry in groups; add its group, or "
                "pass groups=None to compare against every other ticker."
            )
        group = groups[target]
        peers = [t for t in table if t != target and groups.get(t) == group]
        unmapped = [t for t in table if t != target and t not in groups]
        if unmapped:
            warnings.append(
                f"{len(unmapped)} ticker(s) have no group and are not peers: "
                f"{sorted(unmapped)[:10]}."
            )
    else:
        peers = [t for t in table if t != target]
    if len(peers) < 5:
        warnings.append(
            f"only {len(peers)} peer(s): medians and percentiles over so few "
            "names are coarse (a percentile moves in steps of 1/n)."
        )

    metrics_order: List[str] = []
    for ticker in [target] + peers:
        for metric in table[ticker]:
            if metric not in metrics_order:
                metrics_order.append(metric)

    hib = dict(higher_is_better or {})
    for metric in hib:
        if metric not in metrics_order:
            warnings.append(
                f"higher_is_better names {metric!r}, which no ticker in the "
                "comparison has."
            )

    metrics: Dict[str, Dict[str, Any]] = {}
    for metric in metrics_order:
        x = _number(table[target].get(metric), target, metric)
        peer_values = [
            v
            for v in (_number(table[p].get(metric), p, metric) for p in peers)
            if v is not None
        ]
        median = float(np.median(peer_values)) if peer_values else None
        entry: Dict[str, Any] = {
            "target": x,
            "peer_median": median,
            "peer_count": len(peer_values),
            "percentile": None,
            "robust_z": None,
            "relative": None,
        }
        if x is None:
            warnings.append(f"{metric}: the target has no value.")
        else:
            values = peer_values + [x]
            if len(values) >= 3:
                entry["percentile"] = _percentile(x, values)
            else:
                warnings.append(
                    f"{metric}: percentile is None, only {len(values)} value(s) "
                    "with the target (needs 3)."
                )
            if median is not None:
                mad = float(np.median([abs(v - median) for v in peer_values]))
                if mad > 0.0:
                    entry["robust_z"] = (x - median) / (MAD_SCALE * mad)
                elif len(peer_values) > 0:
                    warnings.append(
                        f"{metric}: robust_z is None, the peers' MAD is 0 "
                        "(half or more share one value)."
                    )
                if x > 0.0 and median > 0.0:
                    entry["relative"] = x / median - 1.0
        if metric in hib:
            if x is None or median is None or x == median:
                entry["favorable"] = None
            else:
                entry["favorable"] = (x > median) == bool(hib[metric])
        metrics[metric] = entry

    return {
        "target": target,
        "group": group,
        "peers": peers,
        "metrics": metrics,
        "warnings": warnings,
    }
