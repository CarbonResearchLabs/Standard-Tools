"""Economic interpretation of a model's output, shared by the trading paths.

The task describes the estimator. The target says whether its output can
be used as a directional view. In particular a risk or execution forecast
can be a perfectly good regression with no directional meaning at all.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from standard_quant_tools.error import ValidationError

from .tasks import TASKS

_EXECUTION = frozenset(
    {
        "future_spread",
        "future_depth",
        "future_volume",
        "future_trade_intensity",
        "fill_probability",
        "time_to_fill",
        "future_markout",
        "adverse_selection",
    }
)
_RISK = frozenset({"future_realized_variance"})
_DIRECTION = frozenset(
    {
        "forward_return",
        "forward_direction",
        "forward_return_vol_scaled",
        "forward_return_market_neutral",
        "triple_barrier",
        "next_open_return",
        "next_open_to_close_return",
        "future_mid_return",
        "future_microprice_return",
        "next_mid_direction",
        "future_ofi",
    }
)


def prediction_contract(
    task: str,
    target_id: str | None = None,
    *,
    score_direction: str = "auto",
    proba_threshold: float = 0.5,
) -> dict[str, Any]:
    """JSON-safe description of the prediction. Does not authorize a trade."""
    if task not in TASKS:
        raise ValidationError(f"task must be one of {list(TASKS)}, got {task!r}.")
    if score_direction not in ("auto", "higher", "lower"):
        raise ValidationError("score_direction must be 'auto', 'higher' or 'lower'.")
    if not math.isfinite(proba_threshold) or not 0 < proba_threshold < 1:
        raise ValidationError("proba_threshold must be in (0, 1).")
    if target_id is not None and (
        not isinstance(target_id, str) or not target_id.strip()
    ):
        raise ValidationError("target_id must be a non-empty string when supplied.")
    kind, _, suffix = (target_id or "").partition(":")
    horizon = int(suffix) if suffix.isdecimal() else None
    if kind in _RISK:
        role = "risk"
    elif kind in _EXECUTION:
        role = "execution"
    elif task == "survival":
        role = "event"
    elif task == "ranking" or kind == "forward_return_rank":
        role = "relative"
    elif kind in _DIRECTION:
        role = "direction"
    else:
        role = "unspecified"
    return {
        "task": task,
        "target_id": target_id,
        "target_type": kind or None,
        "horizon": horizon,
        "role": role,
        "score_direction": score_direction,
        "proba_threshold": float(proba_threshold),
    }


def require_tradeable(contract: Mapping[str, Any], where: str) -> None:
    """Refuse non-directional forecasts before fetching prices or trading."""
    role = contract.get("role")
    if role in ("risk", "execution"):
        raise ValidationError(
            f"{where}: {contract.get('target_type')!r} is a {role} forecast. "
            "Use it as a risk or execution input, not as a directional position."
        )
    if role == "event" and contract.get("score_direction", "auto") == "auto":
        raise ValidationError(
            f"{where}: survival predictions are risk scores. Set score_direction="
            "'lower' for an adverse event or 'higher' for a favorable event."
        )


def trading_contract(
    task: str,
    *,
    target_id: str | None = None,
    recorded: Mapping[str, Any] | None = None,
    score_direction: str = "auto",
    proba_threshold: float = 0.5,
    where: str,
) -> dict[str, Any]:
    """Check supplied task and target against the source before interpreting scores."""
    if recorded is not None and not isinstance(recorded, Mapping):
        raise ValidationError(f"{where}: prediction_contract must be a mapping.")
    saved = recorded or {}
    if saved.get("validation_method") in ("purged_kfold", "cpcv"):
        raise ValidationError(
            f"{where}: {saved['validation_method']} can train on future observations. "
            "Use walk_forward predictions for a trading simulation."
        )
    if saved.get("task") and task != saved["task"]:
        raise ValidationError(
            f"{where}: task={task!r} conflicts with the recorded task {saved['task']!r}."
        )
    source_id = saved.get("target_id") or saved.get("target_type")
    for label in (target_id, source_id, saved.get("target_type")):
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValidationError(f"{where}: invalid prediction target metadata.")
    if (
        source_id
        and saved.get("target_type")
        and source_id.partition(":")[0] != saved["target_type"]
    ):
        raise ValidationError(
            f"{where}: recorded target_id conflicts with target_type."
        )
    if (
        target_id
        and source_id
        and (
            target_id.partition(":")[0] != source_id.partition(":")[0]
            or (":" in target_id and ":" in source_id and target_id != source_id)
        )
    ):
        raise ValidationError(
            f"{where}: target {target_id!r} conflicts with recorded target {source_id!r}."
        )
    # Older handoffs may carry only the class of forecast. A missing ID
    # must never upgrade an explicitly non-directional forecast.
    if saved.get("role") in ("risk", "execution"):
        require_tradeable(saved, where)
    if score_direction == "auto":
        score_direction = saved.get("score_direction", "auto")
    if target_id and ":" in target_id and (not source_id or ":" not in source_id):
        source_id = target_id
    result = prediction_contract(
        task,
        source_id or target_id,
        score_direction=score_direction,
        proba_threshold=proba_threshold,
    )
    require_tradeable(result, where)
    if saved.get("role") not in (None, "unspecified", result["role"]):
        raise ValidationError(
            f"{where}: recorded role conflicts with the prediction target."
        )
    horizon = saved.get("horizon")
    if horizon is not None:
        if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
            raise ValidationError(f"{where}: invalid recorded horizon.")
        if result["horizon"] not in (None, horizon):
            raise ValidationError(
                f"{where}: recorded horizon conflicts with the prediction target."
            )
        result["horizon"] = horizon
    if saved.get("validation_method") is not None:
        result["validation_method"] = saved["validation_method"]
    return result
