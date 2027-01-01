"""Share the callable, input model and description across tool front ends."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

ToolFunction = Callable[..., BaseModel]
ToolDefinition = tuple[str, str, type[BaseModel]]


def tool_registry(
    entries: Iterable[tuple[ToolFunction, str, type[BaseModel]]],
) -> tuple[list[ToolDefinition], dict[str, tuple[ToolFunction, type[BaseModel]]]]:
    """Build both public views of a registry from the same ordered entries."""
    definitions = []
    dispatch = {}
    for fn, description, model in entries:
        name = fn.__name__
        if name in dispatch:
            raise ValueError(f"Duplicate tool name {name!r} in registry.")
        definitions.append((name, description, model))
        dispatch[name] = (fn, model)
    return definitions, dispatch


@lru_cache(maxsize=1024)
def _schema_snapshot(
    generate: Callable[[], dict[str, Any]],
    validator: object,
    targets: tuple[tuple[str, bool], ...],
) -> str:
    """Store an immutable snapshot, never a dictionary exposed to callers.

    The bound generator identifies the model and any overridden method.
    The compiled validator changes when Pydantic rebuilds a class.
    Registered targets can change the advertised enum without a rebuild.
    """
    return json.dumps(generate(), separators=(",", ":"))


def model_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Return a fresh tree even when the schema was built for a prior request."""
    if not model.__module__.startswith("standard_quant_tools."):
        # Third-party models can use arbitrary state in their schema hooks.
        return model.model_json_schema()
    targets: tuple[tuple[str, bool], ...] = ()
    if model.__module__.startswith("standard_quant_tools.modeling."):
        from standard_quant_tools.modeling.targets import TARGET_REGISTRY

        # The target schema hook depends on the names and whether each
        # is buildable. A same-size replacement can change either one.
        targets = tuple((key, item.buildable) for key, item in TARGET_REGISTRY.items())
    snapshot = _schema_snapshot(
        model.model_json_schema, model.__pydantic_validator__, targets
    )
    return json.loads(snapshot)


def tool_schemas(definitions: Iterable[ToolDefinition]) -> list[dict[str, Any]]:
    """Materialize schemas only after the runtime and category selection."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": model_schema(model),
            },
        }
        for name, description, model in definitions
    ]
