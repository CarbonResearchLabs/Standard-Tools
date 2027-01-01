"""Share the callable, input model and description across tool front ends."""

from __future__ import annotations

from collections.abc import Callable, Iterable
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


def tool_schemas(definitions: Iterable[ToolDefinition]) -> list[dict[str, Any]]:
    """Materialize schemas only after the runtime and category selection."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": model.model_json_schema(),
            },
        }
        for name, description, model in definitions
    ]
