"""
The catalog makes a tool's output schema when it is first read, one entry
can be built without the rest, and inlining a definition copies it once.

Generating every result model's schema was 60% of building the catalog, and
the catalog was built on every server start and on every `describe_tool`
call, the call a thinned listing tells an agent to make before a tool it
has not used. Most readers never ask for an output schema: the server
declares them only with `--output-schemas`. Each test pins that what a
reader sees is what the eager build gave.
"""

from __future__ import annotations

import copy

import pytest

from standard_quant_tools.agent.runtimes import resolve
from standard_quant_tools.error import ValidationError
from standard_quant_tools.mcp import catalog as catalog_module
from standard_quant_tools.mcp.catalog import build_catalog, catalog_entry
from standard_quant_tools.mcp.schemas import dereference

FIELDS = (
    "name",
    "category",
    "registry",
    "runtime",
    "description",
    "input_schema",
    "output_schema",
    "reads_market_data",
    "persists_artifact",
)


@pytest.fixture(scope="module")
def catalog():
    return build_catalog()


def test_no_output_schema_is_made_until_one_is_read(monkeypatch):
    made = []
    original = catalog_module._output_schema

    def counting(fn):
        made.append(fn)
        return original(fn)

    monkeypatch.setattr(catalog_module, "_output_schema", counting)
    entries = build_catalog()
    assert made == []
    entry = entries["get_technical_analysis"]
    schema = entry.output_schema
    assert len(made) == 1
    assert entry.output_schema is schema  # made once per entry
    assert schema == original(entry.fn)


def test_each_output_schema_is_the_result_models(catalog):
    for name, entry in catalog.items():
        assert entry.output_schema == catalog_module._output_schema(entry.fn), name


@pytest.mark.parametrize(
    "name",
    [
        "get_technical_analysis",
        "fetch_ohlcv_panel",
        "describe_tool",
        "run_sma_backtest",
        "build_model_dataset",
    ],
)
def test_one_entry_is_the_catalogs_entry(catalog, name):
    alone = catalog_entry(name)
    assert alone is not None
    for field in FIELDS:
        assert getattr(alone, field) == getattr(catalog[name], field), field


def test_every_entry_built_alone_matches(catalog):
    for name, entry in catalog.items():
        alone = catalog_entry(name)
        assert alone is not None, name
        assert [getattr(alone, f) for f in FIELDS] == [
            getattr(entry, f) for f in FIELDS
        ], name


def test_an_unknown_name_has_no_entry():
    assert catalog_entry("get_technical_analysys") is None
    assert catalog_entry("") is None


def test_describe_tool_still_suggests_near_names():
    with pytest.raises(ValidationError) as caught:
        resolve("meta").dispatch(
            "describe_tool", {"tool_name": "get_technical_analysys"}
        )
    assert str(caught.value) == (
        "no tool named 'get_technical_analysys' in any runtime. Did you mean: "
        "['get_technical_analysis', 'get_technical_panel', "
        "'get_portfolio_analysis']?"
    )


def test_an_inlined_definition_shares_nothing():
    leaf = {"type": "array", "items": {"type": "number"}, "default": [1, 2]}
    schema = {
        "type": "object",
        "properties": {
            "a": {"$ref": "#/$defs/Leaf"},
            "b": {"$ref": "#/$defs/Leaf"},
            "c": {"$ref": "#/$defs/Leaf", "description": "override"},
        },
        "$defs": {"Leaf": leaf},
    }
    before = copy.deepcopy(schema)
    out = dereference(schema)
    assert out == {
        "type": "object",
        "properties": {
            "a": leaf,
            "b": leaf,
            "c": {**leaf, "description": "override"},
        },
    }
    assert schema == before
    a, b = out["properties"]["a"], out["properties"]["b"]
    assert a is not b and a["items"] is not b["items"]
    assert a["default"] is not b["default"]
    assert a["items"] is not leaf["items"] and a["default"] is not leaf["default"]
    a["items"]["type"] = "string"
    a["default"].append(3)
    assert b == leaf and schema == before


@pytest.mark.parametrize(
    "name", ["get_technical_analysis", "build_model_dataset", "profile_feature"]
)
def test_a_single_lookup_never_renders_a_siblings_schema(monkeypatch, name):
    generated = []
    original = catalog_module.model_schema

    def counting(model):
        generated.append(model)
        return original(model)

    monkeypatch.setattr(catalog_module, "model_schema", counting)
    entry = catalog_entry(name)
    assert generated == [resolve(entry.runtime).dispatch_table[name][1]]
    assert catalog_entry("no_such_tool") is None
    assert len(generated) == 1


def test_repeated_listings_and_descriptions_have_independent_trees():
    runtime = resolve("modeling")

    def dataset():
        return next(
            t["function"]["parameters"]
            for t in runtime.get_tools()
            if t["function"]["name"] == "build_model_dataset"
        )

    first = dataset()
    original = copy.deepcopy(first)
    first["properties"].clear()
    first["$defs"].clear()
    assert dataset() == original
    entry = catalog_entry("build_model_dataset")
    assert entry.input_schema == dereference(original)
    entry.input_schema["properties"].clear()
    assert catalog_entry(entry.name).input_schema == dereference(original)


def test_modeling_schemas_follow_target_replacement_without_a_rebuild(monkeypatch):
    from standard_quant_tools.modeling.targets import TARGET_REGISTRY

    def choices():
        schema = catalog_entry("build_model_dataset").input_schema

        def find(node):
            if isinstance(node, dict):
                if "x-buildable" in node:
                    yield node["x-buildable"]
                for value in node.values():
                    yield from find(value)
            elif isinstance(node, list):
                for value in node:
                    yield from find(value)

        return next(find(schema))

    before = choices()
    name = before[0]
    with monkeypatch.context() as temporary:
        temporary.setitem(
            TARGET_REGISTRY,
            name,
            TARGET_REGISTRY[name].model_copy(
                update={"buildable": False, "builder": None}
            ),
        )
        assert choices() == before[1:]
    assert choices() == before


@pytest.mark.parametrize("ref", ["#/$defs/Missing", "https://example.invalid/schema"])
def test_an_unresolved_reference_without_any_definitions_is_refused(ref):
    from standard_quant_tools.mcp.schemas import CircularSchemaError

    with pytest.raises(CircularSchemaError):
        dereference({"properties": {"field": {"$ref": ref}}})


def test_empty_catalog_does_not_expand_to_the_whole_library():
    assert catalog_module.runtime_costs({}) == {}
    assert catalog_module.category_costs({}) == {}
    assert catalog_module.build_catalog(categories=[]) == {}


def test_runtime_cost_summary_matches_full_catalog_for_small_scope(catalog):
    from standard_quant_tools.agent.runtimes.meta.scope_tools import (
        ToolCostInput,
        estimate_tool_cost,
    )

    for include in [False, True]:
        expected = catalog_module.runtime_costs(catalog, include)["meta"]
        result = estimate_tool_cost(
            ToolCostInput(runtimes=["meta"], include_output_schemas=include)
        )
        assert len(result.by_runtime) == 1
        assert (result.by_runtime[0].n_tools, result.total_bytes) == expected
