"""Exercise MCP startup, scoped workflows and persisted results entirely in process."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

import anyio
import pandas as pd
import pytest
from mcp import ClientSession, types
from mcp.shared.memory import create_client_server_memory_streams
from pydantic import ValidationError

from standard_quant_tools.agent.runtimes import all_runtimes, handoff
from standard_quant_tools.agent.runtimes.allocation.selection_tools import (
    SelectAllocationRuleInput,
)
from standard_quant_tools.mcp import server
from standard_quant_tools.mcp.config import ServerConfig
from standard_quant_tools.modeling import artifacts
from standard_quant_tools.modeling.dataset.integrity import (
    DATA_HASH_VERSION,
    panel_data_hash,
)


@pytest.fixture(autouse=True)
def private_stores(tmp_path, monkeypatch):
    for name in ("RUNS", "AUDIT", "CACHE"):
        monkeypatch.setenv(f"SQT_{name}_DIR", str(tmp_path / name.lower()))
    monkeypatch.setenv("SQT_EXTERNAL_DIRS", str(tmp_path))
    monkeypatch.setenv("SQT_AUDIT_ENABLED", "1")
    monkeypatch.setenv("SQT_AUDIT_FAIL_CLOSED", "1")
    monkeypatch.setenv("SQT_MCP_TOKEN", "")


def test_stdio_conversion_and_audit_lookup_share_the_returned_request_id(
    monkeypatch, capsys
):
    """Replace the stdio pipes only. Keep the MCP client and server loops."""
    signals = {
        "stock": {"2025-03-03": -1, "2025-03-04": 0},
        "bond": {"2025-03-04": 1, "2025-03-05": -1},
    }
    source = handoff.publish(signals, "signal_panel", "inputs", "positions")
    arguments = {
        "ref": source,
        "to_kind": "score_panel",
        "run_id": "outputs",
        "name": "scores",
    }
    records = []

    async def client(streams):
        async with ClientSession(*streams) as session:
            info = await session.initialize()
            assert info.server_info.name == server.SERVER_NAME
            assert info.capabilities.tools is not None
            assert info.capabilities.resources is not None
            result = await session.call_tool("convert_reference", arguments)
            assert not result.is_error, result.content
            output = result.structured_content
            assert output["source_ref"] == source
            assert output["kind"] == "score_panel"
            assert (output["rows"], output["entities"]) == (3, 2)
            assert "magnitude" in " ".join(output["notes"])
            assert handoff.resolve(output["ref"], expect="score_panel") == signals
            assert handoff.resolve(source, expect="signal_panel") == signals
            request_id = result.meta["request_id"]
            resource = await session.read_resource(f"sqt://audit/{request_id}")
            record = json.loads(resource.contents[0].text)
            assert record["request_id"] == request_id
            records.append(record)

    @asynccontextmanager
    async def pipes():
        with anyio.fail_after(15):
            async with create_client_server_memory_streams() as (local, remote):
                async with anyio.create_task_group() as group:
                    group.start_soon(client, local)
                    yield remote

    monkeypatch.setattr(server, "stdio_server", pipes)
    server.main(["--runtime", "meta"])
    assert capsys.readouterr().out == ""
    (record,) = records
    assert record["tool_name"] == "convert_reference"
    assert record["input"]["ref"] == source


def test_http_cli_forwards_bind_and_scope_without_exposing_token(monkeypatch, capsys):
    pytest.importorskip("uvicorn")
    from starlette.testclient import TestClient

    from standard_quant_tools.mcp import http

    launched = []

    def serve(app, **kwargs):
        launched.append((app, kwargs))

    monkeypatch.setattr(http.uvicorn, "run", serve)
    token = "fixture-token-for-mcp"
    monkeypatch.setenv("SQT_MCP_TOKEN", token)
    server.main(
        [
            "--runtime",
            "meta",
            "--transport",
            "http",
            "--port",
            "8127",
            "--path",
            "analysis/",
            "--stateless",
        ]
    )
    ((app, settings),) = launched
    assert (settings["host"], settings["port"]) == ("127.0.0.1", 8127)
    assert settings["access_log"] is False
    with TestClient(app) as client:
        health = client.get("/healthz").json()
        assert health["stateless"] is True
        assert health["categories"] == ["discovery", "provenance"]
        assert client.post("/analysis").status_code == 401
    output = capsys.readouterr()
    assert output.out == ""
    assert token not in output.err
    assert "http://127.0.0.1:8127/analysis" in output.err
    assert f'tools exposed     : {health["tools"]}' in output.err
    assert health["tools"] > 0


def test_budget_cli_reports_each_tool_once_in_both_tables(capsys):
    server.main(["--print-budget"])
    output = capsys.readouterr()
    assert output.out == ""
    tables = {"runtime": {}, "category": {}}
    for line in output.err.splitlines():
        fields = line.split()
        if fields[1:2] == ["tools"]:
            table = tables[fields[0]]
        elif len(fields) == 4:
            name, *numbers = fields
            count, size, tokens = (int(n.replace(",", "")) for n in numbers)
            assert name not in table and tokens == size // 4
            table[name] = (count, size)
    total = tables["runtime"].pop("all")
    runtimes = all_runtimes()
    assert {name: row[0] for name, row in tables["runtime"].items()} == {
        name: len(runtime.dispatch_table) for name, runtime in runtimes.items()
    }
    for table in tables.values():
        counts, sizes = zip(*table.values())
        assert (sum(counts), sum(sizes)) == total
        assert list(sizes) == sorted(sizes, reverse=True)


def test_prompt_requires_arguments_and_names_only_missing_categories():
    handlers = server.StandardToolsServer(ServerConfig(categories=("screener",)))

    def prompt(name, **arguments):
        params = types.GetPromptRequestParams(name=name, arguments=arguments)
        return anyio.run(handlers.get_prompt, None, params)

    with pytest.raises(ValueError, match="unknown prompt"):
        prompt("nonexistent")
    with pytest.raises(ValueError, match="criteria"):
        prompt("screen_and_backtest", universe="ABC")
    result = prompt("screen_and_backtest", universe="ABC", criteria="low turnover")
    (message,) = result.messages
    assert message.role == "user"
    warning, body = message.content.text.split("\n\n", 1)
    assert "backtest_execution" in warning and "screener" not in warning
    assert "ABC" in body and "low turnover" in body


def test_dataset_metadata_verifies_the_same_panel_served_as_an_artifact():
    panel = pd.DataFrame({"x": [2.5, float("nan")]}, index=pd.Index([3, 5], name="bar"))
    dataset = "ds_example"
    metadata = {
        "dataset_id": dataset,
        "rows": len(panel),
        "data_hash": panel_data_hash(panel),
        "data_hash_version": DATA_HASH_VERSION,
    }
    artifacts.save_artifact(panel, dataset, "panel")
    artifacts.save_json(artifacts.run_dir(dataset), "dataset_meta", metadata)
    handlers = server.StandardToolsServer(ServerConfig(categories=("provenance",)))

    def read(path):
        params = types.ReadResourceRequestParams(uri=f"sqt://{path}")
        result = anyio.run(handlers.read_resource, None, params)
        (contents,) = result.contents
        assert contents.mime_type == "application/json"
        return json.loads(contents.text)

    assert read(f"dataset/{dataset}") == metadata
    assert (
        read(f"artifact/{dataset}/panel")
        == read(f"artifact/{dataset}/panel.parquet")
        == {
            "run_id": dataset,
            "artifact": "panel.parquet",
            "rows": 2,
            "columns": ["x"],
            "records": [{"bar": 3, "x": 2.5}, {"bar": 5, "x": None}],
        }
    )
    panel.iloc[0, 0] = 9.0
    artifacts.save_artifact(panel, dataset, "panel", overwrite=True)
    with pytest.raises(ValueError, match="hash"):
        read(f"dataset/{dataset}")
    with pytest.raises(ValueError, match="No decision record"):
        read("audit/nonexistent")


def test_allocation_candidate_budgets_reach_the_rule_and_errors_name_the_candidate():
    def select(budget):
        return SelectAllocationRuleInput(
            n_trials=2,
            returns={"stock": {"2025-03-03": 0.01}, "bond": {"2025-03-03": 0.02}},
            candidates=[
                {"method": "equal"},
                {"method": "risk_parity", "risk_budgets": budget},
            ],
        )

    shares = {"stock": 0.75, "bond": 0.25}
    assert select(shares).candidates[1].to_rule().risk_budgets == shares
    assert select(None).candidates[1].to_rule().risk_budgets is None
    for value in (0, -0.5, float("inf"), float("nan")):
        with pytest.raises(ValidationError) as exc:
            select({**shares, "bond": value})
        (error,) = exc.value.errors()
        assert error["loc"] == ("candidates", 1, "risk_budgets")
        assert "bond" in error["msg"] and "finite and positive" in error["msg"]
