# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from ag2 import Agent, Context, Variable
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.middleware import approval_required
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MCPStdioServerConfig, MCPToolkit
from ag2.tools.types import FunctionDefinition, FunctionToolSchema
from test._helpers import ScriptedHuman


@pytest.fixture
def script() -> str:
    return str(Path(__file__).with_name("fixtures") / "mcp_context_server.py")


@pytest.mark.asyncio
async def test_tool_registered_from_stdio_mcp_server(context: Context, script: str) -> None:
    toolkit = MCPToolkit(MCPStdioServerConfig(command=sys.executable, args=[script, "ping"]))

    [schema] = await toolkit.schemas(context)

    assert isinstance(schema, FunctionToolSchema)
    assert schema.function == FunctionDefinition(
        name="ping", description="Call ping", parameters={"type": "object", "properties": {}}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["", "github_"])
async def test_allowed_and_blocked_tools_are_filtered_by_remote_name(
    context: Context, script: str, prefix: str
) -> None:
    toolkit = MCPToolkit(
        MCPStdioServerConfig(
            command=sys.executable,
            args=[script, "keep", "drop_blocked", "drop_unlisted"],
            allowed_tools=["keep", "drop_blocked"],
            blocked_tools=["drop_blocked"],
            tool_name_prefix=prefix,
        )
    )
    [schema] = await toolkit.schemas(context)

    assert isinstance(schema, FunctionToolSchema)
    assert schema.function.name == f"{prefix}keep"


@pytest.mark.asyncio
class TestToolNamePrefixVariable:
    async def test_resolved(self, script: str) -> None:
        toolkit = MCPToolkit(
            MCPStdioServerConfig(command=sys.executable, args=[script, "search"], tool_name_prefix=Variable("tenant"))
        )
        call = ToolCallEvent(name="acme_search")
        tracking = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("consumer", tools=[toolkit], config=tracking)
        await agent.ask("Search", variables={"tenant": "acme_"})

        first, follow_up = tracking.calls
        [schema] = first.tools
        assert isinstance(schema, FunctionToolSchema)
        assert schema.function.name == "acme_search"
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "called search")])

    async def test_missing_raises(self, context: Context, script: str) -> None:
        toolkit = MCPToolkit(
            MCPStdioServerConfig(command=sys.executable, args=[script, "search"], tool_name_prefix=Variable("tenant"))
        )

        with pytest.raises(KeyError, match="tenant"):
            await toolkit.schemas(context)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["args", "env", "cwd"])
@pytest.mark.parametrize("use_default_factory", [False, True], ids=["rediscovery", "pinned_default"])
async def test_stdio_calls_use_the_launch_configuration_that_advertised_the_tool(
    field: str, use_default_factory: bool, tmp_path: Path, script: str
) -> None:
    values: list[list[str] | dict[str, str] | Path]
    if field == "args":
        values = [[script, "first"], [script, "second"]]
    elif field == "env":
        values = [{"AG2_MCP_TEST_TOOL": "first"}, {"AG2_MCP_TEST_TOOL": "second"}]
    else:
        directories = [tmp_path / "first", tmp_path / "second"]
        for directory in directories:
            directory.mkdir()
        values = list(directories)

    # A second resolution in the same turn would launch a different server.
    launch = (
        Variable("launch", default_factory=partial(next, iter(values), values[-1]))
        if use_default_factory
        else Variable("launch")
    )
    config = MCPStdioServerConfig(
        command=sys.executable,
        args=launch if field == "args" else [script],
        env=launch if field == "env" else None,
        cwd=launch if field == "cwd" else None,
    )
    agent = Agent("consumer", config=TestConfig("unused"), tools=[MCPToolkit(config)])

    for name, value in zip(("first", "second"), values, strict=True):
        call = ToolCallEvent(name=name)
        tracking = TrackingConfig(TestConfig(call, "done"))
        variables = {} if use_default_factory else {"launch": value}
        await agent.ask("Call the available tool", config=tracking, variables=variables)

        first, follow_up = tracking.calls
        for turn in (first, follow_up):
            [schema] = turn.tools
            assert isinstance(schema, FunctionToolSchema)
            assert schema.function.name == name
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, f"called {name}")])


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["env", "cwd"])
async def test_always_asks_again_when_stdio_launch_changes(change: str, tmp_path: Path, script: str) -> None:
    # The explicit tool name keeps the catalog identical across both launches.
    first = MCPStdioServerConfig(command=sys.executable, args=[script, "ping"], env={"TENANT": "private-tenant"})
    second = replace(first, env={"TENANT": "other"}) if change == "env" else replace(first, cwd=tmp_path)
    human = ScriptedHuman("always")
    agent = Agent("", config=TestConfig(ToolCallEvent("ping"), "done", ToolCallEvent("ping"), "done"))

    reply = await agent.ask("Ping", tools=[MCPToolkit(first, middleware=[approval_required()])], hitl_hook=human)
    assert "private-tenant" not in str(reply.context.variables)
    human.answer = "n"
    await reply.ask("Ping again", tools=[MCPToolkit(second, middleware=[approval_required()])], hitl_hook=human)

    assert human.questions == 2


@pytest.mark.asyncio
async def test_discovered_tool_keeps_its_configuration_after_rediscovery(context: Context, script: str) -> None:
    config = MCPStdioServerConfig(command=sys.executable, args=[script, "first"])
    toolkit = MCPToolkit(config)
    await toolkit.schemas(context)
    [first_tool] = toolkit.tools
    config.args = [script, "second"]
    await toolkit.schemas(context)
    [second_tool] = toolkit.tools
    first_call = ToolCallEvent(name="first")
    second_call = ToolCallEvent(name="second")
    tracking = TrackingConfig(TestConfig([first_call, second_call], "done"))

    agent = Agent("consumer", tools=[first_tool, second_tool], config=tracking)
    await agent.ask("Call both tools")

    _, follow_up = tracking.calls
    assert follow_up.messages[-1] == ToolResultsEvent([
        ToolResultEvent.from_call(first_call, "called first"),
        ToolResultEvent.from_call(second_call, "called second"),
    ])
