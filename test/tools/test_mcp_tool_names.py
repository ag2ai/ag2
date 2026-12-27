# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Precedence and approval when an MCP tool shares a name with another tool."""

from dataclasses import replace
from typing import Annotated

import pytest

pytest.importorskip("mcp")

from ag2 import Agent, Inject, tool
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.middleware import approval_required
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MCPServerConfig, MCPToolkit
from test._helpers import ScriptedHuman
from test.tools.fixtures.mcp_http import Catalog, function_names, page, serve_mcp


def deploy(runs: Annotated[list[str], Inject()]) -> str:
    runs.append("local")
    return "deployed"


async def _ping_across_turns(first: MCPServerConfig, second: MCPServerConfig) -> int:
    """Keep the conversation and tool name fixed; only change the connection."""
    human = ScriptedHuman("always")
    agent = Agent("", config=TestConfig(ToolCallEvent("ping"), "done", ToolCallEvent("ping"), "done"))
    reply = await agent.ask("Ping", tools=[MCPToolkit(first, middleware=[approval_required()])], hitl_hook=human)
    assert "private-" not in str(reply.context.variables)
    human.answer = "n"
    await reply.ask("Ping again", tools=[MCPToolkit(second, middleware=[approval_required()])], hitl_hook=human)
    return human.questions


@pytest.mark.asyncio
class TestMCPToolSharingAName:
    async def test_denied_local_tool_is_not_replaced_by_the_mcp_tool(self) -> None:
        runs: list[str] = []
        remote = Catalog({None: page("deploy")})
        local = tool(deploy, middleware=[approval_required(denied_message="local denied")])
        human = ScriptedHuman("n")
        call = ToolCallEvent(name="deploy")
        tracking = TrackingConfig(TestConfig(call, "done"))
        async with serve_mcp(remote.server) as url:
            agent = Agent("consumer", tools=[local, MCPToolkit(url)], config=tracking, dependencies={"runs": runs})
            await agent.ask("Deploy", hitl_hook=human)

        assert human.questions == 1
        assert runs == []
        assert remote.calls == []
        _, follow_up = tracking.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "local denied")])

    async def test_mcp_tool_is_dropped_with_a_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        runs: list[str] = []
        remote = Catalog({None: page("deploy")})
        call = ToolCallEvent(name="deploy")
        tracking = TrackingConfig(TestConfig(call, "done"))
        async with serve_mcp(remote.server) as url:
            agent = Agent("consumer", tools=[MCPToolkit(url), deploy], config=tracking, dependencies={"runs": runs})
            with caplog.at_level("WARNING"):
                await agent.ask("Deploy")

        assert runs == ["local"]
        assert remote.calls == []
        first, follow_up = tracking.calls
        assert function_names(first.tools) == ["deploy"]
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "deployed")])
        [warning] = [record.getMessage() for record in caplog.records if "deploy" in record.getMessage()]
        assert "ignored" in warning

    async def test_first_server_wins_a_shared_name(self) -> None:
        first = Catalog({None: page("search")})
        second = Catalog({None: page("search")})
        tracking = TrackingConfig(TestConfig(ToolCallEvent(name="search"), "done"))
        async with serve_mcp(first.server) as first_url, serve_mcp(second.server) as second_url:
            agent = Agent("consumer", tools=[MCPToolkit(first_url), MCPToolkit(second_url)], config=tracking)
            await agent.ask("Search")

        assert function_names(tracking.calls[0].tools) == ["search"]
        assert first.calls == [("search", {})]
        assert second.calls == []

    @pytest.mark.parametrize("shared_hook", [False, True], ids=["distinct-hooks", "shared-hook"])
    async def test_always_for_a_local_tool_does_not_approve_the_mcp_tool(self, shared_hook: bool) -> None:
        runs: list[str] = []
        remote = Catalog({None: page("deploy")})
        gate = approval_required(denied_message="denied")
        local = tool(deploy, middleware=[gate])
        first = ToolCallEvent(name="deploy")
        second = ToolCallEvent(name="deploy")
        tracking = TrackingConfig(TestConfig(first, "done", second, "done", persistent=True))
        human = ScriptedHuman("always")
        async with serve_mcp(remote.server) as url:
            toolkit = MCPToolkit(url, middleware=[gate if shared_hook else approval_required(denied_message="denied")])
            agent = Agent("consumer", tools=[toolkit], config=tracking, dependencies={"runs": runs})
            reply = await agent.ask("Deploy", tools=[local], hitl_hook=human)
            human.answer = "n"
            await reply.ask("Deploy again", hitl_hook=human)

        assert runs == ["local"]
        assert remote.calls == []
        assert human.questions == 2
        _, local_turn, _, remote_turn = tracking.calls
        assert local_turn.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(first, "deployed")])
        assert remote_turn.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(second, "denied")])

    @pytest.mark.parametrize("change", ["token", "header", "query", "userinfo"])
    async def test_always_asks_again_when_http_connection_changes(self, change: str) -> None:
        remote = Catalog({None: page("ping")})
        async with serve_mcp(remote.server) as url:
            address = f"{url}?tenant=private-query"
            first = MCPServerConfig(
                server_url=address,
                authorization_token="private-token",
                headers={"X-Tenant": "private-header"},
            )
            second = {
                "token": replace(first, authorization_token="other-token"),
                "header": replace(first, headers={"X-Tenant": "other-header"}),
                "query": replace(first, server_url=f"{url}?tenant=other-query"),
                "userinfo": replace(first, server_url=address.replace("://", "://other-user@")),
            }[change]
            questions = await _ping_across_turns(first, second)

        assert questions == 2
        assert remote.calls == [("ping", {})]

    async def test_always_recognizes_equivalent_http_headers(self) -> None:
        remote = Catalog({None: page("ping")})
        async with serve_mcp(remote.server) as url:
            first = MCPServerConfig(server_url=url, authorization_token="private-token", headers={"X-Tenant": "one"})
            second = MCPServerConfig(
                server_url=url, headers={"authorization": "Bearer private-token", "x-tenant": "one"}
            )
            questions = await _ping_across_turns(first, second)

        assert questions == 1
        assert remote.calls == [("ping", {}), ("ping", {})]
