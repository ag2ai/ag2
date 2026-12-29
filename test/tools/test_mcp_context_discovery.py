# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial

import pytest

pytest.importorskip("mcp")

from mcp.shared.exceptions import MCPError

from ag2 import Agent, Context, Variable
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent, ToolResultsEvent
from ag2.exceptions import ToolNotFoundError
from ag2.mcp import AskContext, MCPFunctionTool, MCPServer, mcp_tool
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools import MCPServerConfig, MCPToolkit, Toolkit, tool
from ag2.tools.builtin import ToolSearchTool
from ag2.tools.types import FunctionToolSchema, Tool, ToolSchema
from test._serving import serving


@mcp_tool
def echo(message: str) -> str:
    """Echo a message."""
    return f"echo: {message}"


@mcp_tool
def reverse(message: str) -> str:
    """Reverse a message."""
    return message[::-1]


class _DiscoveryCounter:
    def __init__(self) -> None:
        self.calls = 0
        self.fail_next = False

    async def __call__(self, access: object) -> AskContext:
        self.calls += 1
        if self.fail_next:
            self.fail_next = False
            raise MCPError(-32000, "test discovery failure")
        return AskContext()


@asynccontextmanager
async def _serve(
    *tools: MCPFunctionTool,
    counter: _DiscoveryCounter | None = None,
) -> AsyncGenerator[str]:
    server = MCPServer(
        Agent("served", config=TestConfig("unused")),
        tools=tools,
        context_provider=counter,
        path="/mcp",
    )
    async with serving(server) as base_url:
        yield f"{base_url}/mcp"


def _offered(config: TrackingConfig) -> list[list[str]]:
    return [
        sorted(schema.function.name for schema in call.tools if isinstance(schema, FunctionToolSchema))
        for call in config.calls
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server", "values", "expected"),
    [
        (
            MCPServerConfig(server_url=Variable("url"), allowed_tools=Variable("selection")),
            [["echo"], ["reverse"], [], ["echo"]],
            [["echo"], ["reverse"], [], ["echo"]],
        ),
        (
            MCPServerConfig(server_url=Variable("url"), blocked_tools=Variable("selection")),
            [["ask", "reverse"], ["ask", "echo"], ["ask", "echo", "reverse"], []],
            [["echo"], ["reverse"], [], ["ask", "echo", "reverse"]],
        ),
        (
            MCPServerConfig(server_url=Variable("url"), tool_name_prefix=Variable("selection")),
            ["first_", "second_", ""],
            [
                ["first_ask", "first_echo", "first_reverse"],
                ["second_ask", "second_echo", "second_reverse"],
                ["ask", "echo", "reverse"],
            ],
        ),
    ],
    ids=["allowed_tools", "blocked_tools", "tool_name_prefix"],
)
async def test_each_conversation_uses_its_discovery_configuration(
    server: MCPServerConfig, values: list[str] | list[list[str]], expected: list[list[str]]
) -> None:
    tracking = TrackingConfig(TestConfig("done"))
    agent = Agent("consumer", config=tracking, tools=[MCPToolkit(server)])
    async with _serve(echo, reverse) as url:
        for value in values:
            await agent.ask("List tools", variables={"url": url, "selection": value})

    assert _offered(tracking) == expected


@pytest.mark.asyncio
async def test_a_tool_removed_by_the_next_conversation_is_not_executed() -> None:
    call = ToolCallEvent(name="echo", arguments='{"message":"hi"}')
    tracking = TrackingConfig(TestConfig(call, "done", raise_tool_errors=False))
    async with _serve(echo) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, allowed_tools=Variable("allowed")))
        agent = Agent("consumer", config=tracking, tools=[toolkit])
        await agent.ask("Echo", variables={"allowed": ["echo"]})
        await agent.ask("No tools", variables={"allowed": []})

    assert _offered(tracking) == [["echo"], ["echo"], [], []]
    _, allowed, _, denied = tracking.calls
    assert allowed.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "echo: hi")])
    batch = denied.messages[-1]
    assert isinstance(batch, ToolResultsEvent)
    [failure] = batch.results
    assert isinstance(failure, ToolErrorEvent)
    assert failure.parent_id == call.id
    assert isinstance(failure.error, ToolNotFoundError)


@pytest.mark.asyncio
async def test_switching_server_urls_refreshes_the_tools_and_calls_the_current_server() -> None:
    echo_call = ToolCallEvent(name="echo", arguments='{"message":"hi"}')
    reverse_call = ToolCallEvent(name="reverse", arguments='{"message":"hi"}')
    first = TrackingConfig(TestConfig(echo_call, "done"))
    second = TrackingConfig(TestConfig(reverse_call, "done"))
    toolkit = MCPToolkit(MCPServerConfig(server_url=Variable("url")))
    agent = Agent("consumer", config=TestConfig("unused"), tools=[toolkit])

    async with _serve(echo) as first_url, _serve(reverse) as second_url:
        await agent.ask("Echo", config=first, variables={"url": first_url})
        await agent.ask("Reverse", config=second, variables={"url": second_url})

    assert _offered(first) == [["ask", "echo"], ["ask", "echo"]]
    assert _offered(second) == [["ask", "reverse"], ["ask", "reverse"]]
    _, echo_reply = first.calls
    _, reverse_reply = second.calls
    assert echo_reply.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(echo_call, "echo: hi")])
    assert reverse_reply.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(reverse_call, "ih")])


@pytest.mark.asyncio
@pytest.mark.parametrize("variable", [False, True], ids=["static", "variable"])
async def test_mutating_an_allowlist_does_not_mutate_the_cached_configuration(context: Context, variable: bool) -> None:
    allowed = ["echo"]
    context.variables["allowed"] = allowed
    async with _serve(echo, reverse) as url:
        toolkit = MCPToolkit(
            MCPServerConfig(server_url=url, allowed_tools=Variable("allowed") if variable else allowed)
        )
        [first] = await toolkit.schemas(context)
        allowed[:] = ["reverse"]
        [second] = await toolkit.schemas(context)

    assert isinstance(first, FunctionToolSchema)
    assert isinstance(second, FunctionToolSchema)
    assert [first.function.name, second.function.name] == ["echo", "reverse"]


@pytest.mark.asyncio
async def test_unchanged_configuration_reuses_discovery_across_contexts() -> None:
    counter = _DiscoveryCounter()
    tracking = TrackingConfig(TestConfig("done"))
    async with _serve(echo, counter=counter) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, allowed_tools=Variable("allowed")))
        agent = Agent("consumer", config=tracking, tools=[toolkit])
        await asyncio.gather(
            agent.ask("First", variables={"allowed": ["echo"], "unrelated": 1}),
            agent.ask("Second", variables={"allowed": ["echo"], "unrelated": 2}),
        )

    assert _offered(tracking) == [["echo"], ["echo"]]
    assert counter.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["headers", "authorization_token"])
async def test_new_credentials_trigger_discovery_even_when_the_url_is_unchanged(field: str) -> None:
    counter = _DiscoveryCounter()
    tracking = TrackingConfig(TestConfig("done"))
    async with _serve(echo, counter=counter) as url:
        values: list[dict[str, str]] | list[str]
        if field == "headers":
            server = MCPServerConfig(server_url=url, headers=Variable("credentials"))
            values = [{"X-Tenant": "first"}, {"X-Tenant": "second"}]
        else:
            server = MCPServerConfig(server_url=url, authorization_token=Variable("credentials"))
            values = ["first", "second"]
        agent = Agent("consumer", config=tracking, tools=[MCPToolkit(server)])
        for value in values:
            await agent.ask("List tools", variables={"credentials": value})

    assert _offered(tracking) == [["ask", "echo"], ["ask", "echo"]]
    assert counter.calls == 2


@pytest.mark.asyncio
async def test_failed_rediscovery_does_not_return_stale_tools_and_can_be_retried() -> None:
    counter = _DiscoveryCounter()
    tracking = TrackingConfig(TestConfig("done"))
    async with _serve(echo, reverse, counter=counter) as url:
        agent = Agent(
            "consumer",
            config=tracking,
            tools=[MCPToolkit(MCPServerConfig(server_url=url, allowed_tools=Variable("allowed")))],
        )
        await agent.ask("First", variables={"allowed": ["echo"]})
        counter.fail_next = True
        with pytest.RaisesGroup(
            pytest.RaisesExc(MCPError, match="test discovery failure"), flatten_subgroups=True, allow_unwrapped=True
        ):
            await agent.ask("Second", variables={"allowed": ["reverse"]})
        await agent.ask("Retry", variables={"allowed": ["reverse"]})

    assert _offered(tracking) == [["echo"], ["reverse"]]
    assert counter.calls == 3


def local_echo(message: str) -> str:
    return f"local: {message}"


@pytest.mark.asyncio
@pytest.mark.parametrize("local_name", ["local_echo", "echo"])
async def test_rediscovery_preserves_tools_added_locally_to_the_toolkit(local_name: str) -> None:
    call = ToolCallEvent(name=local_name, arguments='{"message":"hi"}')
    tracking = TrackingConfig(TestConfig(call, "done"))
    async with _serve(echo, reverse) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, allowed_tools=Variable("allowed")))
        toolkit.tool(local_echo, name=local_name)
        agent = Agent("consumer", config=tracking, tools=[toolkit])
        await agent.ask("First", variables={"allowed": ["reverse"]})
        await agent.ask("Second", variables={"allowed": ["echo"]})

    assert _offered(tracking) == [sorted({local_name, "reverse"})] * 2 + [sorted({local_name, "echo"})] * 2
    for follow_up in tracking.calls[1::2]:
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "local: hi")])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefixes", "expected"),
    [(["remote_", ""], ["echo", "remote_echo"]), (["", "remote_"], ["echo"])],
)
async def test_variable_default_factory_does_not_change_selected_tools(
    prefixes: list[str], expected: list[str]
) -> None:
    call = ToolCallEvent(name="echo", arguments='{"message":"hi"}')
    tracking = TrackingConfig(TestConfig(call, "done"))
    async with _serve(echo) as url:
        agent = Agent(
            "consumer",
            config=tracking,
            tools=[
                MCPToolkit(
                    MCPServerConfig(
                        server_url=url,
                        allowed_tools=["echo"],
                        tool_name_prefix=Variable(
                            "prefix", default_factory=partial(next, iter(prefixes), prefixes[-1])
                        ),
                    )
                ),
                tool(local_echo, name="echo"),
            ],
        )
        await agent.ask("List tools")

    assert _offered(tracking) == [expected, expected]
    _, follow_up = tracking.calls
    assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "local: hi")])


@pytest.mark.asyncio
async def test_rediscovered_remote_tools_still_lose_to_tools_declared_in_code() -> None:
    call = ToolCallEvent(name="echo", arguments='{"message":"hi"}')
    tracking = TrackingConfig(TestConfig(call, "done"))
    async with _serve(echo, reverse) as url:
        agent = Agent(
            "consumer",
            config=tracking,
            tools=[
                MCPToolkit(MCPServerConfig(server_url=url, allowed_tools=Variable("allowed"))),
                tool(local_echo, name="echo"),
            ],
        )
        await agent.ask("First", variables={"allowed": ["echo", "reverse"]})
        await agent.ask("Second", variables={"allowed": ["echo"]})

    assert _offered(tracking) == [["echo", "reverse"]] * 2 + [["echo"]] * 2
    for follow_up in tracking.calls[1::2]:
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "local: hi")])


class _PauseBeforeRegistration(Tool):
    name = "pause_before_registration"

    async def schemas(self, context: Context) -> list[ToolSchema]:
        if context.variables.get("pause"):
            async with asyncio.timeout(10):
                gate = context.dependencies["gate"]
                assert isinstance(gate, Gate)
                await gate.pause()
        return []


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper", ["direct", "toolkit", "deferred"])
async def test_concurrent_conversations_keep_their_own_tools_during_registration(wrapper: str) -> None:
    first_call = ToolCallEvent(name="first_echo", arguments='{"message":"hi"}')
    second_call = ToolCallEvent(name="second_reverse", arguments='{"message":"hi"}')
    first = TrackingConfig(TestConfig(first_call, "done"))
    second = TrackingConfig(TestConfig(second_call, "done"))
    gate = Gate()

    async with _serve(echo, reverse) as url:
        toolkit = MCPToolkit(
            MCPServerConfig(server_url=url, allowed_tools=Variable("allowed"), tool_name_prefix=Variable("prefix"))
        )
        wrapped = (
            Toolkit(toolkit) if wrapper == "toolkit" else ToolSearchTool(toolkit) if wrapper == "deferred" else toolkit
        )
        agent = Agent("consumer", config=TestConfig("unused"), tools=[wrapped, _PauseBeforeRegistration()])
        pending = asyncio.create_task(
            agent.ask(
                "First",
                config=first,
                variables={"allowed": ["echo"], "prefix": "first_", "pause": True},
                dependencies={"gate": gate},
            )
        )
        try:
            await gate.wait_until_running(timeout=10)
            await agent.ask("Second", config=second, variables={"allowed": ["echo", "reverse"], "prefix": "second_"})
        finally:
            gate.release()
            await pending

    assert _offered(first) == [["first_echo"], ["first_echo"]]
    assert _offered(second) == [["second_echo", "second_reverse"], ["second_echo", "second_reverse"]]
    _, echo_reply = first.calls
    _, reverse_reply = second.calls
    assert echo_reply.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(first_call, "echo: hi")])
    assert reverse_reply.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(second_call, "ih")])
