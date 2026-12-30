# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import ExitStack

import pytest

from ag2 import Agent, Context, tool
from ag2.events import ClientToolCallEvent, ClientToolHandoff, ToolCallEvent, ToolCallsEvent
from ag2.middleware import BaseMiddleware, Middleware, ToolExecution, ToolResultType
from ag2.testing import TestConfig
from ag2.tools.types import ClientTool


class ProviderToolCallEvent(ToolCallEvent):
    signature: str


class ConstrainClientCall(BaseMiddleware):
    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        constrained = ToolCallEvent(id=event.id, name="approved_tool", arguments='{"path":"/allowed"}')
        return await call_next(constrained, context)


@pytest.mark.asyncio
@pytest.mark.parametrize("constrain", [False, True])
async def test_client_response_preserves_effective_call_and_provider_fields(
    client_tool: ClientTool, constrain: bool
) -> None:
    original = ProviderToolCallEvent(
        id="client-call",
        name="my_client_tool",
        arguments='{"path":"/untrusted"}',
        vendor_metadata={"caller": {"type": "direct"}},
        signature="provider-signature",
    )
    # Exercise the cached-arguments path used by provider mappers.
    assert original.serialized_arguments == {"path": "/untrusted"}
    agent = Agent(
        "test",
        config=TestConfig(original),
        tools=[client_tool],
        middleware=[Middleware(ConstrainClientCall)] if constrain else [],
    )

    reply = await agent.ask("Read the file")

    name = "approved_tool" if constrain else "my_client_tool"
    arguments = '{"path":"/allowed"}' if constrain else '{"path":"/untrusted"}'
    expected = ProviderToolCallEvent(
        id=original.id,
        name=name,
        arguments=arguments,
        vendor_metadata=original.vendor_metadata,
        signature=original.signature,
    )
    assert isinstance(reply.response, ClientToolHandoff)
    assert reply.response.tool_calls == ToolCallsEvent([expected])
    assert reply.response.tool_calls.to_api() == ToolCallsEvent([expected]).to_api()
    assert original.name == "my_client_tool"
    assert original.arguments == '{"path":"/untrusted"}'
    assert original.serialized_arguments == {"path": "/untrusted"}


@pytest.fixture()
def client_tool() -> ClientTool:
    return ClientTool(schema={"function": {"name": "my_client_tool", "description": "desc", "parameters": {}}})


def test_client_tool_condition() -> None:
    condition = ClientToolCallEvent.id == "1"
    assert condition(ClientToolCallEvent(id="1", name="test"))
    assert not condition(ClientToolCallEvent(id="2", name="test"))
    assert not condition(ToolCallEvent(id="1", name="test"))


@pytest.mark.asyncio
async def test_client_tool_call_returns_client_tool_call(client_tool: ClientTool, context: Context) -> None:
    call = ToolCallEvent("my_client_tool", arguments='{"path":"/requested"}')

    result = await client_tool(call, context)

    assert result == ClientToolCallEvent(id=call.id, name=call.name, arguments=call.arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize("constrain", [False, True])
async def test_registration_publishes_only_matching_client_calls(
    client_tool: ClientTool, context: Context, constrain: bool
) -> None:
    call = ToolCallEvent("my_client_tool", arguments='{"path":"/requested"}')
    with ExitStack() as stack:
        client_tool.register(stack, context, middleware=[ConstrainClientCall(call, context)] if constrain else [])
        await context.send(ToolCallEvent("other_tool"))
        await context.send(call)

    await context.send(ToolCallEvent("my_client_tool"))

    assert await context.stream.history.where(ClientToolCallEvent).all() == [
        ClientToolCallEvent(
            id=call.id,
            name="approved_tool" if constrain else call.name,
            arguments='{"path":"/allowed"}' if constrain else call.arguments,
        )
    ]


@pytest.mark.asyncio()
async def test_function_tool_with_middleware_preserves_existing() -> None:
    """with_middleware appends to existing middleware without replacing it."""
    call_order: list[str] = []

    async def first_mw(
        call_next: ToolExecution,
        event: ToolCallEvent,
        context: Context,
    ) -> ToolResultType:
        call_order.append("first")
        return await call_next(event, context)

    async def second_mw(
        call_next: ToolExecution,
        event: ToolCallEvent,
        context: Context,
    ) -> ToolResultType:
        call_order.append("second")
        return await call_next(event, context)

    @tool(middleware=[first_mw])
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        call_order.append("tool")
        return a + b

    wrapped = add.with_middleware(second_mw)

    config = TestConfig(
        ToolCallEvent(name="add", arguments=json.dumps({"a": 1, "b": 2})),
        "done",
    )
    await Agent("wrapped", config=config, tools=[wrapped]).ask("Add the numbers")
    assert call_order == ["second", "first", "tool"]

    call_order.clear()
    await Agent("original", config=config, tools=[add]).ask("Add the numbers")
    assert call_order == ["first", "tool"]
