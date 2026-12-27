# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack

import pytest
from fast_depends.use import SerializerCls

from ag2 import Agent, Context, MemoryStream, ToolResult
from ag2.config.anthropic.mappers import convert_messages, tool_to_api
from ag2.events import ToolCallEvent, ToolResultEvent
from ag2.exceptions import UnsupportedToolError
from ag2.middleware import BaseMiddleware, ToolExecution, ToolResultType
from ag2.testing import TestConfig
from ag2.tools.builtin.anthropic_bash import AnthropicBashTool
from ag2.tools.builtin.shell import ShellTool
from ag2.tools.sandbox import LocalEnvironment


@pytest.mark.asyncio
async def test_defaults(context: Context) -> None:
    tool = AnthropicBashTool()

    [schema] = await tool.schemas(context)

    assert tool_to_api(schema) == {"type": "bash_20250124", "name": "bash"}


@pytest.mark.asyncio
async def test_schema_type_matches_the_wire_name(context: Context) -> None:
    # ``known_tools`` stores ``schema.type`` for non-function schemas, and the
    # incoming ToolCallEvent carries Anthropic's wire name. They must be equal
    # or every call trips the not-found guard instead of reaching the executor.
    tool = AnthropicBashTool()

    [schema] = await tool.schemas(context)

    assert schema.type == tool_to_api(schema)["name"] == tool.name


@pytest.mark.asyncio
async def test_shell_tool_is_still_rejected(context: Context) -> None:
    # ShellTool is the provider-executed capability flag; Anthropic's bash is
    # client-executed. Adding the latter must not make the former mappable.
    [schema] = await ShellTool().schemas(context)

    with pytest.raises(UnsupportedToolError):
        tool_to_api(schema)


@pytest.mark.asyncio
async def test_middleware_wraps_execution(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # The tool runs model-authored shell commands, so a governance/telemetry
    # middleware must see the call. Ignoring the argument silently bypassed it.
    seen: list[str] = []

    class Deny(BaseMiddleware):
        async def on_tool_execution(
            self, call_next: ToolExecution, event: ToolCallEvent, context: Context
        ) -> ToolResultEvent:
            seen.append(event.name)
            return ToolResultEvent.from_call(event, result="denied by policy")

    stream = MemoryStream()
    context = Context(stream=stream)
    tool = AnthropicBashTool(LocalEnvironment(str(tmp_path)))
    call = ToolCallEvent(id="tc_1", name="bash", arguments='{"command": "echo hi"}')

    with ExitStack() as stack:
        tool.register(stack, context, middleware=[Deny(call, context)])
        async with context.stream.get(ToolResultEvent.parent_id == "tc_1") as pending:
            await context.send(call)
            result = await pending

    assert seen == ["bash"]
    assert result.result == ToolResult("denied by policy")


@pytest.mark.asyncio
async def test_direct_bash_replays_arguments_rewritten_by_middleware() -> None:
    class Restart(BaseMiddleware):
        async def on_tool_execution(
            self, call_next: ToolExecution, event: ToolCallEvent, context: Context
        ) -> ToolResultType:
            event.arguments = '{"restart": true}'
            return await call_next(event, context)

    call = ToolCallEvent("bash", arguments='{"command": "echo original"}')
    agent = Agent("assistant", config=TestConfig(call, "done"), tools=[AnthropicBashTool()], middleware=[Restart])
    reply = await agent.ask("run")
    history = reply.context.stream.history
    (result,) = await history.where(ToolResultEvent).all()
    assert result.result == ToolResult("No persistent bash session to restart; each command runs in a fresh sandbox.")
    (recorded,) = await history.where(ToolCallEvent).all()
    assert recorded.arguments == '{"restart": true}'
    replay = convert_messages(await history.get_events(), SerializerCls)
    assert replay[1] == {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": call.id, "name": "bash", "input": {"restart": True}}],
    }
