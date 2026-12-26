# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping

import httpx2
import pytest
from dirty_equals import IsPartialDict
from fast_depends.library.serializer import SerializerProto
from openai.types.responses import ResponseFunctionShellToolCallOutput

from ag2 import Agent, Context, MemoryStream, ToolResult, tool
from ag2.config import OpenAIResponsesConfig
from ag2.config.openai.events import OpenAIServerToolResultEvent
from ag2.config.openai.mappers import events_to_responses_input
from ag2.events import TextInput, ToolNotFoundEvent
from ag2.tools.builtin.mcp_server import MCP_SERVER_TOOL_NAME, MCPServerTool
from ag2.tools.builtin.shell import SHELL_TOOL_NAME, ContainerAutoEnvironment, ShellTool

from ._helpers import (
    MockAPI,
    ask_client,
    calls,
    config,
    events_of,
    message,
    response,
    results,
    shell_call,
    shell_output,
    streaming_config,
)


def _mcp_call() -> dict[str, object]:
    return {
        "id": "mcp_1",
        "type": "mcp_call",
        "name": "ask_question",
        "server_label": "deepwiki",
        "arguments": '{"question": "what is ag2?"}',
        "output": "an agent framework",
        "status": "completed",
    }


@tool
def note(text: str) -> str:
    """Write a note."""
    return f"noted: {text}"


@pytest.mark.asyncio
class TestHostedMcpCall:
    async def test_successful_call_has_output_and_no_error(self, context: Context) -> None:
        item = _mcp_call()
        events = await events_of(context, item)
        [call] = calls(events)
        [result] = results(events)
        assert (call.id, call.name, call.arguments) == ("mcp_1", MCP_SERVER_TOOL_NAME, item["arguments"])
        assert (result.parent_id, result.name) == ("mcp_1", MCP_SERVER_TOOL_NAME)
        assert result.result == ToolResult(
            TextInput("an agent framework"),
            metadata={"server_label": "deepwiki", "tool": "ask_question", "status": "completed"},
        )

    @pytest.mark.parametrize("failed", [False, True])
    async def test_listing(self, context: Context, failed: bool) -> None:
        listing: dict[str, object] = {"id": "mcpl_1", "type": "mcp_list_tools", "server_label": "deepwiki", "tools": []}
        if failed:
            listing["error"] = "connection refused"
        else:
            listing["tools"] = [{"name": "ask_question", "input_schema": {"type": "object"}, "description": "Ask."}]
        events = await events_of(context, listing)
        [call] = calls(events)
        [result] = results(events)
        assert (call.id, call.name, json.loads(call.arguments)) == (
            "mcpl_1",
            MCP_SERVER_TOOL_NAME,
            {"server_label": "deepwiki"},
        )
        assert (result.parent_id, result.name) == ("mcpl_1", MCP_SERVER_TOOL_NAME)
        expected = (
            {"tools": [], "error": {"type": "mcp_list_tools_error", "message": "connection refused"}}
            if failed
            else {"tools": ["ask_question"]}
        )
        assert result.result == ToolResult(metadata={"server_label": "deepwiki", **expected})


@pytest.mark.asyncio
class TestHostedShellCall:
    async def test_commands_pair_with_output(self, context: Context) -> None:
        output = shell_output()
        events = await events_of(context, shell_call(), output)
        [call] = calls(events)
        [result] = results(events)
        assert (call.id, call.name, json.loads(call.arguments)) == (
            "sh_1",
            SHELL_TOOL_NAME,
            {"commands": ["echo hi", "ls"]},
        )
        assert (result.parent_id, result.name) == ("sh_1", SHELL_TOOL_NAME)
        assert result.result == ToolResult(
            TextInput("hi\n"),
            TextInput("warning\n"),
            metadata={"commands": ["echo hi", "ls"], "status": "completed", "outputs": output["output"]},
        )

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_unmatched_output_does_not_close_a_different_call(self, context: Context, streaming: bool) -> None:
        call = shell_call()
        output = shell_output(call_id="other")
        payload = response(call, output)
        model = (
            streaming_config([
                {"type": "response.output_item.done", "sequence_number": 1, "output_index": 0, "item": call},
                {"type": "response.output_item.done", "sequence_number": 2, "output_index": 1, "item": output},
                {"type": "response.completed", "sequence_number": 3, "response": payload},
            ])
            if streaming
            else config(payload)
        )
        await ask_client(model.create(), context)
        events = list(await context.stream.history.get_events())
        assert [(c.name, c.id) for c in calls(events)] == [(SHELL_TOOL_NAME, "sh_1")]
        assert results(events) == []


def test_shell_output_alone_is_not_a_complete_tool_result() -> None:
    output = ResponseFunctionShellToolCallOutput.model_validate(shell_output())
    assert OpenAIServerToolResultEvent.from_item(output, parent_id="sh_1") is None


@pytest.mark.asyncio
class TestToolDispatch:
    async def test_hosted_calls_do_not_trigger_tool_not_found(self) -> None:
        stream = MemoryStream()
        agent = Agent(
            "hosted",
            config=config(response(_mcp_call(), shell_call(), shell_output(), message("done"))),
            tools=[
                MCPServerTool(server_url="https://example.invalid/mcp", server_label="deepwiki"),
                ShellTool(environment=ContainerAutoEnvironment()),
            ],
        )
        reply = await agent.ask("go", stream=stream)
        assert reply.body == "done"
        events = list(await stream.history.get_events())
        assert [e for e in events if isinstance(e, ToolNotFoundEvent)] == []
        assert [c.name for c in calls(events)] == [MCP_SERVER_TOOL_NAME, SHELL_TOOL_NAME]

    async def test_function_alongside_hosted_mcp_still_dispatches(self) -> None:
        function_call = {
            "id": "fc_1",
            "type": "function_call",
            "call_id": "fc_call_1",
            "name": "note",
            "arguments": '{"text": "hello"}',
            "status": "completed",
        }
        api = MockAPI(
            httpx2.Response(200, json=response(_mcp_call(), function_call)),
            httpx2.Response(200, json=response(message("done"))),
        )
        async with api.client() as http:
            model = OpenAIResponsesConfig(model="gpt-5", api_key="test", http_client=http)
            agent = Agent(
                "hosted",
                config=model,
                tools=[MCPServerTool(server_url="https://example.invalid/mcp", server_label="deepwiki"), note],
            )
            reply = await agent.ask("go")
        assert reply.body == "done"
        _, retry = api.bodies
        assert retry == IsPartialDict({
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "go"}]},
                _mcp_call(),
                {"type": "function_call", "call_id": "fc_call_1", "name": "note", "arguments": '{"text": "hello"}'},
                {"type": "function_call_output", "call_id": "fc_call_1", "output": "noted: hello"},
            ]
        })


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ([shell_call(), shell_output()], [shell_call(), shell_output()]),
        ([_mcp_call()], [_mcp_call()]),
        ([shell_call()], []),
        (
            [{**shell_call(), "created_by": "assistant"}, {**shell_output(), "created_by": "assistant"}],
            [shell_call(), shell_output()],
        ),
    ],
    ids=["shell-pair", "mcp", "unanswered-shell", "strip-output-only-fields"],
)
async def test_replay_hosted_items(
    context: Context,
    serializer: SerializerProto,
    output: list[Mapping[str, object]],
    expected: list[Mapping[str, object]],
) -> None:
    events = await events_of(context, *output)
    assert events_to_responses_input(events, serializer) == expected
