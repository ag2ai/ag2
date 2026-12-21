# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

import httpx2
import pytest
from dirty_equals import IsPartialDict
from fast_depends.use import SerializerCls

from ag2 import Context, ToolResult
from ag2.config.anthropic import AnthropicConfig
from ag2.config.anthropic.mappers import extract_skills_for_container, tool_to_api
from ag2.events import BuiltinToolResultEvent, FileIdInput, ModelRequest, TextInput
from ag2.exceptions import UnsupportedToolError
from ag2.tools import Skill, SkillsTool, WebSearchTool


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_skills_return_generated_file(context: Context, streaming: bool) -> None:
    tool_call = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "bash_code_execution", "input": {}}
    tool_result = {
        "type": "bash_code_execution_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": {
            "type": "bash_code_execution_result",
            "content": [{"type": "bash_code_execution_output", "file_id": "file_generated"}],
            "return_code": 0,
            "stdout": "",
            "stderr": "",
        },
    }
    message: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5",
        "content": [tool_call, tool_result],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if not streaming:
            return httpx2.Response(200, json=message)
        events = [
            {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}},
            {"type": "content_block_start", "index": 0, "content_block": tool_call},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": tool_result},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", streaming=streaming, http_client=http_client)
        await config.create()(
            messages=[ModelRequest([TextInput("Make a spreadsheet")])],
            context=context,
            tools=await SkillsTool("xlsx").schemas(context),
            response_schema=None,
            serializer=SerializerCls,
        )

    [request] = requests
    assert json.loads(request.content) == IsPartialDict({
        "container": {"skills": [{"type": "anthropic", "skill_id": "xlsx", "version": "latest"}]},
        "tools": [{"type": "code_execution_20250825", "name": "code_execution"}],
    })
    results = [
        event.result for event in await context.stream.history.get_events() if isinstance(event, BuiltinToolResultEvent)
    ]
    assert results == [ToolResult(FileIdInput(file_id="file_generated"), metadata={"return_code": 0})]


@pytest.mark.asyncio
async def test_extract_skills_strings(context: Context) -> None:
    t = SkillsTool("pptx", "xlsx")
    [schema] = await t.schemas(context)

    result = extract_skills_for_container([schema])

    assert result == [
        {"type": "anthropic", "skill_id": "pptx", "version": "latest"},
        {"type": "anthropic", "skill_id": "xlsx", "version": "latest"},
    ]


@pytest.mark.asyncio
async def test_extract_skills_with_version(context: Context) -> None:
    t = SkillsTool(Skill("pptx", version="20251013"), Skill("xlsx", version="latest"))
    [schema] = await t.schemas(context)

    result = extract_skills_for_container([schema])

    assert result == [
        {"type": "anthropic", "skill_id": "pptx", "version": "20251013"},
        {"type": "anthropic", "skill_id": "xlsx", "version": "latest"},
    ]


@pytest.mark.asyncio
async def test_extract_skills_no_skills_schema(context: Context) -> None:
    """Filter must return an empty list for non-Skills schemas.

    Guards against the filter accidentally capturing unrelated tools
    (e.g. WebSearch) when new tool types are added to the codebase.
    """
    ws = WebSearchTool()
    [ws_schema] = await ws.schemas(context)

    result = extract_skills_for_container([ws_schema])

    assert result == []


@pytest.mark.asyncio
async def test_tool_to_api_raises_for_skills_schema(context: Context) -> None:
    """SkillsToolSchema must NOT reach tool_to_api.

    Skills are sent via the `container.skills` request field, not the
    `tools[]` array. The client filters SkillsToolSchema out before calling
    tool_to_api; this test ensures tool_to_api fails loudly if the filter
    ever regresses, instead of silently producing a broken API request.
    """
    t = SkillsTool("pptx")
    [schema] = await t.schemas(context)

    with pytest.raises(UnsupportedToolError):
        tool_to_api(schema)
