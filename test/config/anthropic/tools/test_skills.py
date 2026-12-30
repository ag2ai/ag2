# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from anthropic.types import (
    BashCodeExecutionOutputBlock,
    BashCodeExecutionResultBlock,
    BashCodeExecutionToolResultBlock,
    Message,
    ServerToolUseBlock,
    Usage,
)
from dirty_equals import IsPartialDict

from ag2 import Context, ToolResult
from ag2.config.anthropic import AnthropicConfig
from ag2.config.anthropic.events import AnthropicServerToolCallObservation, AnthropicServerToolResultObservation
from ag2.config.anthropic.mappers import extract_skills_for_container
from ag2.events import FileIdInput, ModelRequest, TextInput
from ag2.tools import CodeExecutionTool, Skill, SkillsTool, WebSearchTool
from ag2.tools.schemas import ToolSchema
from test.config.anthropic._helpers import MessagesAPI, send


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("explicit_code", [False, True])
async def test_skills_return_generated_file(
    context: Context, config: AnthropicConfig, api: MessagesAPI, streaming: bool, explicit_code: bool
) -> None:
    call = ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="bash_code_execution", input={})
    result = BashCodeExecutionToolResultBlock(
        type="bash_code_execution_tool_result",
        tool_use_id=call.id,
        content=BashCodeExecutionResultBlock(
            type="bash_code_execution_result",
            content=[BashCodeExecutionOutputBlock(type="bash_code_execution_output", file_id="file_generated")],
            return_code=0,
            stdout="",
            stderr="",
        ),
    )
    api.replies.append(
        Message(
            id="msg_1",
            type="message",
            role="assistant",
            model=config.model,
            content=[call, result],
            stop_reason="end_turn",
            usage=Usage(input_tokens=1, output_tokens=1),
        )
    )
    tools: list[ToolSchema] = [*await SkillsTool("xlsx").schemas(context)]
    if explicit_code:
        tools.extend(await CodeExecutionTool(version="code_execution_20260120").schemas(context))

    response = await send(
        config.copy(streaming=streaming).create(),
        context,
        messages=[ModelRequest([TextInput("Make a spreadsheet")])],
        tools=tools,
    )

    assert api.body == IsPartialDict({
        "container": {"skills": [{"type": "anthropic", "skill_id": "xlsx", "version": "latest"}]},
        "tools": [
            {
                "type": "code_execution_20260120" if explicit_code else "code_execution_20250825",
                "name": "code_execution",
            }
        ],
    })
    assert response.message is None
    observed_call, observed_result = await context.stream.history.get_events()
    assert observed_call == AnthropicServerToolCallObservation(
        id=call.id, name="code_execution", arguments="{}", block=call
    )
    assert isinstance(observed_result, AnthropicServerToolResultObservation)
    assert (observed_result.parent_id, observed_result.name) == (call.id, "code_execution")
    assert observed_result.block == result
    assert observed_result.result == ToolResult(FileIdInput(file_id="file_generated"), metadata={"return_code": 0})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "skills,version",
    [
        (SkillsTool("pptx", "xlsx"), "latest"),
        (SkillsTool(Skill("pptx", version="20251013"), Skill("xlsx", version="latest")), "20251013"),
    ],
)
async def test_extract_skills(context: Context, skills: SkillsTool, version: str) -> None:
    [schema] = await skills.schemas(context)
    assert extract_skills_for_container([schema]) == [
        {"type": "anthropic", "skill_id": "pptx", "version": version},
        {"type": "anthropic", "skill_id": "xlsx", "version": "latest"},
    ]


@pytest.mark.asyncio
async def test_extract_skills_excludes_other_tools(context: Context) -> None:
    assert extract_skills_for_container(await WebSearchTool().schemas(context)) == []
