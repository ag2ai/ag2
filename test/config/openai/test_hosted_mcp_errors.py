# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context, ToolResult
from ag2.config.openai.events import OpenAIServerToolResultEvent
from ag2.tools.builtin.mcp_server import MCP_SERVER_TOOL_NAME

from ._helpers import events_of, results


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        {"type": "mcp_protocol_error", "code": -32601, "message": "same words"},
        {"type": "mcp_tool_execution_error", "content": "same words"},
        {"type": "mcp_tool_execution_error", "content": [{"type": "text", "text": "the repository does not exist"}]},
        {"type": "http_error", "code": 503, "message": "same words"},
    ],
    ids=["protocol", "execution-string", "execution-parts", "http"],
)
async def test_failed_call_preserves_discriminator_and_arm_fields(context: Context, error: dict[str, object]) -> None:
    call = {
        "id": "mcp_err",
        "type": "mcp_call",
        "name": "ask_question",
        "server_label": "deepwiki",
        "arguments": "{}",
        "status": "failed",
        "error": error,
    }
    events = await events_of(context, call)
    assert results(events) == [
        OpenAIServerToolResultEvent(
            parent_id="mcp_err",
            name=MCP_SERVER_TOOL_NAME,
            result=ToolResult(
                metadata={"server_label": "deepwiki", "tool": "ask_question", "status": "failed", "error": error}
            ),
        )
    ]
