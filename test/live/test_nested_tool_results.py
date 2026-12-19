# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock

import pytest
from fast_depends.pydantic import PydanticSerializer

from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "gemini"])
async def test_live_session_only_sends_outer_result(provider: str) -> None:
    pytest.importorskip("openai" if provider == "openai" else "google.genai")
    live = pytest.importorskip(f"ag2.live.{provider}")
    session = AsyncMock()
    serializer = PydanticSerializer()
    outer = ToolCallEvent("report")
    child = ToolCallEvent("lookup", outer_call_id=outer.id)
    await live._send_tool_result(session, ToolResultEvent.from_call(child, "private"), serializer)
    await live._send_tool_result(session, ToolErrorEvent.from_call(child, ValueError("private")), serializer)
    await live._send_tool_result(session, ToolResultEvent.from_call(outer, "public"), serializer)

    if provider == "openai":
        session.conversation.item.create.assert_awaited_once_with(
            item={"type": "function_call_output", "call_id": outer.id, "output": "public"}
        )
        session.response.create.assert_awaited_once_with()
    else:
        session.send_tool_response.assert_awaited_once()
        response = session.send_tool_response.await_args.kwargs["function_responses"]
        assert response.id == outer.id
        assert response.response == {"result": "public"}
