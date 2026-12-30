# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("mcp")
pytest.importorskip("mcp_types")

from ag2 import Agent
from ag2.events import ModelMessage, ModelRequest, ModelResponse, TextInput
from ag2.mcp import MCPServer, SessionConfig
from ag2.mcp.sessions import CONVERSATION_META_KEY
from ag2.mcp.testing import connect_modern
from ag2.streams.redis import RedisStorage, Serializer
from ag2.testing import TestConfig, TrackingConfig

from ._decoders import decode_text_turn

pytestmark = [pytest.mark.redis, pytest.mark.asyncio]


@pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
async def test_mcp_session_replays_json_redis_history(redis_storage: RedisStorage) -> None:
    first_answer = ModelResponse(ModelMessage("first answer"))
    config = TrackingConfig(TestConfig(first_answer, "second answer", persistent=True))
    server = MCPServer(
        Agent("assistant", config=config),
        sessions=SessionConfig(
            storage=redis_storage,
            decode_history=decode_text_turn,
        ),
    )

    async with connect_modern(server) as session:
        first = await session.call_tool("ask", {"message": "first question"})
        assert not first.is_error and first.meta is not None
        second = await session.call_tool(
            "ask",
            {
                "message": "second question",
                "conversation": first.meta[CONVERSATION_META_KEY],
            },
        )
        assert not second.is_error

    assert config.calls[1].messages == (
        ModelRequest([TextInput("first question")]),
        first_answer,
        ModelRequest([TextInput("second question")]),
    )
