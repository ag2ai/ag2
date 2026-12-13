# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("acp")

from acp import schema

from ag2 import Agent
from ag2.acp import ACPAgent, SessionConfig
from ag2.acp.testing import connect
from ag2.events import ModelMessage, ModelRequest, ModelResponse, TextInput
from ag2.streams.redis import RedisStorage, Serializer
from ag2.testing import TestConfig, TrackingConfig

from ._decoders import decode_text_turn

pytestmark = [pytest.mark.redis, pytest.mark.asyncio]


@pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
async def test_acp_load_and_next_prompt_replay_json_redis_history(redis_storage: RedisStorage) -> None:
    first_answer = ModelResponse(ModelMessage("first answer"))
    config = TrackingConfig(TestConfig(first_answer, "second answer", persistent=True))
    server = ACPAgent(
        Agent("assistant", config=config),
        sessions=SessionConfig(
            storage=redis_storage,
            retain_history=True,
            decode_history=decode_text_turn,
        ),
    )
    async with connect(server) as (first, _):
        sid = (await first.new_session(cwd="/tmp")).session_id
        await first.prompt(session_id=sid, prompt=[schema.TextContentBlock(type="text", text="first question")])

    async with connect(server) as (second, recorder):
        await second.load_session(session_id=sid, cwd="/tmp")
        replay = [
            (type(update), update.content.text)
            for update in recorder.updates_for(sid)
            if isinstance(update, (schema.UserMessageChunk, schema.AgentMessageChunk))
            and isinstance(update.content, schema.TextContentBlock)
        ]
        await second.prompt(session_id=sid, prompt=[schema.TextContentBlock(type="text", text="second question")])

    assert replay == [(schema.UserMessageChunk, "first question"), (schema.AgentMessageChunk, "first answer")]
    assert config.calls[1].messages == (
        ModelRequest([TextInput("first question")]),
        first_answer,
        ModelRequest([TextInput("second question")]),
    )
