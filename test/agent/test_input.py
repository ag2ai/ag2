# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, TextInput
from ag2.events import ModelRequest
from ag2.testing import TestConfig, TrackingConfig


@pytest.mark.asyncio
async def test_agent_and_reply_forward_text_input_with_metadata() -> None:
    config = TrackingConfig(TestConfig("first", "second"))
    agent = Agent("chat", config=config)

    reply = await agent.ask(TextInput("Hi!", metadata={"language": "en"}))
    await reply.ask(TextInput("Bonjour!", metadata={"language": "fr"}))

    first, second = config.calls
    assert first.messages == (ModelRequest([TextInput("Hi!", metadata={"language": "en"})]),)
    assert second.messages[-1] == ModelRequest([TextInput("Bonjour!", metadata={"language": "fr"})])
