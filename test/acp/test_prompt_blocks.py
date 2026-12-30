# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from itertools import repeat
from typing import Any

import acp
import pytest
from acp import schema

from ag2 import Agent
from ag2.acp.testing import ACPTurn, FakeACPConfig, FakeACPConnection, duplex_acp_config
from ag2.acp.types import ContentBlock
from ag2.events import AudioInput, DocumentInput, ImageInput, TextInput
from ag2.stream import MemoryStream


def _text(text: str) -> schema.TextContentBlock:
    return schema.TextContentBlock(type="text", text=text)


class RecordingAgent(FakeACPConnection):
    """Keep the original media blocks, not just the joined text in prompt_calls."""

    def __init__(
        self, conn: acp.Client, prompts: list[list[ContentBlock]], capabilities: schema.PromptCapabilities | None
    ) -> None:
        agent_caps = schema.AgentCapabilities(prompt_capabilities=capabilities) if capabilities else None
        super().__init__(conn, repeat(ACPTurn()), agent_capabilities=agent_caps)
        self.prompts = prompts

    async def prompt(
        self, *, session_id: str, prompt: Sequence[ContentBlock] = (), **kwargs: Any
    ) -> schema.PromptResponse:
        self.prompts.append(list(prompt))
        return await super().prompt(session_id=session_id, prompt=prompt, **kwargs)


def _recording_config(
    prompts: list[list[ContentBlock]], capabilities: schema.PromptCapabilities | None = None
) -> FakeACPConfig:
    return duplex_acp_config(lambda conn: RecordingAgent(conn, prompts, capabilities))


@pytest.mark.asyncio
async def test_the_parts_of_one_message_arrive_as_separate_blocks() -> None:
    prompts: list[list[ContentBlock]] = []
    async with _recording_config(prompts) as cfg:
        await Agent("acp", config=cfg).ask(TextInput("first"), TextInput("second"))

    assert prompts == [[_text("first"), _text("second")]]


async def _prompt_sent(capabilities: schema.PromptCapabilities | None, *inputs: Any) -> list[ContentBlock]:
    prompts: list[list[ContentBlock]] = []
    async with _recording_config(prompts, capabilities) as cfg:
        await Agent("acp", config=cfg).ask(*inputs)

    [prompt] = prompts
    return prompt


@pytest.fixture
def all_capabilities() -> schema.PromptCapabilities:
    return schema.PromptCapabilities(image=True, audio=True, embedded_context=True)


@pytest.mark.asyncio
async def test_media_the_agent_accepts_is_sent_as_its_own_block(all_capabilities: schema.PromptCapabilities) -> None:
    prompt = await _prompt_sent(
        all_capabilities,
        TextInput("look"),
        ImageInput(data=b"img", media_type="image/png"),
        AudioInput(data=b"aud", media_type="audio/wav"),
        DocumentInput(data=b"doc", media_type="application/pdf"),
    )

    assert prompt == [
        _text("look"),
        schema.ImageContentBlock(type="image", data="aW1n", mime_type="image/png"),
        schema.AudioContentBlock(type="audio", data="YXVk", mime_type="audio/wav"),
        schema.EmbeddedResourceContentBlock(
            type="resource",
            resource=schema.BlobResourceContents(blob="ZG9j", mime_type="application/pdf", uri="attachment:document"),
        ),
    ]


@pytest.mark.asyncio
async def test_media_the_agent_does_not_accept_is_named_not_dropped() -> None:
    prompt = await _prompt_sent(
        None,
        ImageInput(data=b"img", media_type="image/png"),
        AudioInput(data=b"aud", media_type="audio/wav"),
        DocumentInput(data=b"doc", media_type="application/pdf"),
    )

    assert prompt == [_text("[image]"), _text("[audio]"), _text("[document]")]


@pytest.mark.asyncio
async def test_a_url_goes_as_a_resource_link_whatever_the_agent_advertises() -> None:
    url = "https://example.com/photo.png"

    prompt = await _prompt_sent(None, ImageInput(url))

    assert prompt == [schema.ResourceContentBlock(type="resource_link", name=url, uri=url)]


@pytest.mark.asyncio
async def test_a_later_turn_sends_only_the_input_not_yet_sent() -> None:
    prompts: list[list[ContentBlock]] = []
    async with _recording_config(prompts) as cfg:
        agent = Agent("acp", config=cfg)
        stream = MemoryStream()
        await agent.ask("first", stream=stream)
        await agent.ask("second", stream=stream)

    assert prompts == [[_text("first")], [_text("second")]]


@pytest.mark.asyncio
async def test_a_turn_with_no_input_still_sends_an_empty_text_block() -> None:
    assert await _prompt_sent(None) == [_text("")]
