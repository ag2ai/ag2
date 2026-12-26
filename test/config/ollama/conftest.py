# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator

import httpx
import pytest
import pytest_asyncio
from fast_depends.library.serializer import SerializerProto
from fast_depends.pydantic import PydanticSerializer

from ag2.config import OllamaConfig
from test.config.ollama._helpers import FakeOllama, make_chunk


@pytest.fixture
def serializer() -> SerializerProto:
    return PydanticSerializer()


@pytest.fixture
def ollama() -> FakeOllama:
    return FakeOllama(chunks=[make_chunk(content="ok", done=True)])


@pytest_asyncio.fixture
async def ollama_config(ollama: FakeOllama) -> AsyncGenerator[OllamaConfig]:
    async with httpx.AsyncClient(transport=httpx.MockTransport(ollama.handle)) as client:
        yield OllamaConfig(model="m1", http_client=client)
