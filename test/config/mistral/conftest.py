# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator

import httpx2
import pytest
import pytest_asyncio
from fast_depends.library.serializer import SerializerProto
from fast_depends.use import SerializerCls

from ag2.config import MistralConfig
from test.config.mistral._helpers import Exchange


@pytest.fixture
def serializer() -> SerializerProto:
    assert SerializerCls is not None
    return SerializerCls


@pytest.fixture
def exchange() -> Exchange:
    return Exchange()


@pytest_asyncio.fixture
async def mistral_config(exchange: Exchange) -> AsyncGenerator[MistralConfig]:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(exchange.handle)) as client:
        yield MistralConfig(model="mistral-small-latest", api_key="test-key", async_client=client)
