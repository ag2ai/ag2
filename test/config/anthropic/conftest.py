# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator

import httpx2
import pytest
import pytest_asyncio

from ag2.config.anthropic import AnthropicConfig
from test.config.anthropic._helpers import MessagesAPI


@pytest.fixture
def api() -> MessagesAPI:
    return MessagesAPI()


@pytest_asyncio.fixture
async def config(api: MessagesAPI) -> AsyncGenerator[AnthropicConfig]:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
        yield AnthropicConfig(model="claude-haiku-4-5", api_key="test", max_retries=0, http_client=http_client)
