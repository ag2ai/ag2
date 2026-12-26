# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio

from ag2.config import XAIConfig

from ._helpers import ChatServer, serve


@pytest.fixture
def chat_server() -> ChatServer:
    return ChatServer()


@pytest_asyncio.fixture
async def xai_config(chat_server: ChatServer) -> AsyncGenerator[XAIConfig]:
    async with serve(chat_server.handler()) as address:
        yield XAIConfig(model="grok-4-fast", api_key="test", api_host=address)
