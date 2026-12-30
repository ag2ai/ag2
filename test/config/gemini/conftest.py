# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator

import pytest_asyncio

from ._helpers import GeminiAPI


@pytest_asyncio.fixture
async def api() -> AsyncGenerator[GeminiAPI]:
    server = GeminiAPI()
    async with server.http_client:
        yield server
