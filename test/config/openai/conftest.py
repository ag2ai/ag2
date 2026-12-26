# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator

import httpx2
import pytest
import pytest_asyncio
from fast_depends.library.serializer import SerializerProto
from fast_depends.pydantic import PydanticSerializer

from ag2.config import OpenAIResponsesConfig

from ._helpers import MockAPI, message, response


@pytest.fixture
def serializer() -> SerializerProto:
    return PydanticSerializer()


@pytest.fixture
def responses_api() -> MockAPI:
    return MockAPI(httpx2.Response(200, json=response(message("ok"))))


@pytest_asyncio.fixture
async def responses_config(responses_api: MockAPI) -> AsyncGenerator[OpenAIResponsesConfig]:
    async with responses_api.client() as http:
        yield OpenAIResponsesConfig(model="gpt-5", api_key="test", max_retries=0, http_client=http)
