# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Generator

import httpx
import pytest
from fast_depends.library.serializer import SerializerProto
from fast_depends.use import SerializerCls

from ag2.config import ZAIConfig
from test.config.zai._helpers import Exchange


@pytest.fixture
def serializer() -> SerializerProto:
    assert SerializerCls is not None
    return SerializerCls


@pytest.fixture
def exchange() -> Exchange:
    return Exchange()


@pytest.fixture
def zai_config(exchange: Exchange) -> Generator[ZAIConfig]:
    with httpx.Client(transport=httpx.MockTransport(exchange.handle)) as client:
        yield ZAIConfig(model="glm-5.2", api_key="test-key", http_client=client, max_retries=0)
