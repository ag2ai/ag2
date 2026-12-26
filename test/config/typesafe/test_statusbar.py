# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_depends.pydantic import PydanticSerializer

from ag2 import TextInput
from ag2.config.typesafe.mappers import convert_state
from test.config._helpers import status_model_inputs


@pytest.mark.asyncio
@pytest.mark.parametrize("persist", [False, True])
async def test_status_follows_the_tool_result_in_typesafe(persist: bool) -> None:
    messages = await status_model_inputs(TextInput("saved"), persist=persist)

    status = {"role": "user", "content": "saved"}
    assert convert_state(messages, PydanticSerializer()) == [
        {"role": "user", "content": "start"},
        *([status] if persist else []),
        {"role": "tool", "content": "tool output"},
        status,
    ]
