# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest

from ag2 import Context
from ag2.events import ModelResponse, Usage

from ._helpers import MockAPI, ask_client, chat_config, completion


@pytest.mark.asyncio
async def test_filtered_completion_without_choices_still_reports_usage(context: Context) -> None:
    payload = completion(choices=[], usage={"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7})
    api = MockAPI(httpx2.Response(200, json=payload))
    result = await ask_client(chat_config(api).create(), context)
    assert result == ModelResponse(usage=Usage(prompt_tokens=7, completion_tokens=0, total_tokens=7))
    assert (result.model, result.provider, result.finish_reason, result.response_id) == (
        "test-model",
        "openai",
        None,
        "chatcmpl_1",
    )
