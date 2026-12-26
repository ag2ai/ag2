# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config import OpenAIResponsesConfig
from ag2.tools.builtin.file_search import FileSearchTool

from ._helpers import MockAPI, ask_client


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [True, False])
@pytest.mark.parametrize("search", [True, False])
async def test_stateless_reasoning_adds_to_tool_includes(
    context: Context, responses_api: MockAPI, responses_config: OpenAIResponsesConfig, store: bool, search: bool
) -> None:
    schemas = await FileSearchTool(vector_store_ids=["vs_1"], include_results=True).schemas(context) if search else []
    await ask_client(responses_config.copy(store=store).create(), context, tools=schemas)
    body = responses_api.body
    expected = ["file_search_call.results"] if search else []
    if not store:
        expected.append("reasoning.encrypted_content")
    assert body == IsPartialDict({"store": store})
    if expected:
        assert body == IsPartialDict({"include": expected})
    else:
        assert "include" not in body
    if search:
        assert body == IsPartialDict({"tools": [{"type": "file_search", "vector_store_ids": ["vs_1"]}]})
    else:
        assert "tools" not in body
