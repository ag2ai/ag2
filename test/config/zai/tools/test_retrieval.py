# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config.zai.mappers import tool_to_api
from ag2.tools.builtin import RetrievalTool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template", [None, "Use {{ knowledge }} to answer {{ question }}."], ids=["default", "template"]
)
async def test_retrieval(context: Context, template: str | None) -> None:
    tool = RetrievalTool("kb_123", prompt_template=template)

    [schema] = await tool.schemas(context)

    expected = {"knowledge_id": "kb_123"}
    if template is not None:
        expected["prompt_template"] = template
    assert tool_to_api(schema) == {"type": "retrieval", "retrieval": expected}
