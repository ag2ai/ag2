# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from xai_sdk.proto import chat_pb2

from ag2 import Context
from ag2.config.xai.mappers import tool_to_api
from ag2.tools.builtin.code_execution import CodeExecutionTool


@pytest.mark.asyncio
async def test_defaults(context: Context) -> None:
    tool = CodeExecutionTool()

    [schema] = await tool.schemas(context)

    assert tool_to_api(schema) == chat_pb2.Tool(code_execution=chat_pb2.CodeExecution())
