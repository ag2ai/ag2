# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config.anthropic.mappers import tool_to_api
from ag2.tools import CodeExecutionTool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "version"),
    [
        (CodeExecutionTool(), "code_execution_20250825"),
        (CodeExecutionTool(version="code_execution_20260120"), "code_execution_20260120"),
        (CodeExecutionTool(version="code_execution_20260521"), "code_execution_20260521"),
    ],
)
async def test_code_execution_version(context: Context, tool: CodeExecutionTool, version: str) -> None:
    [schema] = await tool.schemas(context)

    assert tool_to_api(schema) == {"type": version, "name": "code_execution"}
