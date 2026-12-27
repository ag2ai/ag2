# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config.anthropic.mappers import tool_to_api
from ag2.exceptions import UnsupportedToolError
from ag2.tools import FileSearchTool, GoogleMapsTool, ImageGenerationTool, ShellTool, Skill, SkillsTool, XSearchTool
from ag2.tools.builtin.retrieval import RetrievalTool
from ag2.tools.tool import Tool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool,name",
    [
        (ImageGenerationTool(), "image_generation"),
        (ShellTool(), "shell"),
        (XSearchTool(), "x_search"),
        (RetrievalTool("kb_123"), "retrieval"),
        (FileSearchTool(vector_store_ids=["vs_1"]), "file_search"),
        (GoogleMapsTool(), "google_maps"),
        pytest.param(SkillsTool("pptx", "xlsx"), "skills", id="skills-default"),
        pytest.param(
            SkillsTool(Skill("pptx", version="20251013"), Skill("xlsx", version="latest")),
            "skills",
            id="skills-versioned",
        ),
    ],
)
async def test_unsupported_standalone_tool(context: Context, tool: Tool, name: str) -> None:
    [schema] = await tool.schemas(context)

    with pytest.raises(UnsupportedToolError, match=f"`{name}`.*`anthropic`"):
        tool_to_api(schema)
