# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime

import pytest
from xai_sdk import tools
from xai_sdk.proto import chat_pb2

from ag2 import Context
from ag2.config.xai.mappers import tool_to_api
from ag2.tools.builtin import XSearchTool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "expected"),
    [
        pytest.param(XSearchTool(), tools.x_search(), id="defaults"),
        pytest.param(
            XSearchTool(allowed_x_handles=["xai"], enable_image_understanding=True, enable_video_understanding=False),
            tools.x_search(
                allowed_x_handles=["xai"], enable_image_understanding=True, enable_video_understanding=False
            ),
            id="allowed-handles-and-images",
        ),
        pytest.param(
            XSearchTool(excluded_x_handles=["bot"], enable_video_understanding=True),
            tools.x_search(excluded_x_handles=["bot"], enable_video_understanding=True),
            id="excluded-handles-and-video",
        ),
        pytest.param(
            XSearchTool(from_date=datetime(2025, 1, 1, tzinfo=UTC), to_date=datetime(2025, 6, 1, tzinfo=UTC)),
            tools.x_search(from_date=datetime(2025, 1, 1, tzinfo=UTC), to_date=datetime(2025, 6, 1, tzinfo=UTC)),
            id="date-range",
        ),
    ],
)
async def test_x_search(context: Context, tool: XSearchTool, expected: chat_pb2.Tool) -> None:
    [schema] = await tool.schemas(context)

    assert tool_to_api(schema) == expected
