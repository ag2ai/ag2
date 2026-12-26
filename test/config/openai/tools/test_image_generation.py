# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config.openai.mappers import tool_to_responses_api
from ag2.tools import ImageGenerationTool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "options"),
    [
        (ImageGenerationTool(), {}),
        (ImageGenerationTool(quality="high"), {"quality": "high"}),
        (ImageGenerationTool(size="1536x1024"), {"size": "1536x1024"}),
        (ImageGenerationTool(background="transparent"), {"background": "transparent"}),
        (ImageGenerationTool(output_format="webp"), {"output_format": "webp"}),
        (ImageGenerationTool(output_format="gif"), {"output_format": "gif"}),
        (ImageGenerationTool(output_format="svg"), {"output_format": "svg"}),
        (
            ImageGenerationTool(output_format="jpeg", output_compression=75),
            {"output_format": "jpeg", "output_compression": 75},
        ),
        (ImageGenerationTool(partial_images=2), {"partial_images": 2}),
        (
            ImageGenerationTool(
                quality="medium", size="1024x1024", background="opaque", output_format="png", partial_images=1
            ),
            {
                "quality": "medium",
                "size": "1024x1024",
                "background": "opaque",
                "output_format": "png",
                "partial_images": 1,
            },
        ),
    ],
    ids=[
        "defaults",
        "quality",
        "size",
        "background",
        "webp",
        "gif",
        "svg",
        "jpeg-compression",
        "partial-images",
        "combined",
    ],
)
async def test_responses_image_generation(
    context: Context, tool: ImageGenerationTool, options: dict[str, object]
) -> None:
    [schema] = await tool.schemas(context)
    assert tool_to_responses_api(schema) == {"type": "image_generation", **options}
