# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from google.genai import types

from ag2 import Context
from ag2.events import BinaryResult, ModelMessage, ModelResponse

from ._helpers import GeminiAPI, generate


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(("text", "image"), [(None, True), ("Here is your image:", True), ("just text", False)])
async def test_inline_images_are_returned_separately_from_text(
    api: GeminiAPI, context: Context, streaming: bool, text: str | None, image: bool
) -> None:
    png = b"\x89PNG\r\n\x1a\nfake-image-bytes"
    parts = [types.Part(text=text)] if text else []
    if image:
        parts.append(types.Part(inline_data=types.Blob(data=png, mime_type="image/png")))
    api.reply_parts(*parts, streaming=streaming)

    response = await generate(api.config.copy(model="gemini-3.1-flash-image", streaming=streaming), context)

    assert response == ModelResponse(
        message=ModelMessage(text) if text else None,
        files=[BinaryResult(png, metadata={"media_type": "image/png"})] if image else [],
    )
