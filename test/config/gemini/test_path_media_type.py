# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from dirty_equals import IsOneOf, IsPartialDict
from fast_depends.pydantic import PydanticSerializer
from google.genai import types

from ag2 import Context
from ag2.events import ImageInput, ModelRequest

from ._helpers import GeminiAPI, candidate


@pytest.mark.asyncio
async def test_explicit_path_media_type_reaches_sdk_request(api: GeminiAPI, context: Context, tmp_path: Path) -> None:
    path = tmp_path / "download.jpg"
    path.write_bytes(b"image")
    api.reply(candidate(types.Part(text="ok")))

    response = await api.config.create()(
        [ModelRequest([ImageInput(path=path, media_type="image/png")])],
        context,
        tools=(),
        response_schema=None,
        serializer=PydanticSerializer(),
    )

    [request] = api.requests
    assert json.loads(request.content) == IsPartialDict({
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "inlineData": IsOneOf(
                            {"data": "aW1hZ2U=", "mimeType": "image/png"},
                            {"data": "aW1hZ2U=", "mime_type": "image/png"},
                        )
                    }
                ],
            }
        ]
    })
    assert response.content == "ok"
