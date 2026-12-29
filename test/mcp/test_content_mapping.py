# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import base64
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

import pytest
from mcp.types import BlobResourceContents, TextContent

from ag2 import Agent
from ag2.events import BinaryResult, ModelMessage, ModelResponse
from ag2.mcp import MCPServer
from ag2.mcp.mappers import to_structured_dict
from ag2.mcp.testing import connect
from ag2.testing import TestConfig

_IMG = b"\x89PNG\r\n\x1a\n"
_AUDIO = b"RIFFxxxxWAVE"
_BLOB = b"%PDF-1.4 binary"


def _replying(response: ModelResponse) -> Agent:
    """An agent whose one turn is ``response``, files and all."""
    return Agent("maker", config=TestConfig(response))


@pytest.mark.asyncio
class TestContentMapping:
    async def test_image_file_maps_to_image_content(self) -> None:
        response = ModelResponse(
            message=ModelMessage("here is the image"),
            files=[BinaryResult(_IMG, metadata={"media_type": "image/png"})],
        )
        server = MCPServer(_replying(response))

        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "draw"})

        image = next(c for c in result.content if c.type == "image")
        assert image.mime_type == "image/png"
        assert base64.b64decode(image.data) == _IMG
        assert any(c.type == "text" and c.text == "here is the image" for c in result.content)

    async def test_audio_file_maps_to_audio_content(self) -> None:
        response = ModelResponse(
            message=ModelMessage(""),
            files=[BinaryResult(_AUDIO, metadata={"media_type": "audio/wav"})],
        )
        server = MCPServer(_replying(response))

        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "speak"})

        audio = next(c for c in result.content if c.type == "audio")
        assert audio.mime_type == "audio/wav"
        assert base64.b64decode(audio.data) == _AUDIO

    async def test_missing_media_type_defaults_to_image(self) -> None:
        # No media-type key in metadata -> _media_type falls back to the default.
        response = ModelResponse(message=ModelMessage(""), files=[BinaryResult(_IMG, metadata={})])
        server = MCPServer(_replying(response))

        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "draw"})

        image = next(c for c in result.content if c.type == "image")
        assert image.mime_type == "image/png"
        assert base64.b64decode(image.data) == _IMG

    async def test_other_blob_maps_to_embedded_resource(self) -> None:
        response = ModelResponse(
            message=ModelMessage(""),
            files=[BinaryResult(_BLOB, metadata={"media_type": "application/pdf", "filename": "doc.pdf"})],
        )
        server = MCPServer(_replying(response))

        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "write"})

        resource = next(c.resource for c in result.content if c.type == "resource")
        assert isinstance(resource, BlobResourceContents)
        assert resource.mime_type == "application/pdf"
        assert base64.b64decode(resource.blob) == _BLOB

    @pytest.mark.parametrize("filename", ["my report.pdf", "a#b?.pdf", "dir/a b.pdf", "résumé.pdf"])
    async def test_embedded_resource_uri_keeps_filename_intact(self, filename: str) -> None:
        response = ModelResponse(
            message=ModelMessage(""),
            files=[BinaryResult(_BLOB, metadata={"media_type": "application/pdf", "filename": filename})],
        )
        server = MCPServer(_replying(response))

        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "write"})

        resource = next(c.resource for c in result.content if c.type == "resource")
        uri = str(resource.uri)
        parts = urlsplit(uri)
        assert (parts.scheme, parts.query, parts.fragment) == ("resource", "", "")
        assert " " not in uri
        assert unquote(parts.netloc) == filename

    async def test_empty_reply_maps_to_single_empty_text(self) -> None:
        server = MCPServer(_replying(ModelResponse(message=None)), sessions=False)

        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "go"})

        assert not result.is_error
        assert result.content == [TextContent(type="text", text="")]


def test_to_structured_dict_variants() -> None:
    @dataclass
    class Point:
        x: int
        y: str

    assert to_structured_dict(Point(1, "a")) == {"x": 1, "y": "a"}  # dataclass -> dict
    assert to_structured_dict({"k": 1}) == {"k": 1}  # dict passthrough
    assert to_structured_dict(42) is None  # scalar -> None
    assert to_structured_dict([1, 2]) is None  # list -> None
