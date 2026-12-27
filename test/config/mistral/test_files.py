# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncIterator

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2.config import MistralConfig
from ag2.files.types import FileContent, FileProvider, UploadedFile
from test.config.mistral._helpers import Exchange


def _file(file_id: str = "file_123", purpose: str = "ocr") -> dict[str, str | int]:
    return {
        "id": file_id,
        "object": "file",
        "filename": "hello.jsonl",
        "bytes": 5,
        "created_at": 123,
        "purpose": purpose,
        "sample_type": "instruct",
        "source": "upload",
    }


def _uploaded(file_id: str, purpose: str = "ocr") -> UploadedFile:
    return UploadedFile(
        file_id=file_id,
        filename="hello.jsonl",
        provider=FileProvider.MISTRAL,
        bytes_count=5,
        purpose=purpose,
    )


async def _download() -> AsyncIterator[bytes]:
    yield b"he"
    yield b"llo"


@pytest.mark.asyncio
class TestMistralFilesClient:
    @pytest.mark.parametrize(("purpose", "expected"), [(None, "ocr"), ("fine-tune", "fine-tune")])
    async def test_multipart_upload(
        self, mistral_config: MistralConfig, exchange: Exchange, purpose: str | None, expected: str
    ) -> None:
        exchange.responses.append(httpx2.Response(200, json=_file(purpose=expected)))
        client = mistral_config.create_files_client()

        result = await client.upload(b"hello", "hello.jsonl", purpose=purpose)

        assert result == _uploaded("file_123", expected)
        assert result.created_at == 123.0
        [request] = exchange.requests
        assert (request.method, str(request.url)) == ("POST", "https://api.mistral.ai/v1/files")
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.headers["content-type"].startswith("multipart/form-data; boundary=")
        assert f'name="purpose"\r\n\r\n{expected}\r\n'.encode() in request.content
        assert b'name="file"; filename="hello.jsonl"' in request.content
        assert b"\r\n\r\nhello\r\n" in request.content

    @pytest.mark.parametrize("media_type", ["application/jsonl", None])
    async def test_read_stream_with_optional_mimetype(
        self, mistral_config: MistralConfig, exchange: Exchange, media_type: str | None
    ) -> None:
        metadata = _file()
        if media_type:
            metadata["mimetype"] = media_type
        exchange.responses.extend([
            httpx2.Response(200, json={**metadata, "deleted": False}),
            httpx2.Response(200, content=_download(), headers={"content-type": "application/octet-stream"}),
        ])

        result = await mistral_config.create_files_client().read("file_123")

        assert result == FileContent(name="hello.jsonl", data=b"hello", media_type=media_type)
        assert [(request.method, request.url.path) for request in exchange.requests] == [
            ("GET", "/v1/files/file_123"),
            ("GET", "/v1/files/file_123/content"),
        ]

    @pytest.mark.parametrize("count", [0, 1, 100, 101])
    async def test_list_until_first_short_page(
        self, mistral_config: MistralConfig, exchange: Exchange, count: int
    ) -> None:
        files = [_file(f"file_{i}") for i in range(count)]
        for start in range(0, count + 1, 100):
            exchange.responses.append(httpx2.Response(200, json={"object": "list", "data": files[start : start + 100]}))

        result = await mistral_config.create_files_client().list()

        assert result == [_uploaded(f"file_{i}") for i in range(count)]
        assert [file.created_at for file in result] == [123.0] * count
        assert len(exchange.requests) == count // 100 + 1
        for page, request in enumerate(exchange.requests):
            assert (request.method, request.url.path) == ("GET", "/v1/files")
            assert dict(request.url.params) == IsPartialDict({"page": str(page), "page_size": "100"})

    async def test_delete_on_configured_server(self, mistral_config: MistralConfig, exchange: Exchange) -> None:
        exchange.responses.append(httpx2.Response(200, json={"id": "file_123", "object": "file", "deleted": True}))
        config = mistral_config.copy(server_url="https://files.test", timeout_ms=3200)

        await config.create_files_client().delete("file_123")

        [request] = exchange.requests
        assert (request.method, str(request.url)) == ("DELETE", "https://files.test/v1/files/file_123")
        assert request.extensions == IsPartialDict({"timeout": IsPartialDict({"read": 3.2})})
