# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from time import time
from typing import Literal

import httpx2
import pytest

from ag2.config import OpenAICompletionsConfig, OpenAIResponsesConfig
from ag2.files import FilesAPI
from ag2.files.types import FileContent, FileProvider, UploadedFile

from ._helpers import MockAPI


def _file(index: int, purpose: str = "assistants", created_at: int | str | None = 1700000000) -> dict[str, object]:
    return {
        "id": f"file-{index}",
        "object": "file",
        "filename": f"{index}.txt",
        "bytes": index,
        "purpose": purpose,
        "created_at": created_at,
        "status": "processed",
    }


def _uploaded(index: int, purpose: str = "assistants") -> UploadedFile:
    return UploadedFile(
        file_id=f"file-{index}",
        filename=f"{index}.txt",
        provider=FileProvider.OPENAI,
        bytes_count=index,
        purpose=purpose,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("config_type", [OpenAICompletionsConfig, OpenAIResponsesConfig])
class TestFiles:
    @pytest.mark.parametrize("page_count", [0, 1, 3])
    async def test_list_follows_sdk_pages(
        self, config_type: type[OpenAICompletionsConfig] | type[OpenAIResponsesConfig], page_count: int
    ) -> None:
        api = MockAPI(
            *(
                httpx2.Response(
                    200,
                    json={
                        "object": "list",
                        "data": [_file(page)] if page_count else [],
                        "has_more": page < page_count,
                        "last_id": f"file-{page}" if page_count else None,
                    },
                )
                for page in range(1, max(page_count, 1) + 1)
            )
        )
        async with api.client() as http:
            files = await FilesAPI(config_type(model="test", api_key="test", http_client=http)).list()
        assert files == [_uploaded(page) for page in range(1, page_count + 1)]
        assert [f.created_at for f in files] == [1700000000.0] * page_count
        assert [(request.method, request.url.path, dict(request.url.params)) for request in api.requests] == [
            ("GET", "/v1/files", {}),
            *[("GET", "/v1/files", {"after": f"file-{page}"}) for page in range(1, page_count)],
        ]

    async def test_list_normalizes_timestamps_from_compatible_servers(
        self, config_type: type[OpenAICompletionsConfig] | type[OpenAIResponsesConfig]
    ) -> None:
        data = [
            _file(1, created_at=None),
            _file(2, "fine-tune", created_at="  "),
            _file(3, created_at="1700000000.5"),
            _file(4, created_at="2025-01-01T00:00:00Z"),
        ]
        api = MockAPI(httpx2.Response(200, json={"object": "list", "data": data, "has_more": False}))
        before = time()
        async with api.client() as http:
            files = await config_type(model="test", api_key="test", http_client=http).create_files_client().list()
        after = time()
        assert files == [_uploaded(1), _uploaded(2, "fine-tune"), _uploaded(3), _uploaded(4)]
        missing, blank, numeric, iso = [f.created_at for f in files]
        assert before <= missing <= after
        assert before <= blank <= after
        assert (numeric, iso) == (1700000000.5, 1735689600.0)

    @pytest.mark.parametrize("purpose", [None, "assistants", "fine-tune"])
    async def test_upload_multipart(
        self,
        config_type: type[OpenAICompletionsConfig] | type[OpenAIResponsesConfig],
        purpose: Literal["assistants", "fine-tune"] | None,
    ) -> None:
        expected = purpose or "assistants"
        api = MockAPI(httpx2.Response(200, json=_file(4, expected)))
        async with api.client() as http:
            client = config_type(model="test", api_key="test", http_client=http).create_files_client()
            result = await client.upload(b"data", "4.txt", purpose)
        [request] = api.requests
        assert (request.method, request.url.path) == ("POST", "/v1/files")
        assert b'name="file"; filename="4.txt"' in request.content
        assert b"\r\n\r\ndata\r\n" in request.content
        assert f'name="purpose"\r\n\r\n{expected}\r\n'.encode() in request.content
        assert result == _uploaded(4, expected)
        assert result.created_at == 1700000000.0

    async def test_read(self, config_type: type[OpenAICompletionsConfig] | type[OpenAIResponsesConfig]) -> None:
        api = MockAPI(
            httpx2.Response(200, content=b"data", headers={"content-type": "application/octet-stream"}),
            httpx2.Response(200, json=_file(4)),
        )
        async with api.client() as http:
            result = await FilesAPI(config_type(model="test", api_key="test", http_client=http)).read("file-4")
        assert result == FileContent(name="4.txt", data=b"data")
        assert [(r.method, r.url.path) for r in api.requests] == [
            ("GET", "/v1/files/file-4/content"),
            ("GET", "/v1/files/file-4"),
        ]

    async def test_delete(self, config_type: type[OpenAICompletionsConfig] | type[OpenAIResponsesConfig]) -> None:
        api = MockAPI(httpx2.Response(200, json={"id": "file-4", "object": "file", "deleted": True}))
        async with api.client() as http:
            await FilesAPI(config_type(model="test", api_key="test", http_client=http)).delete("file-4")
        assert [(r.method, r.url.path) for r in api.requests] == [("DELETE", "/v1/files/file-4")]
