# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser

import httpx2
import pytest

from ag2.config.anthropic import AnthropicConfig
from ag2.files import FilesAPI
from ag2.files.types import FileContent, FileProvider, UploadedFile


def _metadata(file_id: str = "file-011CNha8") -> dict[str, object]:
    return {
        "id": file_id,
        "type": "file",
        "filename": "output.csv",
        "mime_type": "text/csv",
        "size_bytes": 9,
        "created_at": "2025-01-01T00:00:00Z",
    }


def _files(http_client: httpx2.AsyncClient) -> FilesAPI:
    return FilesAPI(AnthropicConfig(model="test", api_key="test", http_client=http_client))


def _assert_stable(request: httpx2.Request, method: str, path: str) -> None:
    assert request.method == method
    assert request.url.path == path
    assert "beta" not in request.url.params
    assert "anthropic-beta" not in request.headers


def _upload_response(request: httpx2.Request) -> httpx2.Response:
    _assert_stable(request, "POST", "/v1/files")
    content_type = request.headers["content-type"]
    assert content_type.startswith("multipart/form-data;")
    multipart = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + request.content
    )
    [part] = list(multipart.iter_parts())
    assert part.get_param("name", header="content-disposition") == "file"
    assert part.get_filename() == "output.csv"
    assert part.get_content_type() == "text/csv"
    assert part.get_payload(decode=True) == b"red,blue\n"
    return httpx2.Response(200, json=_metadata())


@pytest.mark.asyncio
async def test_upload_sends_multipart_and_maps_metadata() -> None:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(_upload_response)) as http_client:
        result = await _files(http_client).upload(b"red,blue\n", "output.csv", purpose="analysis")

    assert result == UploadedFile(
        file_id="file-011CNha8",
        filename="output.csv",
        provider=FileProvider.ANTHROPIC,
        bytes_count=9,
        purpose="analysis",
    )
    assert result.created_at == 1735689600.0


def _read_response(request: httpx2.Request) -> httpx2.Response:
    if request.url.path.endswith("/content"):
        _assert_stable(request, "GET", "/v1/files/file-011CNha8/content")
        return httpx2.Response(200, content=b"file-data", headers={"content-type": "application/octet-stream"})
    _assert_stable(request, "GET", "/v1/files/file-011CNha8")
    return httpx2.Response(200, json=_metadata())


@pytest.mark.asyncio
async def test_read_combines_binary_download_with_file_metadata() -> None:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(_read_response)) as http_client:
        result = await _files(http_client).read("file-011CNha8")

    assert result == FileContent(name="output.csv", data=b"file-data", media_type="text/csv")


@dataclass
class FilePages:
    count: int
    cursors: list[str | None] = field(default_factory=list)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        _assert_stable(request, "GET", "/v1/files")
        self.cursors.append(request.url.params.get("page"))
        page = len(self.cursors)
        data = [_metadata(f"file-{page}")] if self.count else []
        return httpx2.Response(
            200,
            json={"data": data, "next_page": f"file-{page}" if page < self.count else None},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("page_count", [0, 1, 3])
async def test_list_follows_sdk_pages(page_count: int) -> None:
    pages = FilePages(page_count)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(pages)) as http_client:
        files = await _files(http_client).list()

    assert files == [
        UploadedFile(
            file_id=f"file-{page}",
            filename="output.csv",
            provider=FileProvider.ANTHROPIC,
            bytes_count=9,
            purpose=None,
        )
        for page in range(1, page_count + 1)
    ]
    assert [file.created_at for file in files] == [1735689600.0] * page_count
    assert pages.cursors == [None, *[f"file-{page}" for page in range(1, page_count)]]


class FileDeletes(list[httpx2.Request]):
    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.append(request)
        return httpx2.Response(200, json={"id": "file-011CNha8", "type": "file_deleted"})


@pytest.mark.asyncio
async def test_delete_uses_stable_endpoint() -> None:
    requests = FileDeletes()
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(requests)) as http_client:
        await _files(http_client).delete("file-011CNha8")

    [request] = requests
    _assert_stable(request, "DELETE", "/v1/files/file-011CNha8")
