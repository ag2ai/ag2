# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from dirty_equals import IsPartialDict

from ag2.files import FilesAPI
from ag2.files.types import FileContent, FileProvider, UploadedFile

from ._helpers import GeminiAPI


def _upload_reply(api: GeminiAPI, file: dict[str, str]) -> None:
    api.responses.extend([
        httpx.Response(200, json={}, headers={"x-goog-upload-url": "https://example.test/upload"}),
        httpx.Response(200, json={"file": file}, headers={"x-goog-upload-status": "final"}),
    ])


@pytest.mark.asyncio
class TestGeminiFilesClient:
    @pytest.mark.parametrize(
        ("filename", "mime_type", "size"),
        [("recording.mp3", "audio/mpeg", 512), ("blob.unknownext", "application/octet-stream", None)],
    )
    async def test_resumable_upload(self, api: GeminiAPI, filename: str, mime_type: str, size: int | None) -> None:
        data = b"audio-data"
        file = {"name": "files/abc123", "createTime": "2025-01-01T00:00:00Z"}
        if size is not None:
            file["sizeBytes"] = str(size)
        _upload_reply(api, file)

        result = await api.config.create_files_client().upload(data, filename, purpose="analysis")

        assert result == UploadedFile(
            file_id="files/abc123",
            filename=filename,
            provider=FileProvider.GEMINI,
            bytes_count=size if size is not None else len(data),
            purpose="analysis",
            created_at=1735689600.0,
        )
        assert result.created_at == 1735689600.0
        [start, upload] = api.requests
        assert (start.method, start.url.path) == ("POST", "/upload/v1/files")
        assert json.loads(start.content) == {
            "file": {"display_name": filename, "mime_type": mime_type, "size_bytes": len(data)}
        }
        assert dict(start.headers) == IsPartialDict({
            "x-goog-upload-command": "start",
            "x-goog-upload-header-content-type": mime_type,
        })
        assert (upload.method, str(upload.url), upload.content) == ("POST", "https://example.test/upload", data)
        assert upload.headers["x-goog-upload-command"] == "upload, finalize"

    async def test_upload_rejects_a_file_without_a_name(self, api: GeminiAPI) -> None:
        _upload_reply(api, {"sizeBytes": "512"})
        with pytest.raises(ValueError, match="no resource name"):
            await api.config.create_files_client().upload(b"audio-data", "recording.mp3")

    async def test_read_downloadable(self, api: GeminiAPI) -> None:
        api.responses.extend([
            httpx.Response(
                200,
                json={
                    "name": "files/output",
                    "displayName": "video.mp4",
                    "mimeType": "video/mp4",
                    "downloadUri": "https://example.test/output",
                },
            ),
            httpx.Response(200, content=b"video-bytes"),
        ])

        assert await FilesAPI(api.config).read("files/output") == FileContent(
            name="video.mp4", data=b"video-bytes", media_type="video/mp4"
        )
        assert [(r.method, r.url.path, dict(r.url.params)) for r in api.requests] == [
            ("GET", "/v1/files/output", {}),
            ("GET", "/v1/files/output:download", {"alt": "media"}),
        ]
        assert all(r.headers["x-custom"] == "present" for r in api.requests)
        assert not api.http_client.is_closed

    async def test_read_uploaded_raises_without_downloading(self, api: GeminiAPI) -> None:
        api.responses.append(httpx.Response(200, json={"name": "files/abc123", "displayName": "doc.pdf"}))
        with pytest.raises(NotImplementedError, match="user-uploaded files"):
            await FilesAPI(api.config).read("files/abc123")
        assert [(r.method, r.url.path) for r in api.requests] == [("GET", "/v1/files/abc123")]

    async def test_delete(self, api: GeminiAPI) -> None:
        api.responses.append(httpx.Response(200, json={}))
        await FilesAPI(api.config).delete("files/output")
        [request] = api.requests
        assert (request.method, request.url.path, request.headers["x-custom"]) == (
            "DELETE",
            "/v1/files/output",
            "present",
        )
        assert not api.http_client.is_closed

    @pytest.mark.parametrize("page_count", [0, 1, 3])
    async def test_list_follows_sdk_pages(self, api: GeminiAPI, page_count: int) -> None:
        for page in range(1, max(page_count, 1) + 1):
            payload: dict[str, object] = {
                "files": [
                    {
                        "name": f"files/{page}",
                        "displayName": f"{page}.txt",
                        "sizeBytes": str(page),
                        "createTime": "2025-01-01T00:00:00Z",
                    }
                ]
                if page_count
                else []
            }
            if page < page_count:
                payload["nextPageToken"] = f"page-{page + 1}"
            api.responses.append(httpx.Response(200, json=payload))

        files = await FilesAPI(api.config.copy(api_version="v1beta")).list()

        assert files == [
            UploadedFile(
                file_id=f"files/{page}",
                filename=f"{page}.txt",
                provider=FileProvider.GEMINI,
                bytes_count=page,
                purpose=None,
                created_at=1735689600.0,
            )
            for page in range(1, page_count + 1)
        ]
        assert [f.created_at for f in files] == [1735689600.0] * page_count
        assert [(r.method, r.url.path, dict(r.url.params)) for r in api.requests] == [
            ("GET", "/v1beta/files", {}),
            *[("GET", "/v1beta/files", {"pageToken": f"page-{page + 1}"}) for page in range(1, page_count)],
        ]
        assert all(r.headers["x-custom"] == "present" for r in api.requests)
        assert not api.http_client.is_closed
