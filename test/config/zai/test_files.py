# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Generator
from contextlib import contextmanager
from email import policy
from email.parser import BytesParser
from functools import partial

import httpx
import pytest
from dirty_equals import IsPartialDict
from zai.core import (
    APIAuthenticationError,
    APIInternalError,
    APIReachLimitError,
    APIServerFlowExceedError,
    APIStatusError,
    APITimeoutError,
)

from ag2 import FilesAPI
from ag2.config import ZAIConfig
from ag2.config.zai.files import ZAIFilePurpose
from ag2.files.types import FileContent, FileProvider, UploadedFile
from test.config.zai._helpers import Exchange


def _multipart(request: httpx.Request) -> dict[str, tuple[str | None, bytes]]:
    header = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
    message = BytesParser(policy=policy.default).parsebytes(header + request.content)
    fields: dict[str, tuple[str | None, bytes]] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        data = part.get_payload(decode=True)
        assert isinstance(name, str) and isinstance(data, bytes)
        assert name not in fields
        fields[name] = (part.get_filename(), data)
    return fields


@pytest.mark.asyncio
class TestZAIFilesClient:
    @pytest.mark.parametrize(("purpose", "expected"), [(None, "batch"), ("batch", "batch"), ("fine-tune", "fine-tune")])
    async def test_upload_purpose_and_bytes(
        self, zai_config: ZAIConfig, exchange: Exchange, purpose: ZAIFilePurpose | None, expected: str
    ) -> None:
        exchange.responses.append(
            httpx.Response(
                200,
                json={
                    "id": "file_123",
                    "filename": "hello.jsonl",
                    "bytes": 5,
                    "purpose": expected,
                    "created_at": 123,
                },
            )
        )

        result = await zai_config.create_files_client().upload(b"hello", "hello.jsonl", purpose)

        assert result == UploadedFile(
            file_id="file_123", filename="hello.jsonl", provider=FileProvider.ZAI, bytes_count=5, purpose=expected
        )
        assert result.created_at == 123.0
        [request] = exchange.requests
        assert request.method == "POST"
        assert request.url.path.endswith("/files")
        assert request.headers["authorization"] == "Bearer test-key"
        assert _multipart(request) == {"purpose": (None, expected.encode()), "file": ("hello.jsonl", b"hello")}

    async def test_upload_retrieval_options(self, zai_config: ZAIConfig, exchange: Exchange) -> None:
        exchange.responses.append(
            httpx.Response(
                200,
                json={
                    "id": "file_123",
                    "filename": "doc.pdf",
                    "bytes": 5,
                    "purpose": "retrieval",
                    "created_at": 1,
                },
            )
        )

        result = await zai_config.create_files_client().upload(
            b"hello", "doc.pdf", "retrieval", knowledge_id="kb-123", sentence_size=256
        )

        assert result == UploadedFile(
            file_id="file_123", filename="doc.pdf", provider=FileProvider.ZAI, bytes_count=5, purpose="retrieval"
        )
        [request] = exchange.requests
        assert _multipart(request) == {
            "purpose": (None, b"retrieval"),
            "knowledge_id": (None, b"kb-123"),
            "sentence_size": (None, b"256"),
            "file": ("doc.pdf", b"hello"),
        }

    async def test_upload_rejects_a_file_without_an_id(self, zai_config: ZAIConfig, exchange: Exchange) -> None:
        exchange.responses.append(httpx.Response(200, json={"id": None, "filename": "hello.jsonl"}))

        with pytest.raises(ValueError, match="Z.AI answered with a file that has no id"):
            await zai_config.create_files_client().upload(b"hello", "hello.jsonl")

    async def test_read_and_delete_with_connection_options(self, zai_config: ZAIConfig, exchange: Exchange) -> None:
        exchange.responses.extend([
            httpx.Response(200, content=b"\x00file-bytes\xff"),
            httpx.Response(200, json={"id": "file_123", "object": "file", "deleted": True}),
        ])
        config = zai_config.copy(
            base_url="https://files.test/v4/", timeout=12, custom_headers={"x-test": "files"}, source_channel="ag2-test"
        )
        files = config.create_files_client()

        result = await files.read("file_123")
        await files.delete("file_123")

        assert result == FileContent(name=None, data=b"\x00file-bytes\xff", media_type=None)
        assert [(request.method, str(request.url)) for request in exchange.requests] == [
            ("GET", "https://files.test/v4/files/file_123/content"),
            ("DELETE", "https://files.test/v4/files/file_123"),
        ]
        for request in exchange.requests:
            assert request.extensions["timeout"] == httpx.Timeout(12).as_dict()
            assert dict(request.headers) == IsPartialDict({
                "authorization": "Bearer test-key",
                "x-test": "files",
                "x-source-channel": "ag2-test",
            })


@contextmanager
def _files_api(handler: Callable[[httpx.Request], httpx.Response]) -> Generator[FilesAPI]:
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        yield FilesAPI(ZAIConfig(model="test", api_key="test-key", max_retries=0, http_client=http_client))


def _file_list_error(request: httpx.Request, *, status_code: int) -> httpx.Response:
    purpose = request.url.params["purpose"]
    return httpx.Response(status_code, json={"error": {"code": str(status_code), "message": f"Cannot list {purpose}"}})


def _file_list_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("Timed out listing files", request=request)


def _file_list_response(
    request: httpx.Request, *, requests: list[httpx.Request], successful_purposes: tuple[str, ...], has_files: bool
) -> httpx.Response:
    requests.append(request)
    purpose = request.url.params["purpose"]
    if purpose not in successful_purposes:
        return _file_list_error(request, status_code=503)

    files = [{"id": f"file-{purpose}", "filename": "jobs.jsonl", "bytes": 12, "purpose": purpose, "created_at": 123}]
    return httpx.Response(200, json={"data": files if has_files else []})


@pytest.mark.asyncio
class TestZAIFileListing:
    @pytest.mark.parametrize(
        ("status_code", "error_type"),
        [
            (401, APIAuthenticationError),
            (429, APIReachLimitError),
            (500, APIInternalError),
            (503, APIServerFlowExceedError),
        ],
    )
    async def test_all_failed_requests_raise_sdk_error(
        self, status_code: int, error_type: type[APIStatusError], caplog: pytest.LogCaptureFixture
    ) -> None:
        handler = partial(_file_list_error, status_code=status_code)
        with _files_api(handler) as files_api, pytest.raises(error_type, match="Cannot list batch") as exc:
            await files_api.list()

        error = exc.value
        response = error.response
        assert error.status_code == status_code
        assert response.json() == {"error": {"code": str(status_code), "message": "Cannot list batch"}}
        assert caplog.records == []

    async def test_all_timed_out_requests_raise_sdk_error(self, caplog: pytest.LogCaptureFixture) -> None:
        with _files_api(_file_list_timeout) as files_api, pytest.raises(APITimeoutError):
            await files_api.list()

        assert caplog.records == []

    @pytest.mark.parametrize(
        "successful_purposes",
        [
            ("batch",),
            ("fine-tune",),
            ("voice-clone-input",),
            ("batch", "fine-tune"),
            ("batch", "voice-clone-input"),
            ("fine-tune", "voice-clone-input"),
            ("batch", "fine-tune", "voice-clone-input"),
        ],
    )
    @pytest.mark.parametrize("has_files", [False, True])
    async def test_successful_requests_return_files_and_warn_about_failed_purposes(
        self, successful_purposes: tuple[str, ...], has_files: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        requests: list[httpx.Request] = []
        handler = partial(
            _file_list_response, requests=requests, successful_purposes=successful_purposes, has_files=has_files
        )
        with _files_api(handler) as files_api, caplog.at_level("WARNING"):
            result = await files_api.list()

        assert sorted((request.method, str(request.url.params)) for request in requests) == [
            ("GET", "purpose=batch"),
            ("GET", "purpose=fine-tune"),
            ("GET", "purpose=voice-clone-input"),
        ]
        assert all(request.url.path.endswith("/files") for request in requests)
        assert result == [
            UploadedFile(
                file_id=f"file-{purpose}",
                filename="jobs.jsonl",
                provider=FileProvider.ZAI,
                bytes_count=12,
                purpose=purpose,
            )
            for purpose in successful_purposes
            if has_files
        ]
        assert [file.created_at for file in result] == ([123.0] * len(successful_purposes) if has_files else [])

        failed_purposes = {"batch", "fine-tune", "voice-clone-input"} - set(successful_purposes)
        assert len(caplog.records) == len(failed_purposes)
        for purpose in failed_purposes:
            [record] = [record for record in caplog.records if purpose in record.getMessage()]
            assert record.levelname == "WARNING"
            assert "APIServerFlowExceedError" in record.getMessage()
            assert "incomplete" in record.getMessage()

        assert "Cannot list" not in caplog.text
