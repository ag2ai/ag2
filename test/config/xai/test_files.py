# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field

import grpc
import pytest
import pytest_asyncio
from dirty_equals import IsPartialDict
from google.protobuf.timestamp_pb2 import Timestamp
from xai_sdk.proto import files_pb2

from ag2.config import XAIConfig
from ag2.files import FilesAPI
from ag2.files.types import FileContent, FileProvider, UploadedFile

from ._helpers import serve


@dataclass
class FilesServer:
    file: files_pb2.File = field(default_factory=files_pb2.File)
    pages: list[files_pb2.ListFilesResponse] = field(default_factory=list)
    uploads: list[files_pb2.UploadFileChunk] = field(default_factory=list)
    listings: list[files_pb2.ListFilesRequest] = field(default_factory=list)
    reads: list[files_pb2.RetrieveFileRequest | files_pb2.RetrieveFileContentRequest] = field(default_factory=list)
    deletes: list[files_pb2.DeleteFileRequest] = field(default_factory=list)
    metadata: dict[str, str | bytes] = field(default_factory=dict)

    def handler(self) -> grpc.GenericRpcHandler:
        return grpc.method_handlers_generic_handler(
            "xai_api.Files",
            {
                "UploadFile": grpc.stream_unary_rpc_method_handler(
                    self.upload,
                    request_deserializer=files_pb2.UploadFileChunk.FromString,
                    response_serializer=files_pb2.File.SerializeToString,
                ),
                "ListFiles": grpc.unary_unary_rpc_method_handler(
                    self.list_files,
                    request_deserializer=files_pb2.ListFilesRequest.FromString,
                    response_serializer=files_pb2.ListFilesResponse.SerializeToString,
                ),
                "RetrieveFile": grpc.unary_unary_rpc_method_handler(
                    self.retrieve,
                    request_deserializer=files_pb2.RetrieveFileRequest.FromString,
                    response_serializer=files_pb2.File.SerializeToString,
                ),
                "RetrieveFileContent": grpc.unary_stream_rpc_method_handler(
                    self.content,
                    request_deserializer=files_pb2.RetrieveFileContentRequest.FromString,
                    response_serializer=files_pb2.FileContentChunk.SerializeToString,
                ),
                "DeleteFile": grpc.unary_unary_rpc_method_handler(
                    self.delete,
                    request_deserializer=files_pb2.DeleteFileRequest.FromString,
                    response_serializer=files_pb2.DeleteFileResponse.SerializeToString,
                ),
            },
        )

    async def upload(
        self, requests: AsyncIterator[files_pb2.UploadFileChunk], context: grpc.aio.ServicerContext
    ) -> files_pb2.File:
        self.uploads = [request async for request in requests]
        return self.file

    async def list_files(
        self, request: files_pb2.ListFilesRequest, context: grpc.aio.ServicerContext
    ) -> files_pb2.ListFilesResponse:
        self.listings.append(request)
        return self.pages.pop(0)

    async def retrieve(
        self, request: files_pb2.RetrieveFileRequest, context: grpc.aio.ServicerContext
    ) -> files_pb2.File:
        self.reads.append(request)
        return self.file

    async def content(
        self, request: files_pb2.RetrieveFileContentRequest, context: grpc.aio.ServicerContext
    ) -> AsyncGenerator[files_pb2.FileContentChunk]:
        self.reads.append(request)
        yield files_pb2.FileContentChunk(data=b"file-")
        yield files_pb2.FileContentChunk(data=b"bytes")

    async def delete(
        self, request: files_pb2.DeleteFileRequest, context: grpc.aio.ServicerContext
    ) -> files_pb2.DeleteFileResponse:
        self.deletes.append(request)
        self.metadata = dict(context.invocation_metadata() or ())
        return files_pb2.DeleteFileResponse(id=request.file_id, deleted=True)


@pytest.fixture
def server() -> FilesServer:
    return FilesServer()


@pytest_asyncio.fixture
async def files(server: FilesServer) -> AsyncGenerator[FilesAPI]:
    async with serve(server.handler()) as address:
        config = XAIConfig(model="test", api_key="test", api_host=address, metadata=(("x-tenant", "acme"),))
        yield FilesAPI(config)


@pytest.mark.asyncio
class TestXAIFilesClient:
    @pytest.mark.parametrize(("seconds", "nanos"), [(0, 0), (123, 0), (1_700_000_000, 125_000_000)])
    async def test_upload_and_list_preserve_server_creation_time(
        self, files: FilesAPI, server: FilesServer, seconds: int, nanos: int
    ) -> None:
        server.file = files_pb2.File(
            id="file-1", filename="hello.txt", size=5, created_at=Timestamp(seconds=seconds, nanos=nanos)
        )
        server.pages = [files_pb2.ListFilesResponse(data=[server.file])]

        uploaded = await files.upload(b"hello", "hello.txt", purpose="assistants")
        [listed] = await files.list()

        assert server.uploads == [
            files_pb2.UploadFileChunk(init=files_pb2.UploadFileInit(name="hello.txt")),
            files_pb2.UploadFileChunk(data=b"hello"),
        ]
        assert server.listings == [files_pb2.ListFilesRequest()]
        assert uploaded == UploadedFile(
            file_id="file-1", filename="hello.txt", provider=FileProvider.XAI, bytes_count=5, purpose="assistants"
        )
        assert listed == UploadedFile(file_id="file-1", filename="hello.txt", provider=FileProvider.XAI, bytes_count=5)
        # BaseEvent equality excludes created_at.
        assert uploaded.created_at == listed.created_at == seconds + nanos / 1_000_000_000

    @pytest.mark.parametrize("page_count", [0, 3])
    async def test_list_follows_sdk_pages(self, files: FilesAPI, server: FilesServer, page_count: int) -> None:
        server.pages = [
            files_pb2.ListFilesResponse(
                data=[files_pb2.File(id=f"file-{page}", filename=f"{page}.txt", size=page)],
                pagination_token=f"page-{page + 1}" if page < page_count else "",
            )
            for page in range(1, page_count + 1)
        ] or [files_pb2.ListFilesResponse()]

        assert await files.list() == [
            UploadedFile(file_id=f"file-{page}", filename=f"{page}.txt", provider=FileProvider.XAI, bytes_count=page)
            for page in range(1, page_count + 1)
        ]
        assert server.listings == [
            files_pb2.ListFilesRequest(),
            *[files_pb2.ListFilesRequest(pagination_token=f"page-{page}") for page in range(2, page_count + 1)],
        ]

    async def test_read_joins_content_chunks_with_metadata(self, files: FilesAPI, server: FilesServer) -> None:
        server.file = files_pb2.File(id="file-1", filename="hello.txt")

        assert await files.read("file-1") == FileContent(name="hello.txt", data=b"file-bytes")
        assert server.reads == [
            files_pb2.RetrieveFileRequest(file_id="file-1"),
            files_pb2.RetrieveFileContentRequest(file_id="file-1"),
        ]

    async def test_delete_uses_configured_credentials_and_metadata(self, files: FilesAPI, server: FilesServer) -> None:
        await files.delete("file-1")

        assert server.deletes == [files_pb2.DeleteFileRequest(file_id="file-1")]
        assert server.metadata == IsPartialDict({"authorization": "Bearer test", "x-tenant": "acme"})
