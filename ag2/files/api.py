# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from os import PathLike
from pathlib import Path
from typing import Any

from ag2.config.config import ModelConfig

from .protocol import FilesClient
from .types import FileContent, UploadedFile


class FilesAPI(FilesClient):
    __slots__ = ("_client",)

    def __init__(self, config: ModelConfig) -> None:
        self._client = config.create_files_client()

    async def upload(
        self,
        data: bytes | None = None,
        filename: str | None = None,
        purpose: str | None = None,
        *,
        path: str | PathLike[str] | None = None,
        **provider_options: Any,
    ) -> UploadedFile:
        """Upload a file to the provider.

        A leading ``~`` in ``path`` is expanded before the file is read.

        Provider-specific options can be passed as keyword arguments and are
        forwarded to the underlying client (e.g. ``knowledge_id`` for Z.AI's
        ``retrieval`` purpose). Clients ignore options they do not recognize.
        """
        if isinstance(data, str):
            raise TypeError("upload() takes the file content as bytes; pass a file path as path=...")
        if path is not None:
            p = Path(path).expanduser()
            data = p.read_bytes()
            filename = filename or p.name
        if data is None:
            raise ValueError("Either 'path' or 'data' must be provided.")
        if filename is None:
            raise ValueError("'filename' is required when using 'data' without 'path'.")
        return await self._client.upload(data, filename, purpose, **provider_options)

    async def read(self, file_id: str) -> FileContent:
        """Download file content by ID."""
        return await self._client.read(file_id)

    async def list(self) -> list[UploadedFile]:
        """List all files in the provider."""
        return await self._client.list()

    async def delete(self, file_id: str) -> None:
        """Delete a file by ID."""
        await self._client.delete(file_id)
