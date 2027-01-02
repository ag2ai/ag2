# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import base64
import os
from typing import Any
from weakref import WeakSet

import httpx

from ag2.knowledge import ChangeCallback, ChangeSubscription, KnowledgeMutationScope
from ag2.knowledge.base import _normalize
from ag2.knowledge.polling import PollingChangeWatcher


class SupabaseKnowledgeStore:
    """Store AG2 knowledge in Supabase Postgres via its Data API.

    Run the accompanying schema.sql once. Supply a server key, or a publishable
    key and a signed-in user's access token. Namespaces partition one identity's
    data. Close the store when done to release polling tasks and HTTP connections.
    """

    def __init__(
        self,
        url: str | None = None,
        key: str | None = None,
        *,
        namespace: str = "default",
        access_token: str | None = None,
        poll_interval_s: float = 0.5,
        timeout: float = 10.0,
    ) -> None:
        url = os.getenv("SUPABASE_URL") if url is None else url
        key = os.getenv("SUPABASE_KEY") if key is None else key
        if not url or not key:
            raise ValueError("Set SUPABASE_URL and SUPABASE_KEY or pass url and key.")
        for credential in (key, access_token):
            if credential is not None and (
                not credential or not credential.isascii() or not credential.isprintable() or " " in credential
            ):
                raise ValueError("Invalid Supabase credential.")
        try:
            project = httpx.URL(url)
        except httpx.InvalidURL:
            raise ValueError("Invalid Supabase project URL.") from None
        if (
            not project.host
            or project.userinfo
            or project.query
            or project.fragment
            or project.path != "/"
            or not (
                project.scheme == "https"
                or (project.scheme == "http" and project.host in {"localhost", "127.0.0.1", "::1"})
            )
        ):
            raise ValueError("Use an HTTPS Supabase project URL or a local loopback URL.")
        if not namespace.strip() or "\x00" in namespace:
            raise ValueError("A nonempty namespace without NUL is required.")
        self._url = str(project).rstrip("/") + "/rest/v1/rpc/"
        self._headers = {"apikey": key}
        # New Supabase API keys are not JWTs. Only legacy JWT keys double as bearer tokens.
        if access_token is not None or key.startswith("eyJ"):
            self._headers["Authorization"] = f"Bearer {access_token if access_token is not None else key}"
        self._namespace = namespace
        self._poll_interval_s = poll_interval_s
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._watchers: WeakSet[PollingChangeWatcher] = WeakSet()
        self._closed = False

    async def _rpc(self, operation: str, path: str, **params: object) -> Any:
        if self._closed:
            raise RuntimeError("Supabase knowledge store is closed.")
        if "\x00" in path:
            raise ValueError("A knowledge path cannot contain NUL.")
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self._url, headers=self._headers, timeout=self._timeout)
        try:
            response = await self._client.post(
                "ag2_knowledge_" + operation,
                json={"p_namespace": self._namespace, "p_path": _normalize(path), **params},
            )
        except httpx.TimeoutException:
            raise TimeoutError("Supabase knowledge request timed out.") from None
        except httpx.HTTPError:
            raise ConnectionError("Supabase knowledge request failed.") from None
        if response.status_code in (401, 403):
            raise PermissionError("Supabase denied access to the knowledge store.")
        if not response.is_success:
            raise RuntimeError(f"Supabase knowledge {operation} failed (HTTP {response.status_code}).")
        if response.status_code == 204:
            return None
        try:
            return response.json()
        except ValueError:
            raise RuntimeError("Invalid Supabase knowledge response.") from None

    async def read(self, path: str) -> str | None:
        data = await self._rpc("read", path)
        return None if data is None else base64.b64decode(data).decode()

    async def _put(self, path: str, content: str, *, append: bool) -> int:
        encoded = base64.b64encode(content.encode()).decode("ascii")
        return int(await self._rpc("put", path, p_data=encoded, p_append=append))

    async def write(self, path: str, content: str) -> None:
        await self._put(path, content, append=False)

    async def write_scoped(self, path: str, content: str, *, scope: KnowledgeMutationScope) -> None:
        await self.write(scope.check_path(path), content)

    async def delete(self, path: str) -> None:
        await self._rpc("delete", path)

    async def delete_scoped(self, path: str, *, scope: KnowledgeMutationScope) -> None:
        await self.delete(scope.check_path(path, recursive=True))

    async def exists(self, path: str) -> bool:
        return bool(await self._rpc("exists", path))

    async def append(self, path: str, content: str) -> int:
        return await self._put(path, content, append=True)

    async def read_range(self, path: str, start: int, end: int | None = None) -> str:
        if start < 0 or (end is not None and end < 0):
            data = (await self.read(path) or "").encode()
            stop = len(data) if end is None else min(end, len(data))
            return "" if start >= stop else data[start:stop].decode()
        # A Postgres bytea is smaller than 1 GiB. Clamp oversized Python
        # offsets before serializing them as bigint parameters.
        start = min(start, 1 << 30)
        if end is not None:
            end = min(end, 1 << 30)
        data = await self._rpc("read", path, p_start=start, p_end=end)
        return base64.b64decode(data).decode() if data else ""

    async def list_versions_under(self, prefix: str) -> dict[str, int]:
        """Read a keyset-paginated snapshot without transferring file contents."""
        versions: dict[str, int] = {}
        after = ""
        while True:
            page = await self._rpc("versions", prefix, p_after=after)
            versions.update(page)
            if len(page) < 256:
                return versions
            after = page[-1][0]

    async def list(self, path: str = "/") -> list[str]:
        prefix = _normalize(path).rstrip("/") + "/"
        children = set()
        for key in await self.list_versions_under(path):
            if key.startswith(prefix):
                name, separator, _ = key[len(prefix) :].partition("/")
                children.add(name + separator)
        return sorted(children)

    async def on_change(self, path: str, callback: ChangeCallback) -> ChangeSubscription:
        watcher = PollingChangeWatcher(backend=self, prefix=path, callback=callback, interval_s=self._poll_interval_s)
        await watcher.start()
        if self._closed:
            await watcher.close()
            raise RuntimeError("Supabase knowledge store is closed.")
        self._watchers.add(watcher)
        return watcher

    async def close(self) -> None:
        """Stop active subscriptions and close the connection pool."""
        self._closed = True
        for watcher in list(self._watchers):
            await watcher.close()
        if self._client is not None:
            await self._client.aclose()
