# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A small async client for the PC Place REST API, on ``httpx`` only.

API reference: https://pc.place/docs/agents.md (OpenAPI: https://pc.place/openapi.json).
"""

import asyncio
import os
import uuid
from typing import Any
from urllib.parse import quote

import httpx

DEFAULT_BASE_URL = "https://api.pc.place"
API_KEY_ENV = "PCPLACE_API_KEY"  # pragma: allowlist secret
BASE_URL_ENV = "PCPLACE_BASE_URL"

# One `POST /v1/pcs/{name}/exec` runs for at most this many seconds.
EXEC_MAX_TIMEOUT = 600

# The API's proxy answers these while it reloads; the request never reached the API.
_PROXY_STATUSES = frozenset({502, 504})
_RETRIES = 3
_RETRY_SECONDS = 1.0
# Answered by exec for a few seconds after a PC resumes, before its guest agent is up.
_AGENT_STARTING = "VM agent isn't currently running"
_AGENT_EXIT = 255
_AGENT_RETRIES = 20
_AGENT_RETRY_SECONDS = 1.5
_READY_POLL_SECONDS = 1.0


class PCPlaceError(Exception):
    """An error answered by the PC Place API, or a request that failed on the way.

    Attributes:
        status: The HTTP status, or ``None`` when no answer came.
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        text = str(body.get("error") or body.get("message") or "")
        if body.get("pay_url"):
            text = f"{text} Add a card at {body['pay_url']}".strip()
        if text:
            return text[:500]
    return f"PC Place API returned HTTP {response.status_code}"


def resolve_api_key(api_key: str | None) -> str:
    """Return ``api_key``, else ``PCPLACE_API_KEY``; raise if neither is set."""
    key = api_key or os.environ.get(API_KEY_ENV)
    if not key:
        raise PCPlaceError(
            f"No PC Place API key: pass `api_key` or set {API_KEY_ENV}. "
            "A free one comes with `curl -X POST https://api.pc.place/v1/start`; see https://pc.place/auth.md"
        )
    return key


def resolve_base_url(base_url: str | None) -> str:
    """Return ``base_url``, else ``PCPLACE_BASE_URL``, else the public API."""
    return (base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")


class AsyncPCPlace:
    """Calls the PC Place API with one API key (``pcp_...``). The key is never logged."""

    def __init__(self, *, api_key: str, base_url: str, http: httpx.AsyncClient | None = None) -> None:
        self.base_url = base_url
        self._http = http or httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "ag2-pcplace"},
            timeout=httpx.Timeout(120.0),
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        content: bytes | None = None,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 120.0,
        retry: bool = True,
    ) -> dict[str, Any]:
        """Send one request and return its JSON body.

        A request that cannot have reached the API (a refused connection, or a
        502/504 from its proxy) is retried. Other transport failures are retried
        only when ``retry`` is true: a command must never run twice.
        """
        for attempt in range(_RETRIES + 1):
            last = attempt == _RETRIES
            try:
                response = await self._http.request(
                    method, path, json=json, content=content, params=params, headers=headers, timeout=timeout
                )
            except httpx.ConnectError as e:
                if last:
                    raise PCPlaceError(f"PC Place API request failed: {e}") from e
            except httpx.TransportError as e:
                if last or not retry:
                    raise PCPlaceError(f"PC Place API request failed: {type(e).__name__}: {e}") from e
            else:
                if response.status_code in _PROXY_STATUSES and not last:
                    await asyncio.sleep(_RETRY_SECONDS * 2**attempt)
                    continue
                if not response.is_success:
                    raise PCPlaceError(_error_text(response), status=response.status_code)
                if not response.content:
                    return {}
                try:
                    answer = response.json()
                except ValueError as e:
                    raise PCPlaceError(
                        "PC Place API answered with something that isn't JSON", status=response.status_code
                    ) from e
                return answer if isinstance(answer, dict) else {"data": answer}
            await asyncio.sleep(_RETRY_SECONDS * 2**attempt)
        raise PCPlaceError("PC Place API request failed")  # pragma: no cover

    async def create_pc(self, *, name: str, size: str, image: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": name, "size": size}
        if image:
            payload["image"] = image
        # The key makes a retried create return the same PC instead of a second one.
        return await self.request("POST", "/v1/pcs", json=payload, headers={"Idempotency-Key": str(uuid.uuid4())})

    async def get_pc(self, name: str) -> dict[str, Any] | None:
        """The PC, or ``None`` when the account has no PC of that name."""
        try:
            return await self.request("GET", f"/v1/pcs/{quote(name)}")
        except PCPlaceError as e:
            if e.status == 404:
                return None
            raise

    async def wait_running(self, name: str, *, timeout: float) -> None:
        """Poll until the PC runs commands; raise if it fails, vanishes or the time runs out."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            view = await self.get_pc(name)
            state = (view or {}).get("state")
            if state == "running":
                return
            if view is None or state == "failed":
                raise PCPlaceError(f"PC Place could not make the PC {name} (state: {state})")
            if loop.time() + _READY_POLL_SECONDS > deadline:
                raise PCPlaceError(f"PC {name} was not running after {timeout:g}s (state: {state})")
            await asyncio.sleep(_READY_POLL_SECONDS)

    async def start_pc(self, name: str) -> dict[str, Any]:
        return await self.request("POST", f"/v1/pcs/{quote(name)}/start", timeout=300)

    async def pause_pc(self, name: str) -> dict[str, Any]:
        return await self.request("POST", f"/v1/pcs/{quote(name)}/pause", timeout=300)

    async def delete_pc(self, name: str) -> None:
        """Delete the PC; one that is already gone counts as deleted."""
        try:
            await self.request("DELETE", f"/v1/pcs/{quote(name)}", timeout=420)
        except PCPlaceError as e:
            if e.status != 404:
                raise

    async def set_internet(self, name: str, internet: str | list[str]) -> None:
        payload: dict[str, Any] = (
            {"internet": internet} if isinstance(internet, str) else {"internet": "allowlist", "allow": internet}
        )
        await self.request("PUT", f"/v1/pcs/{quote(name)}/internet", json=payload)

    async def exec(self, name: str, command: str, *, cwd: str, timeout: int) -> dict[str, Any]:
        """Run ``command`` in a bash login shell as the user ``pc``.

        Returns the API's answer: ``exit_code``, ``stdout``, ``stderr`` and ``timed_out``.
        """
        body = {"command": command, "cwd": cwd, "timeout": timeout}
        answer: dict[str, Any] = {}
        for _ in range(_AGENT_RETRIES):
            answer = await self.request(
                "POST", f"/v1/pcs/{quote(name)}/exec", json=body, timeout=timeout + 60, retry=False
            )
            starting = answer.get("exit_code") == _AGENT_EXIT and _AGENT_STARTING in str(answer.get("stderr") or "")
            if not starting:
                return answer
            await asyncio.sleep(_AGENT_RETRY_SECONDS)
        return answer

    async def upload_tar(self, name: str, directory: str, archive: bytes) -> None:
        """Unpack a tar archive into ``directory`` on the PC, as the user ``pc``."""
        await self.request(
            "POST",
            f"/v1/pcs/{quote(name)}/files",
            params={"path": directory},
            content=archive,
            headers={"Content-Type": "application/x-tar"},
            timeout=600,
        )


def delete_pc_sync(*, api_key: str, base_url: str, name: str) -> None:
    """Delete a PC without an event loop, for the interpreter-exit fallback."""
    with httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=60.0) as client:
        response = client.delete(f"/v1/pcs/{quote(name)}")
        if response.status_code != 404:
            response.raise_for_status()
