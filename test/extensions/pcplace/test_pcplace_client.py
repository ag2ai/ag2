# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for the PC Place HTTP client, over ``httpx.MockTransport``."""

import json
from collections.abc import Callable, Iterator
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from ag2.extensions.pcplace import PCPlaceError
from ag2.extensions.pcplace._client import AsyncPCPlace, resolve_api_key, resolve_base_url

Handler = Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler) -> AsyncPCPlace:
    http = httpx.AsyncClient(base_url="https://api.test", transport=httpx.MockTransport(handler))
    return AsyncPCPlace(api_key="pcp_test", base_url="https://api.test", http=http)


@pytest.fixture(autouse=True)
def _no_sleep() -> Iterator[None]:
    with patch("ag2.extensions.pcplace._client.asyncio.sleep", new=AsyncMock()):
        yield


def test_api_key_from_argument_or_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PCPLACE_API_KEY", raising=False)
    with pytest.raises(PCPlaceError, match="PCPLACE_API_KEY"):
        resolve_api_key(None)
    monkeypatch.setenv("PCPLACE_API_KEY", "pcp_env")
    assert resolve_api_key(None) == "pcp_env"
    assert resolve_api_key("pcp_arg") == "pcp_arg"


def test_base_url_from_argument_environment_or_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PCPLACE_BASE_URL", raising=False)
    assert resolve_base_url(None) == "https://api.pc.place"
    monkeypatch.setenv("PCPLACE_BASE_URL", "https://example.test/")
    assert resolve_base_url(None) == "https://example.test"
    assert resolve_base_url("https://other.test") == "https://other.test"


def test_default_http_client_sends_the_key() -> None:
    client = AsyncPCPlace(api_key="pcp_secret", base_url="https://api.test")
    assert client._http.headers["Authorization"] == "Bearer pcp_secret"


@pytest.mark.asyncio
class TestRequests:
    async def test_create_sends_size_name_image_and_an_idempotency_key(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(201, json={"name": "ag2-x", "state": "running"})

        answer = await _client(handler).create_pc(name="ag2-x", size="2gb", image="img")
        assert answer == {"name": "ag2-x", "state": "running"}
        (request,) = seen
        assert (request.method, request.url.path) == ("POST", "/v1/pcs")
        assert json.loads(request.content) == {"name": "ag2-x", "size": "2gb", "image": "img"}
        assert request.headers["Idempotency-Key"]

    async def test_proxy_errors_are_retried_with_the_same_idempotency_key(self) -> None:
        keys: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            keys.append(request.headers["Idempotency-Key"])
            return httpx.Response(502) if len(keys) < 3 else httpx.Response(201, json={"name": "ag2-x"})

        await _client(handler).create_pc(name="ag2-x", size="1gb")
        assert len(keys) == 3 and len(set(keys)) == 1

    async def test_error_text_and_pay_url_are_surfaced(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(402, json={"error": "add a card first", "pay_url": "https://pc.place/pay"})

        with pytest.raises(PCPlaceError, match="add a card first Add a card at https://pc.place/pay") as info:
            await _client(handler).create_pc(name="ag2-x", size="8gb")
        assert info.value.status == 402

    async def test_non_json_error_falls_back_to_the_status(self) -> None:
        with pytest.raises(PCPlaceError, match="HTTP 500"):
            await _client(lambda r: httpx.Response(500, text="oops")).start_pc("ag2-x")

    async def test_exec_is_not_retried_after_a_lost_answer(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ReadTimeout("slow", request=request)

        with pytest.raises(PCPlaceError, match="ReadTimeout"):
            await _client(handler).exec("ag2-x", "ls", cwd="/home/pc", timeout=5)
        assert calls == 1

    async def test_refused_connections_are_retried(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ConnectError("refused", request=request)
            return httpx.Response(200, json={"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False})

        await _client(handler).exec("ag2-x", "ls", cwd="/home/pc", timeout=5)
        assert calls == 2

    async def test_exec_sends_command_cwd_timeout_and_waits_for_the_guest_agent(self) -> None:
        bodies: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            if len(bodies) == 1:
                return httpx.Response(200, json={"exit_code": 255, "stderr": "VM agent isn't currently running"})
            return httpx.Response(200, json={"exit_code": 0, "stdout": "ok", "stderr": "", "timed_out": False})

        answer = await _client(handler).exec("ag2-x", "echo ok", cwd="/tmp", timeout=7)
        assert answer["stdout"] == "ok"
        assert bodies == [{"command": "echo ok", "cwd": "/tmp", "timeout": 7}] * 2

    async def test_get_pc_returns_none_when_missing(self) -> None:
        assert await _client(lambda r: httpx.Response(404, json={"error": "no PC"})).get_pc("ag2-x") is None

    async def test_delete_of_a_missing_pc_counts_as_deleted(self) -> None:
        await _client(lambda r: httpx.Response(404, json={"error": "no PC"})).delete_pc("ag2-x")

    async def test_delete_errors_raise(self) -> None:
        with pytest.raises(PCPlaceError):
            await _client(lambda r: httpx.Response(409, json={"error": "busy"})).delete_pc("ag2-x")

    @pytest.mark.parametrize(
        ("internet", "body"),
        [("off", {"internet": "off"}), (["pypi.org"], {"internet": "allowlist", "allow": ["pypi.org"]})],
    )
    async def test_set_internet(self, internet: str | list[str], body: dict[str, object]) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={})

        await _client(handler).set_internet("ag2-x", internet)
        assert (seen[0].method, seen[0].url.path) == ("PUT", "/v1/pcs/ag2-x/internet")
        assert json.loads(seen[0].content) == body

    async def test_upload_sends_a_tar_to_the_directory(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"files": 1})

        await _client(handler).upload_tar("ag2-x", "/home/pc/my dir", b"TAR")
        assert seen[0].url.path == "/v1/pcs/ag2-x/files"
        assert seen[0].url.params["path"] == "/home/pc/my dir"
        assert seen[0].headers["Content-Type"] == "application/x-tar"
        assert seen[0].content == b"TAR"

    async def test_wait_running_polls_until_running(self) -> None:
        states = iter(["creating", "creating", "running"])
        await _client(lambda r: httpx.Response(200, json={"state": next(states)})).wait_running("ag2-x", timeout=60)

    async def test_wait_running_raises_on_failure(self) -> None:
        with pytest.raises(PCPlaceError, match="state: failed"):
            await _client(lambda r: httpx.Response(200, json={"state": "failed"})).wait_running("ag2-x", timeout=60)

    async def test_wait_running_gives_up_after_the_timeout(self) -> None:
        with pytest.raises(PCPlaceError, match="not running after"):
            await _client(lambda r: httpx.Response(200, json={"state": "creating"})).wait_running("ag2-x", timeout=0.5)
