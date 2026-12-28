# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from urllib.parse import urlsplit

import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from ag2.testing import Gate


def connection_options(url: str) -> dict[str, object]:
    # The SDK uses separate transports for REST and Connect. Pin the proxy too:
    # neither transport (including sync cleanup) should inherit a system proxy.
    if urlsplit(url).hostname != "127.0.0.1":
        raise ValueError("E2B tests require a loopback URL")
    return {"api_url": url, "sandbox_url": url, "proxy": url, "debug": False, "retries": 0}


def process(command: str, *, cwd: str = "/home/user", env: dict[str, str] | None = None) -> dict[str, object]:
    config: dict[str, object] = {"cmd": "/bin/bash", "args": ["-l", "-c", command], "cwd": cwd}
    if env:
        config["envs"] = env
    return {"process": config, "stdin": False}


def _frame(payload: dict[str, object], *, end: bool = False) -> bytes:
    # Connect envelope: flags, big-endian size, JSON message.
    body = json.dumps(payload).encode()
    return bytes([2 if end else 0]) + len(body).to_bytes(4, "big") + body


def command_output(stdout: bytes = b"ok\n", stderr: bytes = b"", exit_code: int = 0) -> web.Response:
    frames = [_frame({"event": {"start": {"pid": 42}}})]
    for stream, data in (("stdout", stdout), ("stderr", stderr)):
        if data:
            frames.append(_frame({"event": {"data": {stream: base64.b64encode(data).decode()}}}))
    frames.append(_frame({"event": {"end": {"exitCode": exit_code, "exited": True}}}))
    frames.append(_frame({}, end=True))
    return web.Response(body=b"".join(frames), content_type="application/connect+json")


def command_error(code: str, message: str) -> web.Response:
    return web.Response(
        body=_frame({"error": {"code": code, "message": message}}, end=True), content_type="application/connect+json"
    )


def error(status: int, message: str, *, code: str | None = None) -> web.Response:
    return web.json_response({"code": code or status, "message": message}, status=status)


@dataclass
class E2BApi:
    """Loopback E2B control plane, envd filesystem and process endpoints."""

    url: str = ""
    creates: list[tuple[str, dict[str, object]]] = field(default_factory=list)
    deletes: list[tuple[str, str]] = field(default_factory=list)
    delayed_delete_replied: asyncio.Event = field(default_factory=asyncio.Event)
    refreshes: list[tuple[str, dict[str, int]]] = field(default_factory=list)
    directories: list[dict[str, str]] = field(default_factory=list)
    uploads: list[tuple[str, bytes]] = field(default_factory=list)
    removals: list[dict[str, str]] = field(default_factory=list)
    commands: list[dict[str, object]] = field(default_factory=list)
    deadlines: list[int] = field(default_factory=list)
    health_checks: list[str] = field(default_factory=list)
    gates: dict[str, Gate] = field(default_factory=dict)
    replies: dict[str, list[web.Response]] = field(default_factory=dict)

    @property
    def options(self) -> dict[str, object]:
        return connection_options(self.url)

    @property
    def sandbox_options(self) -> dict[str, object]:
        return {**self.options, "api_key": "dummy"}

    def pause_next(self, path: str) -> Gate:
        self.gates[path] = Gate()
        return self.gates[path]

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/v2/sandboxes", self.create)
        app.router.add_delete("/sandboxes/{id}", self.delete)
        app.router.add_post("/sandboxes/{id}/timeout", self.refresh)
        app.router.add_post("/filesystem.Filesystem/MakeDir", self.mkdir)
        app.router.add_post("/files", self.write)
        app.router.add_post("/filesystem.Filesystem/Remove", self.remove)
        app.router.add_post("/process.Process/Start", self.execute)
        app.router.add_get("/health", self.health)
        return app

    async def respond(self, request: web.Request, default: web.Response) -> web.Response:
        if (gate := self.gates.get(request.path)) and not gate.entered:
            await gate.pause()
        if replies := self.replies.get(request.path):
            return replies.pop(0)
        return default

    async def create(self, request: web.Request) -> web.Response:
        body: dict[str, object] = await request.json()
        self.creates.append((request.headers["X-API-Key"], body))
        sandbox = {
            "templateID": body["templateID"],
            "sandboxID": f"sbx-{len(self.creates)}",
            "clientID": "test-client",
            "envdVersion": "0.6.7",
            "envdAccessToken": "dummy-envd",
        }
        return await self.respond(request, web.json_response(sandbox, status=201))

    async def delete(self, request: web.Request) -> web.Response:
        self.deletes.append((request.headers["X-API-Key"], request.match_info["id"]))
        gate = self.gates.get(request.path)
        delayed = gate is not None and not gate.entered
        response = await self.respond(request, web.Response(status=204))
        if delayed:
            # Signal only after the original DELETE, not its concurrent retry, has been answered.
            await response.prepare(request)
            await response.write_eof()
            self.delayed_delete_replied.set()
        return response

    async def refresh(self, request: web.Request) -> web.Response:
        self.refreshes.append((request.match_info["id"], await request.json()))
        return await self.respond(request, web.Response(status=204))

    async def mkdir(self, request: web.Request) -> web.Response:
        self.directories.append(await request.json())
        return await self.respond(request, web.json_response({}))

    async def write(self, request: web.Request) -> web.Response:
        path = request.query["path"]
        form = await request.post()
        upload = form["file"]
        assert isinstance(upload, web.FileField)
        self.uploads.append((path, upload.file.read()))
        return await self.respond(request, web.json_response([{"path": path, "name": PurePosixPath(path).name}]))

    async def remove(self, request: web.Request) -> web.Response:
        self.removals.append(await request.json())
        return await self.respond(request, web.json_response({}))

    async def execute(self, request: web.Request) -> web.StreamResponse:
        assert request.headers["X-Access-Token"] == "dummy-envd"
        assert request.content_type == "application/connect+json"
        frame = await request.read()
        assert frame[0] == 0 and int.from_bytes(frame[1:5], "big") == len(frame) - 5
        self.commands.append(json.loads(frame[5:]))
        self.deadlines.append(int(request.headers["Connect-Timeout-Ms"]))
        if (gate := self.gates.get(request.path)) and not gate.entered:
            # Keep the RPC open after reporting a PID, until the client times out or cancels.
            stream = web.StreamResponse(headers={"Content-Type": "application/connect+json"})
            await stream.prepare(request)
            await stream.write(_frame({"event": {"start": {"pid": 42}}}))
            await gate.pause()
            return stream
        return await self.respond(request, command_output())

    async def health(self, request: web.Request) -> web.Response:
        self.health_checks.append(request.headers["E2b-Sandbox-Id"])
        return await self.respond(request, web.Response())


@pytest_asyncio.fixture
async def api() -> AsyncGenerator[E2BApi]:
    backend = E2BApi()
    async with TestServer(backend.app(), host="127.0.0.1") as server:
        backend.url = str(server.make_url("")).rstrip("/")
        try:
            yield backend
        finally:
            for gate in backend.gates.values():
                gate.release()
