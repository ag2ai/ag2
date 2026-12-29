# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from ag2.testing import Gate


@dataclass
class DaytonaApi:
    """Loopback control plane and toolbox for the real async SDK."""

    url: str = ""
    credentials: list[str] = field(default_factory=list)
    creates: list[dict[str, object]] = field(default_factory=list)
    deletes: list[str] = field(default_factory=list)
    connections: list[asyncio.Task[None]] = field(default_factory=list)
    commands: list[dict[str, object]] = field(default_factory=list)
    uploads: list[tuple[str, bytes]] = field(default_factory=list)
    removals: list[dict[str, str]] = field(default_factory=list)
    create_gate: Gate | None = None
    exec_gate: Gate | None = None
    create_status: int = 200
    delete_status: int = 200
    exec_status: int = 200
    remove_status: int = 200
    result: str = "ok"
    exit_code: int = 0

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/sandbox", self.create)
        app.router.add_delete("/sandbox/{id}", self.delete)
        app.router.add_post("/toolbox/{id}/process/execute", self.execute)
        app.router.add_post("/toolbox/{id}/files/bulk-upload", self.upload)
        app.router.add_delete("/toolbox/{id}/files", self.remove)
        return app

    async def create(self, request: web.Request) -> web.Response:
        self.credentials.append(request.headers["Authorization"])
        self.creates.append(await request.json())
        sandbox_id = f"sb-{len(self.creates)}"
        if self.create_gate:
            await self.create_gate.pause()
        if self.create_status != 200:
            return web.json_response({"message": "creation denied"}, status=self.create_status)
        return self.sandbox(sandbox_id, "started")

    def sandbox(self, sandbox_id: str, state: str) -> web.Response:
        return web.json_response({
            "id": sandbox_id,
            "name": sandbox_id,
            "organizationId": "test-org",
            "user": "test-user",
            "env": {},
            "labels": {},
            "public": False,
            "networkBlockAll": True,
            "kvm": False,
            "target": "local",
            "cpu": 1,
            "gpu": 0,
            "memory": 2,
            "disk": 8,
            "state": state,
            "toolboxProxyUrl": f"{self.url}/toolbox",
        })

    async def delete(self, request: web.Request) -> web.Response:
        sandbox_id = request.match_info["id"]
        self.deletes.append(sandbox_id)
        self.connections.append(request.task)
        if self.delete_status != 200:
            return web.json_response({"message": "cannot delete"}, status=self.delete_status)
        return self.sandbox(sandbox_id, "destroyed")

    async def execute(self, request: web.Request) -> web.Response:
        self.commands.append(await request.json())
        if self.exec_gate:
            await self.exec_gate.pause()
        if self.exec_status != 200:
            return web.json_response({"message": "command failed"}, status=self.exec_status)
        return web.json_response({"result": self.result, "exitCode": self.exit_code})

    async def upload(self, request: web.Request) -> web.Response:
        form = await request.post()
        path, file = form["files[0].path"], form["files[0].file"]
        assert isinstance(path, str) and isinstance(file, web.FileField)
        self.uploads.append((path, file.file.read()))
        return web.Response()

    async def remove(self, request: web.Request) -> web.Response:
        self.removals.append(dict(request.query))
        if self.remove_status != 200:
            return web.json_response({"message": "cannot remove"}, status=self.remove_status)
        return web.Response()


@pytest_asyncio.fixture
async def api() -> AsyncGenerator[DaytonaApi]:
    daytona = DaytonaApi()
    async with TestServer(daytona.app(), host="127.0.0.1") as server:
        daytona.url = str(server.make_url("")).rstrip("/")
        try:
            yield daytona
        finally:
            if daytona.create_gate:
                daytona.create_gate.release()
            if daytona.exec_gate:
                daytona.exec_gate.release()
