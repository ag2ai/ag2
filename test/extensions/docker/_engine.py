# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
import json
import logging
import struct
from dataclasses import dataclass, field
from http import HTTPStatus
from http.client import parse_headers
from urllib.parse import parse_qs, urlsplit

from ag2.testing import Gate


def _frame(stream: int, data: bytes) -> bytes:
    return struct.pack(">BxxxI", stream, len(data)) + data


@dataclass
class _UpgradeReceived:
    """Observe urllib3's response log from the SDK worker thread."""

    url: str
    loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.get_running_loop)
    received: asyncio.Event = field(default_factory=asyncio.Event)

    def __call__(self, record: logging.LogRecord) -> bool:
        # Match the response values, not urllib3's format string or argument order.
        args = record.args
        if isinstance(args, tuple) and self.url in args and HTTPStatus.SWITCHING_PROTOCOLS in args:
            self.loop.call_soon_threadsafe(self.received.set)
        return True


@dataclass
class Engine:
    """The subset of the Docker Engine HTTP API used by docker-py, never a command executor."""

    port: int
    creates: list[dict[str, object]] = field(default_factory=list)
    starts: list[str] = field(default_factory=list)
    commands: list[dict[str, object]] = field(default_factory=list)
    uploads: list[tuple[str, str, bytes]] = field(default_factory=list)
    stops: list[tuple[str, str]] = field(default_factory=list)
    removes: list[tuple[str, str]] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    errors: dict[str, int] = field(default_factory=dict)
    create_gate: Gate | None = None
    exec_gate: Gate | None = None
    stop_gate: Gate | None = None
    disconnected: asyncio.Event | None = None
    stdout: bytes = b""
    stderr: bytes = b""
    exit_code: int = 0
    upgrade_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = await reader.readuntil(b"\r\n\r\n")
            line, headers = request.split(b"\r\n", 1)
            method, url, _ = line.decode().split()
            length = int(parse_headers(io.BytesIO(headers)).get("Content-Length", "0"))
            body = await reader.readexactly(length)
            status, data = await self.route(method, url, body)
            if status == 101:
                await self.upgrade(url, writer)
            else:
                payload = json.dumps(data).encode() if data else b""
                disconnect = self.disconnected if urlsplit(url).path.endswith("/stop") else None
                connection = "keep-alive" if disconnect else "close"
                writer.write(
                    f"HTTP/1.1 {status} {HTTPStatus(status).phrase}\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\nConnection: {connection}\r\n\r\n".encode()
                    + payload
                )
                if disconnect and not await reader.read(1):
                    disconnect.set()
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def upgrade(self, url: str, writer: asyncio.StreamWriter) -> None:
        # docker-py switches from buffered HTTP reads to the raw socket without
        # acknowledging the upgrade. TCP drain can't tell us when the HTTP parser
        # has finished, so observe the response before sending the first frame.
        # Only the isolated SDK process changes this logger; serialize level changes.
        async with self.upgrade_lock:
            logger = logging.getLogger("urllib3.connectionpool")
            level = logger.level
            upgrade = _UpgradeReceived(url)
            logger.addFilter(upgrade)
            logger.setLevel(logging.DEBUG)
            try:
                writer.write(b"HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: tcp\r\n\r\n")
                await writer.drain()
                await asyncio.wait_for(upgrade.received.wait(), timeout=5)
            except TimeoutError:
                self.unexpected.append(f"No urllib3 101 response log for {url}")
                return
            finally:
                logger.setLevel(level)
                logger.removeFilter(upgrade)
        writer.write(_frame(1, self.stdout) + _frame(2, self.stderr))

    async def route(self, method: str, url: str, body: bytes) -> tuple[int, dict[str, object]]:
        parsed = urlsplit(url)
        path = parsed.path.removeprefix("/v1.45")
        query = parse_qs(parsed.query)
        match method, path.strip("/").split("/"):
            case "GET", ["version"]:
                return 200, {"ApiVersion": "1.45"}
            case "POST", ["containers", "create"]:
                self.creates.append(json.loads(body))
                if self.create_gate:
                    await self.create_gate.pause()
                if path not in self.errors:
                    return 201, {"Id": f"c{len(self.creates)}"}
            case "GET", ["containers", cid, "json"]:
                return 200, {"Id": cid}
            case "POST", ["containers", cid, "start"]:
                self.starts.append(cid)
                return 204, {}
            case "POST", ["containers", _, "exec"]:
                self.commands.append(json.loads(body))
                if path not in self.errors:
                    return 201, {"Id": f"e{len(self.commands)}"}
            case "POST", ["exec", _, "start"]:
                if self.exec_gate:
                    await self.exec_gate.pause()
                    return 409, {"message": "container stopped"}
                return 101, {}
            case "GET", ["exec", _, "json"]:
                return 200, {"ExitCode": self.exit_code}
            case "PUT", ["containers", cid, "archive"]:
                self.uploads.append((cid, query["path"][0], body))
                if path not in self.errors:
                    return 200, {}
            case "POST", ["containers", cid, "stop"]:
                self.stops.append((cid, query["t"][0]))
                if self.stop_gate:
                    await self.stop_gate.pause()
                if self.exec_gate:
                    self.exec_gate.release()
                if path not in self.errors:
                    return 204, {}
            case "DELETE", ["containers", cid]:
                self.removes.append((cid, query["force"][0]))
                if path not in self.errors:
                    return 204, {}
            case _:
                self.unexpected.append(f"{method} {url}")
                return 404, {"message": "unexpected request"}
        return self.errors[path], {"message": "operation failed"}
