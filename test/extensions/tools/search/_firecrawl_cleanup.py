# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Check that Firecrawl releases loopback connections, including during cancellation."""

import asyncio
import io
from dataclasses import dataclass, field
from http.client import parse_headers

import pytest
from firecrawl.v2.utils.error_handler import PaymentRequiredError

from ag2.extensions.tools.search import FirecrawlToolkit

from ._helpers import invoke


@dataclass
class Listener:
    connections: asyncio.Queue[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = field(default_factory=asyncio.Queue)

    def accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections.put_nowait((reader, writer))


async def check_call(endpoint: str, arguments: dict[str, str], status: int | None) -> None:
    listener = Listener()
    async with asyncio.timeout(5), await asyncio.start_server(listener.accept, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        toolkit = FirecrawlToolkit(api_key="fc-test", api_url=f"http://127.0.0.1:{port}", max_retries=1)
        task = asyncio.create_task(invoke(toolkit, f"firecrawl_{endpoint}", arguments))
        try:
            reader, writer = await listener.connections.get()
            try:
                assert await reader.readline() == f"POST /v2/{endpoint} HTTP/1.1\r\n".encode()
                headers = parse_headers(io.BytesIO(await reader.readuntil(b"\r\n\r\n")))
                await reader.readexactly(int(headers["Content-Length"]))
                if status is None:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    await respond(writer, status)
                    if status == 402:
                        with pytest.raises(PaymentRequiredError, match="Insufficient credits"):
                            await task
                    else:
                        await task
                # The server deliberately offers keep-alive. EOF must come from the client.
                assert await reader.read(1) == b""
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


async def respond(writer: asyncio.StreamWriter, status: int) -> None:
    body = b'{"success":true,"data":{}}' if status == 200 else b'{"success":false,"error":"Insufficient credits"}'
    writer.write(
        f"HTTP/1.1 {status} Response\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\nConnection: keep-alive\r\n\r\n".encode()
        + body
    )
    await writer.drain()


async def main() -> None:
    for status in (200, 402, None):
        await check_call("search", {"query": "AG2"}, status)
        await check_call("scrape", {"url": "https://ag2.ai"}, status)


if __name__ == "__main__":
    asyncio.run(main())
