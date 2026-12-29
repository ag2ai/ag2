# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from ag2.acp.sessions import AgentSession
from ag2.testing import Gate

if TYPE_CHECKING:
    from ag2.acp.testing import FakeACPConfig, FakeACPRemoteConfig


@asynccontextmanager
async def gateway_client(config: "FakeACPConfig | FakeACPRemoteConfig") -> AsyncGenerator[ClientSession]:
    """Connect to the tool gateway of the sole active ACP session."""
    [session] = config.sessions.values()
    gateway = session.gateway
    assert gateway is not None and gateway.url is not None
    async with (
        streamable_http_client(gateway.url) as (read, write),
        ClientSession(read, write) as client,
    ):
        await client.initialize()
        yield client


class GatewayToolSnapshots:
    """Record the gateway's advertised tool names once per scripted prompt."""

    def __init__(self) -> None:
        # The config is built with this probe as its on_prompt callback.
        self.config: FakeACPConfig | FakeACPRemoteConfig | None = None
        self.turns: list[list[str]] = []

    async def record(self) -> None:
        assert self.config is not None
        async with gateway_client(self.config) as client:
            listed = await client.list_tools()
            self.turns.append(sorted(tool.name for tool in listed.tools))


async def hold_turn(session: AgentSession, gate: Gate) -> None:
    async with session.turn():
        await gate.pause()


async def start_busy_turn(session: AgentSession) -> asyncio.Task[None]:
    """Start a cancellable turn and wait until it owns the session."""
    gate = Gate()
    task = asyncio.create_task(hold_turn(session, gate))
    session.turn_task = task
    await gate.wait_until_running()
    return task
