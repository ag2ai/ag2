# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

from ag2.acp.sessions import AgentSession
from ag2.testing import Gate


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
