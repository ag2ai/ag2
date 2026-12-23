# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Concurrency contract for ``Agent.ask``.

* Two ``ask()`` calls on the *same* stream serialise — turn N+1 cannot
  start until turn N has finished, so tool subscribers from turn N can't
  bleed into turn N+1. "Same stream" means the same ``id``, which is what
  ``History`` is keyed by — not the same Python object.
* Two ``ask()`` calls on *distinct* streams may overlap — there is no
  global lock on the Agent.
"""

import asyncio
from collections.abc import Callable
from uuid import uuid4

import pytest

from ag2 import Agent
from ag2.events import ToolCallEvent
from ag2.history import MemoryStorage
from ag2.stream import MemoryStream
from ag2.testing import Gate, TestConfig, TrackingConfig
from test._helpers import release_and_check_serialized_turns


def _one_object() -> tuple[MemoryStream, MemoryStream]:
    """Both turns handed the very same stream object."""
    stream = MemoryStream()
    return stream, stream


def _two_objects_one_identity() -> tuple[MemoryStream, MemoryStream]:
    """A stream reconstructed from storage, beside the live one.

    Same ``(id, storage)`` pair, so the two handles share one history — which
    makes them one stream, whatever the caller is holding.
    """
    storage = MemoryStorage()
    stream_id = uuid4()
    return (
        MemoryStream(storage=storage, id=stream_id),
        MemoryStream(storage=storage, id=stream_id),
    )


@pytest.mark.asyncio
class TestSharedStreamSerialization:
    @pytest.mark.parametrize(
        "handles",
        [_one_object, _two_objects_one_identity],
        ids=["one-object", "two-objects-one-id"],
    )
    async def test_turns_on_one_stream_do_not_overlap(
        self, handles: Callable[[], tuple[MemoryStream, MemoryStream]]
    ) -> None:
        gate = Gate()
        config = TrackingConfig(TestConfig(ToolCallEvent(name="pause"), "done"))
        agent = Agent("shared", config=config, tools=[gate.pause])
        first, second = handles()

        async with asyncio.TaskGroup() as tasks:
            owner = tasks.create_task(agent.ask("first", stream=first))
            await gate.wait_until_running(timeout=1)
            contender = tasks.create_task(agent.ask("second", stream=second))
            await release_and_check_serialized_turns(gate, config, owner, contender)

    async def test_distinct_streams_may_overlap(self) -> None:
        gate = Gate()
        agent = Agent("fresh", config=TestConfig(ToolCallEvent(name="pause"), "done"), tools=[gate.pause])

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(agent.ask("first", stream=MemoryStream()))
            tasks.create_task(agent.ask("second", stream=MemoryStream()))
            await gate.wait_until_running(2, timeout=1)
            gate.release()

        assert gate.peak == 2
