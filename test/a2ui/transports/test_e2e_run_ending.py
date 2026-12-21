# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A run served over A2UI's AG-UI transport always ends, and its body closes cleanly.

The same contract as ``test/ag_ui/served/test_run_ending.py``, against the other
AG-UI server: the exchange underneath is shared, and what is tested here is that
this transport reaches it.
"""

import asyncio

import pytest

pytest.importorskip("ag_ui")
pytest.importorskip("starlette")

from ag2.a2ui import A2UIServer  # noqa: E402
from ag2.a2ui.transports import AgUiTransport  # noqa: E402
from ag2.testing import Gate  # noqa: E402
from test.ag_ui.harness import every, exploding_agent, gated_delegation, outcome_of, types_of  # noqa: E402
from test.ag_ui.serving import post_run, run_body, shut_down  # noqa: E402

pytestmark = pytest.mark.asyncio


async def test_a_tool_that_raises_ends_the_body_after_run_error() -> None:
    server = A2UIServer(exploding_agent(), transport=AgUiTransport(), validate_responses=False)

    frames = await post_run(server, run_body(thread_id="t1", run_id="r1"))

    assert types_of(frames)[-1] == "RUN_ERROR"


async def test_shutting_down_during_a_live_run_ends_it_as_cancelled() -> None:
    gate = Gate()
    server = A2UIServer(gated_delegation(gate), transport=AgUiTransport(), validate_responses=False)

    run = asyncio.ensure_future(post_run(server, run_body(thread_id="t1", run_id="r1")))
    await gate.wait_until_running()
    await shut_down(server)
    frames = await run

    assert outcome_of(frames) == {"type": "cancelled"}
    [invocation] = every(frames, "SUBAGENT_STARTED")
    [closed] = every(frames, "SUBAGENT_ERROR")
    assert closed["subagentRunId"] == invocation["subagentRunId"]
