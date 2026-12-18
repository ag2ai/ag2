# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from ag2 import Agent, Context, MemoryStream, TextInput, Variable
from ag2.events import ToolCallEvent, ToolResultEvent
from ag2.extensions.monty import MontyEnvironment, MontyMount
from ag2.testing import TestConfig
from ag2.tools import SandboxCodeTool, tool
from ag2.tools.sandbox import InterpreterAdapter

pytest.importorskip("pydantic_monty")


def _run(code: str) -> ToolCallEvent:
    return ToolCallEvent("run_code", arguments=json.dumps({"language": "python", "code": code}))


async def _outputs(stream: MemoryStream) -> list[str]:
    return [
        part.content
        for event in await stream.history.get_events()
        if isinstance(event, ToolResultEvent)
        for part in event.result.parts
        if isinstance(part, TextInput)
    ]


@pytest.mark.asyncio
async def test_turn_restores_python_but_not_across_asks() -> None:
    stream = MemoryStream()
    async with MontyEnvironment(scope="turn", max_processes=1, max_checkouts_per_worker=1) as env:
        agent = Agent("a", tools=[SandboxCodeTool(env)])
        config = TestConfig(
            _run("import math\nx = 40\ndef answer(): return x + int(math.sqrt(4))\nx"), _run("answer()"), "done"
        )
        reply = await agent.ask("first", stream=stream, config=config)
        assert await _outputs(stream) == ["40", "42"]
        await agent.ask("second", stream=stream, config=TestConfig(_run("x"), "done"))
        assert "NameError" in (await _outputs(stream))[-1]
        with pytest.raises(ValueError, match="active agent turn"):
            env.open_interpreter(reply.context)


@tool
async def pause(ctx: Context) -> None:
    ctx.dependencies["paused"].set_result(ctx)
    await ctx.dependencies["resume"].wait()


@pytest.mark.asyncio
async def test_cancelled_step_keeps_snapshot_and_releases_only_worker() -> None:
    started, resume = asyncio.Event(), asyncio.Event()
    paused: asyncio.Future[Context] = asyncio.get_running_loop().create_future()
    stream = MemoryStream()
    async with (
        asyncio.timeout(10),
        MontyEnvironment(scope="turn", max_processes=1, external_lookup={"started": started.set}) as env,
    ):
        agent = Agent("a", tools=[SandboxCodeTool(env), pause])
        config = TestConfig(_run("x = 40\nx"), ToolCallEvent("pause", arguments="{}"), _run("x + 2"), "done")
        async with asyncio.TaskGroup() as tasks:
            request = tasks.create_task(
                agent.ask("compute", config=config, stream=stream, dependencies={"paused": paused, "resume": resume})
            )
            context = await paused
            # A different turn can use the sole worker between steps.
            assert await _count(agent, 20) == ["20", "21", "22", "22"]
            adapter = InterpreterAdapter(env)
            step = tasks.create_task(
                adapter.run("x = 0\nimport time\nstarted()\ntime.sleep(30)", "python", context=context)
            )
            await started.wait()
            step.cancel()
            with pytest.raises(asyncio.CancelledError):
                await step
            resume.set()
            await request
        assert (await _outputs(stream))[-1] == "42"


@pytest.mark.asyncio
async def test_cancelled_turn_releases_state_even_for_retained_tool_context() -> None:
    paused: asyncio.Future[Context] = asyncio.get_running_loop().create_future()
    async with asyncio.timeout(10), MontyEnvironment(scope="turn") as env:
        agent = Agent("a", tools=[SandboxCodeTool(env), pause])
        config = TestConfig(_run("x = 40\nx"), ToolCallEvent("pause", arguments="{}"), "done")
        async with asyncio.TaskGroup() as tasks:
            request = tasks.create_task(
                agent.ask("compute", config=config, dependencies={"paused": paused, "resume": asyncio.Event()})
            )
            context = await paused
            retained = env.open_interpreter(context)
            request.cancel()
        with pytest.raises(ValueError, match="active agent turn"):
            env.open_interpreter(context)
        async with retained:
            with pytest.raises(ValueError, match="active agent turn"):
                await retained.run_code("x", "python")


@pytest.mark.asyncio
async def test_default_is_still_one_session_per_call() -> None:
    stream = MemoryStream()
    async with MontyEnvironment() as env:
        agent = Agent("a", tools=[SandboxCodeTool(env)])
        await agent.ask("first", stream=stream, config=TestConfig(_run("x = 40\nx"), _run("x + 2"), "done"))
        assert "NameError" in (await _outputs(stream))[-1]


async def _count(agent: Agent[Any], start: int) -> list[str]:
    stream = MemoryStream()
    config = TestConfig(_run(f"x = {start}\nx"), [_run("x += 1\nx"), _run("x += 1\nx")], _run("x"), "done")
    await agent.ask("count", config=config, stream=stream)
    return await _outputs(stream)


@pytest.mark.asyncio
async def test_parallel_calls_serialize_within_isolated_turns() -> None:
    async with MontyEnvironment(scope="turn", max_processes=2) as env:
        agent = Agent("a", tools=[SandboxCodeTool(env)])
        first, second = await asyncio.gather(_count(agent, 10), _count(agent, 20))
        assert first == ["10", "11", "12", "12"]
        assert second == ["20", "21", "22", "22"]


@pytest.mark.asyncio
async def test_turn_reapplies_inputs_and_mounts_but_not_overlay_writes(tmp_path: Path) -> None:
    stream = MemoryStream()
    (tmp_path / "value").write_text("40")
    async with MontyEnvironment(
        scope="turn", inputs=Variable("params"), mount=MontyMount(host_path=tmp_path, virtual_path="/data")
    ) as env:
        agent = Agent("a", tools=[SandboxCodeTool(env)])
        config = TestConfig(
            _run("x = base\nbase = 0\nopen('/data/value', 'w').write('0')"),
            _run("x + base + int(open('/data/value').read())"),
            "done",
        )
        await agent.ask("calculate", config=config, stream=stream, variables={"params": {"base": 1}})
        assert (await _outputs(stream))[-1] == "42"


@pytest.mark.asyncio
async def test_rejected_steps_keep_last_successful_snapshot() -> None:
    stream = MemoryStream()
    async with MontyEnvironment(
        scope="turn", max_snapshot_bytes=16_384, max_processes=1, limits={"max_total_sleep_secs": 0}
    ) as env:
        agent = Agent("a", tools=[SandboxCodeTool(env)])
        config = TestConfig(
            _run("data = [40]\nlen(data)"),
            _run("data.append(1)\n1 / 0"),
            _run("data.append(1)\n'!' * 100001"),
            _run("data.append(1)\nlarge = 'x' * 100000"),
            _run("data.append(1)\nimport time\ntime.sleep(10)"),
            _run("sum(data) + 2"),
            "done",
        )
        await agent.ask("recover", stream=stream, config=config)
        initial, error, output, state, timeout, recovered = await _outputs(stream)
        assert initial == "1"
        assert "ZeroDivisionError" in error
        assert "result is too large" in output
        assert "snapshot" in state and "exit code: 1" in state
        assert "TimeoutError" in timeout
        assert recovered == "42"
