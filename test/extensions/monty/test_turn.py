# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path
from typing import Annotated

import pytest

from ag2 import Agent, Context, Inject, MemoryStream, TextInput, Variable
from ag2.events import ToolCallEvent, ToolResultsEvent
from ag2.extensions.monty import MontyEnvironment, MontyMount
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import SandboxCodeTool, tool
from ag2.tools.sandbox import InterpreterAdapter

pytest.importorskip("pydantic_monty")


def _run_code(code: str) -> ToolCallEvent:
    return ToolCallEvent("run_code", arguments=json.dumps({"language": "python", "code": code}))


def _script(*steps: ToolCallEvent | list[ToolCallEvent]) -> TrackingConfig:
    return TrackingConfig(TestConfig(*steps, "done"))


def _outputs(config: TrackingConfig) -> list[str]:
    outputs: list[str] = []
    for call in config.calls[1:]:
        batch = call.messages[-1]
        assert isinstance(batch, ToolResultsEvent)
        for result in batch.results:
            if result.name == "run_code":
                [part] = result.result.parts
                assert isinstance(part, TextInput)
                outputs.append(part.content)
    return outputs


async def _check_parallel_increments(agent: Agent[str], start: int) -> None:
    config = _script(_run_code(f"x = {start}\nx"), [_run_code("x += 1\nx"), _run_code("x += 1\nx")], _run_code("x"))
    await agent.ask("count", config=config)
    initial, left, right, final = _outputs(config)
    assert initial == str(start)
    # The model sees results in tool-call order, not necessarily lock acquisition order.
    assert {left, right} == {str(start + 1), str(start + 2)}
    assert final == str(start + 2)


async def _expect_expired_step(
    adapter: InterpreterAdapter, code: str, context: Context, *, submitted: asyncio.Event | None = None
) -> None:
    if submitted is not None:
        submitted.set()  # The waiter resumes once adapter.run() first suspends.
    with pytest.raises(ValueError, match="active agent turn"):
        await adapter.run(code, "python", context=context)


@tool
async def pause(
    ctx: Context,
    paused: Annotated[asyncio.Future[Context], Inject()],
    resume: Annotated[asyncio.Event, Inject()],
) -> None:
    paused.set_result(ctx)
    await resume.wait()


@pytest.mark.asyncio
class TestMontyTurn:
    async def test_default_is_still_one_session_per_call(self) -> None:
        async with MontyEnvironment() as env:
            agent = Agent("a", tools=[SandboxCodeTool(env)])
            config = _script(_run_code("x = 40\nx"), _run_code("x + 2"))
            await agent.ask("first", config=config)
            initial, error = _outputs(config)
            assert initial == "40"
            assert "NameError" in error

    async def test_turn_restores_python_but_not_across_asks(self) -> None:
        stream = MemoryStream()
        async with MontyEnvironment(scope="turn", max_processes=1, max_checkouts_per_worker=1) as env:
            agent = Agent("a", tools=[SandboxCodeTool(env)])
            first = _script(
                _run_code("import math\nx = 40\ndef answer(): return x + int(math.sqrt(4))\nx"), _run_code("answer()")
            )
            reply = await agent.ask("first", stream=stream, config=first)
            assert _outputs(first) == ["40", "42"]
            second = _script(_run_code("x"))
            await agent.ask("second", stream=stream, config=second)
            [error] = _outputs(second)
            assert "NameError" in error
            with pytest.raises(ValueError, match="active agent turn"):
                env.open_interpreter(reply.context)

    async def test_parallel_calls_serialize_within_isolated_turns(self) -> None:
        async with MontyEnvironment(scope="turn", max_processes=2) as env:
            agent = Agent("a", tools=[SandboxCodeTool(env)])
            await asyncio.gather(_check_parallel_increments(agent, 10), _check_parallel_increments(agent, 20))

    async def test_cancelled_step_keeps_snapshot_and_releases_only_worker(self) -> None:
        started, resume = asyncio.Event(), asyncio.Event()
        paused: asyncio.Future[Context] = asyncio.get_running_loop().create_future()
        async with (
            asyncio.timeout(10),
            MontyEnvironment(scope="turn", max_processes=1, external_lookup={"started": started.set}) as env,
        ):
            agent = Agent("a", tools=[SandboxCodeTool(env), pause])
            config = _script(_run_code("x = 40\nx"), ToolCallEvent("pause", arguments="{}"), _run_code("x + 2"))
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(
                    agent.ask("compute", config=config, dependencies={"paused": paused, "resume": resume})
                )
                context = await paused
                # A different turn can use the sole worker between steps.
                await _check_parallel_increments(agent, 20)
                adapter = InterpreterAdapter(env)
                step = tasks.create_task(
                    adapter.run("x = 0\nimport time\nstarted()\ntime.sleep(30)", "python", context=context)
                )
                await started.wait()
                step.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await step
                resume.set()
            assert _outputs(config) == ["40", "42"]

    async def test_cancelled_turn_releases_state_even_for_retained_tool_context(self) -> None:
        paused: asyncio.Future[Context] = asyncio.get_running_loop().create_future()
        async with asyncio.timeout(10), MontyEnvironment(scope="turn") as env:
            agent = Agent("a", tools=[SandboxCodeTool(env), pause])
            config = TestConfig(_run_code("x = 40\nx"), ToolCallEvent("pause", arguments="{}"), "done")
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

    @pytest.mark.parametrize("same_turn", [True, False], ids=["turn-lock", "worker"])
    async def test_queued_step_cannot_run_after_turn_exit(self, same_turn: bool) -> None:
        started, submitted, executed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async with (
            asyncio.timeout(10),
            MontyEnvironment(
                scope="turn", max_processes=1, external_lookup={"started": started.set, "executed": executed.set}
            ) as env,
            asyncio.TaskGroup() as tasks,
        ):
            agent = Agent("a", tools=[SandboxCodeTool(env)])
            adapter = InterpreterAdapter(env)
            async with agent.run("other", config=TestConfig("done")) as other:
                other_context = (await other.result()).context
                async with agent.run("compute", config=TestConfig(_run_code("x = 40"), "done")) as run:
                    context = (await run.result()).context
                    # The same turn holds the lock; a different turn holds only the worker.
                    blocker = tasks.create_task(
                        adapter.run(
                            "import time\nstarted()\ntime.sleep(30)",
                            "python",
                            context=context if same_turn else other_context,
                        )
                    )
                    await started.wait()
                    queued = tasks.create_task(
                        _expect_expired_step(adapter, "executed()\nx + 2", context, submitted=submitted)
                    )
                    await submitted.wait()
                blocker.cancel()
        assert not queued.cancelled()
        assert not executed.is_set()

    async def test_running_step_cannot_publish_after_turn_exit(self) -> None:
        started, release = asyncio.Event(), asyncio.Event()
        async with (
            asyncio.timeout(10),
            MontyEnvironment(scope="turn", external_lookup={"started": started.set, "release": release.wait}) as env,
            asyncio.TaskGroup() as tasks,
        ):
            agent = Agent("a", config=TestConfig("done"))
            async with agent.run("compute") as run:
                context = (await run.result()).context
                step = tasks.create_task(
                    _expect_expired_step(InterpreterAdapter(env), "started()\nawait release()\n42", context)
                )
                await started.wait()
            release.set()
        assert not step.cancelled()

    async def test_turn_reapplies_inputs_and_mounts_but_not_overlay_writes(self, tmp_path: Path) -> None:
        (tmp_path / "value").write_text("40")
        async with MontyEnvironment(
            scope="turn", inputs=Variable("params"), mount=MontyMount(host_path=tmp_path, virtual_path="/data")
        ) as env:
            agent = Agent("a", tools=[SandboxCodeTool(env)])
            config = _script(
                _run_code("x = base\nbase = 0\nopen('/data/value', 'w').write('0')"),
                _run_code("x + base + int(open('/data/value').read())"),
            )
            await agent.ask("calculate", config=config, variables={"params": {"base": 1}})
            assert _outputs(config) == ["1", "42"]

    async def test_rejected_steps_keep_last_successful_snapshot(self) -> None:
        async with MontyEnvironment(
            scope="turn", max_snapshot_bytes=16_384, max_processes=1, limits={"max_total_sleep_secs": 0}
        ) as env:
            agent = Agent("a", tools=[SandboxCodeTool(env)])
            config = _script(
                _run_code("data = [40]\nlen(data)"),
                _run_code("data.append(1)\n1 / 0"),
                _run_code("data.append(1)\n'!' * 100001"),
                _run_code("data.append(1)\nlarge = 'x' * 100000"),
                _run_code("data.append(1)\nimport time\ntime.sleep(10)"),
                _run_code("sum(data) + 2"),
            )
            await agent.ask("recover", config=config)
            initial, error, output, state, timeout, recovered = _outputs(config)
            assert initial == "1"
            assert "ZeroDivisionError" in error
            assert "result is too large" in output
            assert "snapshot" in state and "exit code: 1" in state
            assert "TimeoutError" in timeout
            assert recovered == "42"
