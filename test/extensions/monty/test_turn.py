# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from itertools import pairwise
from pathlib import Path
from typing import Annotated

import pytest

pytest.importorskip("pydantic_monty")

from ag2 import Agent, Context, Inject, MemoryStream, TextInput, Variable
from ag2.events import ModelResponse, ToolCallEvent, ToolCallsEvent, ToolResultEvent, ToolResultsEvent
from ag2.extensions.monty import MontyEnvironment, MontyMount
from ag2.testing import Gate, TestConfig, TrackingConfig, Turn
from ag2.tools import SandboxCodeTool, tool
from ag2.tools.code import CodeRunResult
from ag2.tools.sandbox import InterpreterAdapter


def _run_code(code: str) -> ToolCallEvent:
    return ToolCallEvent("run_code", arguments=json.dumps({"language": "python", "code": code}))


def _script(*steps: Turn) -> TrackingConfig:
    return TrackingConfig(TestConfig(*steps, "done"))


def _outputs(config: TrackingConfig) -> list[str]:
    outputs: list[str] = []
    for before, after in pairwise(config.calls):
        response, calls, *events, batch = after.messages[len(before.messages) :]
        assert type(calls) is ToolCallsEvent
        assert response == ModelResponse(tool_calls=calls)
        assert type(batch) is ToolResultsEvent
        for event in events:
            if isinstance(event, ToolResultEvent):
                assert type(event) is ToolResultEvent and not event.result.final
        for call, result in zip(calls.calls, batch.results, strict=True):
            assert type(result) is ToolResultEvent
            assert not result.result.final
            [part] = result.result.parts
            assert type(part) is TextInput
            assert result == ToolResultEvent.from_call(call, part.content)
            assert result in events
            outputs.append(part.content)
    return outputs


async def _check_parallel_increments(agent: Agent[str], start: int, *, gate: Gate | None = None) -> None:
    config = _script(
        _run_code(f"x = {start}\nx"),
        *([gate] if gate else []),
        [_run_code("x += 1\nx"), _run_code("x += 1\nx")],
        _run_code("x"),
    )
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
    gate: Annotated[Gate, Inject()],
) -> str:
    paused.set_result(ctx)
    await gate.pause()
    return "resumed"


@pytest.mark.asyncio
class TestMontyTurn:
    async def test_default_is_still_one_session_per_call(self) -> None:
        async with MontyEnvironment() as env:
            agent = Agent("a", tools=[SandboxCodeTool(env)])
            config = _script(_run_code("x = 40\nx"), _run_code("x + 2"))
            await agent.ask("first", config=config)
            assert _outputs(config) == ["40", "NameError: name 'x' is not defined\n[exit code: 1]"]

    async def test_unscoped_context_cannot_start_a_turn(self, context: Context) -> None:
        async with MontyEnvironment(scope="turn") as env:
            for candidate in (None, context):
                with pytest.raises(ValueError, match="active agent turn"):
                    env.open_interpreter(candidate)

    async def test_same_turn_has_independent_snapshots_per_environment(self) -> None:
        agent = Agent("a", config=TestConfig("done"))
        async with (
            MontyEnvironment(scope="turn") as left,
            MontyEnvironment(scope="turn") as right,
            agent.run("go") as run,
        ):
            context = (await run.result()).context
            first, second = InterpreterAdapter(left), InterpreterAdapter(right)
            assert await first.run("x = 40", "python", context=context) == CodeRunResult("", 0)
            assert await second.run("x", "python", context=context) == CodeRunResult(
                "NameError: name 'x' is not defined", 1
            )
            assert await first.run("x + 2", "python", context=context) == CodeRunResult("42", 0)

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
            assert _outputs(second) == ["NameError: name 'x' is not defined\n[exit code: 1]"]
            with pytest.raises(ValueError, match="active agent turn"):
                env.open_interpreter(reply.context)

    async def test_parallel_calls_serialize_within_isolated_turns(self) -> None:
        gate = Gate()
        async with MontyEnvironment(scope="turn", max_processes=2) as env, asyncio.TaskGroup() as tasks:
            agent = Agent("a", tools=[SandboxCodeTool(env)])
            for start in (10, 20):
                tasks.create_task(_check_parallel_increments(agent, start, gate=gate))
            # Both turns must have committed their different values before either resumes.
            await gate.wait_until_running(2)
            gate.release()

    async def test_cancelled_step_keeps_snapshot_and_releases_only_worker(self, signal: asyncio.Event) -> None:
        gate = Gate()
        paused: asyncio.Future[Context] = asyncio.get_running_loop().create_future()
        async with (
            asyncio.timeout(10),
            MontyEnvironment(scope="turn", max_processes=1, external_lookup={"started": signal.set}) as env,
        ):
            agent = Agent("a", tools=[SandboxCodeTool(env), pause])
            config = _script(_run_code("x = 40\nx"), ToolCallEvent("pause"), _run_code("x + 2"))
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(agent.ask("compute", config=config, dependencies={"paused": paused, "gate": gate}))
                await gate.wait_until_running()
                context = paused.result()
                # A different turn can use the sole worker between steps.
                await _check_parallel_increments(agent, 20)
                adapter = InterpreterAdapter(env)
                step = tasks.create_task(
                    adapter.run("x = 0\nimport time\nstarted()\ntime.sleep(30)", "python", context=context)
                )
                await signal.wait()
                step.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await step
                gate.release()
            assert _outputs(config) == ["40", "resumed", "42"]

    async def test_cancelled_turn_releases_state_even_for_retained_tool_context(self) -> None:
        paused: asyncio.Future[Context] = asyncio.get_running_loop().create_future()
        async with asyncio.timeout(10), MontyEnvironment(scope="turn") as env:
            agent = Agent("a", tools=[SandboxCodeTool(env), pause])
            gate = Gate()
            config = _script(_run_code("x = 40\nx"), ToolCallEvent("pause"))
            async with asyncio.TaskGroup() as tasks:
                request = tasks.create_task(
                    agent.ask("compute", config=config, dependencies={"paused": paused, "gate": gate})
                )
                await gate.wait_until_running()
                context = paused.result()
                retained = env.open_interpreter(context)
                request.cancel()
            assert request.cancelled() and gate.cancelled
            assert _outputs(config) == ["40"]
            with pytest.raises(ValueError, match="active agent turn"):
                env.open_interpreter(context)
            async with retained:
                with pytest.raises(ValueError, match="active agent turn"):
                    await retained.run_code("x", "python")

    @pytest.mark.parametrize("same_turn", [True, False], ids=["turn-lock", "worker"])
    async def test_queued_step_cannot_run_after_turn_exit(self, same_turn: bool) -> None:
        gate = Gate()
        submitted, executed = asyncio.Event(), asyncio.Event()
        async with (
            asyncio.timeout(10),
            MontyEnvironment(
                scope="turn", max_processes=1, external_lookup={"pause": gate.pause, "executed": executed.set}
            ) as env,
            asyncio.TaskGroup() as tasks,
        ):
            agent = Agent("a", tools=[SandboxCodeTool(env)])
            adapter = InterpreterAdapter(env)
            async with agent.run("other", config=TestConfig("done")) as other:
                other_context = (await other.result()).context
                config = _script(_run_code("x = 40\nx"))
                try:
                    async with agent.run("compute", config=config) as run:
                        context = (await run.result()).context
                        assert _outputs(config) == ["40"]
                        # The same turn holds the lock; a different turn holds only the worker.
                        blocker = tasks.create_task(
                            adapter.run("await pause()", "python", context=context if same_turn else other_context)
                        )
                        await gate.wait_until_running()
                        queued = tasks.create_task(
                            _expect_expired_step(adapter, "executed()\nx + 2", context, submitted=submitted)
                        )
                        await submitted.wait()
                    blocker.cancel()
                finally:
                    gate.release()
        assert blocker.cancelled()
        assert not queued.cancelled()
        assert not executed.is_set()

    async def test_running_step_cannot_publish_after_turn_exit(self) -> None:
        gate = Gate()
        async with (
            asyncio.timeout(10),
            MontyEnvironment(scope="turn", external_lookup={"pause": gate.pause}) as env,
            asyncio.TaskGroup() as tasks,
        ):
            agent = Agent("a", config=TestConfig("done"))
            try:
                async with agent.run("compute") as run:
                    context = (await run.result()).context
                    step = tasks.create_task(
                        _expect_expired_step(InterpreterAdapter(env), "await pause()\n42", context)
                    )
                    await gate.wait_until_running()
            finally:
                gate.release()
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
        assert (tmp_path / "value").read_text() == "40"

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
            assert _outputs(config) == [
                "1",
                "ZeroDivisionError: division by zero\n[exit code: 1]",
                "Monty result is too large\n[exit code: 1]",
                "Monty snapshot too large. State unchanged; retain less data.\n[exit code: 1]",
                "TimeoutError: sleep limit exceeded: 10s > 0ns\n[exit code: 1]",
                "42",
            ]
