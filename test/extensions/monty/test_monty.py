# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import shlex
import subprocess
import sys
import sysconfig
from dataclasses import asdict
from datetime import datetime
from pathlib import Path, PurePosixPath

import pytest
from dirty_equals import IsStr

pytest.importorskip("pydantic_monty")

import pydantic_monty as monty

from ag2 import Agent, Context, TextInput, Variable
from ag2.events import (
    ModelRequest,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultsEvent,
)
from ag2.extensions.monty import MontyEnvironment, MontyMount
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools import SandboxCodeTool
from ag2.tools.code import CodeLanguage, CodeRunResult
from ag2.tools.sandbox import CommandSandbox, FileSandbox, InterpreterAdapter
from ag2.tools.types import FunctionToolSchema
from test.extensions._helpers import assert_tool_round


def test_core_tools_do_not_load_monty_when_installed() -> None:
    subprocess.run(
        [sys.executable, "-c", "import sys, ag2.tools; assert 'pydantic_monty' not in sys.modules"],
        check=True,
        timeout=30,
    )


async def _check_agent(
    env: MontyEnvironment,
    code: str,
    expected: str,
    *,
    language: str = "python",
    variables: dict[str, object] | None = None,
) -> None:
    call = ToolCallEvent("run_code", arguments=json.dumps({"code": code, "language": language}))
    config = TrackingConfig(TestConfig(call, "done"))
    reply = await Agent("a", config=config, tools=[SandboxCodeTool(env)]).ask("compute", variables=variables)

    assert reply.body == "done"
    first, follow_up = config.calls
    assert first.messages == (ModelRequest([TextInput("compute")]),)
    assert_tool_round(first, follow_up, call, expected)


async def _stats_module() -> monty.ExternalModule:
    return monty.ExternalModule({"total": sum})


class TestMontyConfiguration:
    def test_unsupported_language_cannot_produce_an_empty_schema(self) -> None:
        with pytest.raises(ValueError, match="No enabled language"):
            SandboxCodeTool(MontyEnvironment(), languages=("bash",))

    @pytest.mark.parametrize("limit", [0, -1])
    def test_snapshot_limit_must_be_positive(self, limit: int) -> None:
        with pytest.raises(ValueError, match="max_snapshot_bytes must be positive"):
            MontyEnvironment(max_snapshot_bytes=limit)


@pytest.mark.asyncio
class TestMontyExecution:
    @pytest.mark.parametrize(
        ("code", "language", "expected"),
        [
            ("print('total')\nsum(x * x for x in range(4))", "python", "total\n14"),
            ("import sys\nprint('out')\nprint('err', file=sys.stderr)\n42", "python", "out\nerr\n42"),
            ("print('start')\n1 / 0", "python", "start\nZeroDivisionError: division by zero\n[exit code: 1]"),
            ("echo nope", "bash", "Language 'bash' is not enabled. Available: ['python']\n[exit code: 2]"),
        ],
    )
    async def test_monty_tool(self, code: str, language: str, expected: str) -> None:
        async with MontyEnvironment() as env:
            await _check_agent(env, code, expected, language=language)

    @pytest.mark.parametrize("languages", [None, ("python", "bash")])
    async def test_only_python_is_advertised(
        self, context: Context, languages: tuple[CodeLanguage, ...] | None
    ) -> None:
        tool = SandboxCodeTool(MontyEnvironment(), languages=languages)
        [schema] = await tool.schemas(context)
        assert tool.environment.supported_languages == ("python",)
        assert isinstance(schema, FunctionToolSchema)
        assert asdict(schema) == {
            "type": "function",
            "function": {
                "name": "run_code",
                "output_schema": {"type": "string"},
                "description": "Execute code in a sandboxed environment. Supported languages: python.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"title": "Code", "type": "string"},
                        "language": {"title": "Language", "type": "string", "enum": ["python"]},
                    },
                    "required": ["code", "language"],
                },
            },
            "defer_loading": False,
        }

    async def test_agent_imports_host_module_and_uses_external_lookup(self) -> None:
        async with MontyEnvironment(
            external_modules={"stats": monty.ExternalModule({"total": sum})}, external_lookup={"base": 20}
        ) as env:
            await _check_agent(env, "import stats\nstats.total([base, 22])", "42")

    async def test_async_module_factory_and_custom_print_destination(self) -> None:
        output = monty.CollectString()
        async with MontyEnvironment(
            external_modules={"stats": _stats_module}, print_callback=output, print_flush_interval=0
        ) as env:
            await _check_agent(env, "import stats\nprint('progress')\nstats.total([20, 22])", "42")
        assert output.output == "progress\n"

    async def test_skip_type_check_resolves_per_call(self, context: Context) -> None:
        async with MontyEnvironment(
            type_check=True, type_check_format="concise", skip_type_check=Variable("skip")
        ) as env:
            adapter = InterpreterAdapter(env)
            context.variables["skip"] = False
            code = "total: str = 42\ntotal"
            error = await adapter.run(code, "python", context=context)
            assert asdict(error) == {
                "output": IsStr(regex=r"main\.py:1:14: error\[invalid-assignment\].*42.*str.*\s*"),
                "exit_code": 1,
            }
            context.variables["skip"] = True
            assert await adapter.run(code, "python", context=context) == CodeRunResult("42", 0)

    async def test_assertion_annotations_can_be_disabled(self) -> None:
        async with MontyEnvironment(assert_message_annotations=False) as env:
            result = await InterpreterAdapter(env).run("assert 1 == 2", "python")
        assert result == CodeRunResult("AssertionError", 1)

    async def test_type_checking_and_input_stubs(self) -> None:
        async with MontyEnvironment(type_check=True, type_check_stubs="amount: int", inputs={"amount": 41}) as env:
            adapter = InterpreterAdapter(env)
            assert await adapter.run("amount + 1", "python") == CodeRunResult("42", 0)
            error = await adapter.run("total: str = amount", "python")
        assert asdict(error) == {
            "output": IsStr(regex=r"(?s)error\[invalid-assignment\].*int.*str.*total: str = amount.*"),
            "exit_code": 1,
        }

    async def test_environment_accepts_monty_1_7_options(self, tmp_path: Path) -> None:
        output = monty.CollectString()
        async with MontyEnvironment(
            binary_path=None,
            min_processes=1,
            max_processes=2,
            checkout_timeout=5,
            request_timeout=5,
            execution_clock="wall",
            max_checkouts_per_worker=10,
            feed_duration_limit_grace=1,
            turn_duration_limit_grace=1,
            stream_async_calls=False,
            pre_warm=0,
            script_name="total.py",
            limits={"max_feed_duration_secs": 5},
            type_check=True,
            type_check_stubs="amount: int",
            type_check_format="concise",
            type_check_color=False,
            assert_message_annotations=False,
            print_flush_interval=0,
            os_policy={"datetime": datetime(2025, 1, 2)},
            external_modules={"stats": _stats_module},
            inputs={"amount": 40},
            external_lookup={"extra": 2},
            print_callback=output,
            mount=MontyMount(host_path=tmp_path, virtual_path="/data"),
            cwd="/data",
            os=None,
            skip_type_check=True,
        ) as env:
            code = "import stats\nprint(__file__)\nstats.total([amount, extra])"
            assert await InterpreterAdapter(env).run(code, "python") == CodeRunResult("42", 0)
        assert output.output == "/data/total.py\n"


@pytest.mark.asyncio
class TestMontyLimits:
    async def test_adapter_deadline_includes_sleep_and_releases_worker(self) -> None:
        async with MontyEnvironment(max_processes=1) as env, asyncio.timeout(2):
            result = await InterpreterAdapter(env, timeout=0.1).run("import time\ntime.sleep(5)", "python")
            assert result == CodeRunResult("TimeoutError: execution exceeded 0.1s", 1)
            assert await InterpreterAdapter(env).run("42", "python") == CodeRunResult("42", 0)

    @pytest.mark.parametrize(
        "code",
        [
            "'x' * 100001",
            "['x' * 1000] * 200",
            "{'key': 'x' * 100001}",
            "[set()] * 15000",
            "print('x' * 100000)",
            "print('x' * 99999)\n1",
            "raise ValueError('x' * 100001)",
        ],
    )
    async def test_combined_result_is_bounded(self, code: str) -> None:
        async with MontyEnvironment() as env:
            result = await InterpreterAdapter(env).run(code, "python")
        assert result == CodeRunResult("Monty result is too large", 1)

    async def test_deeply_nested_results_are_rejected(self) -> None:
        async with MontyEnvironment() as env:
            result = await InterpreterAdapter(env).run("x = 0\nfor _ in range(65): x = [x]\nx", "python")
        assert result == CodeRunResult("Monty result is too large or deeply nested", 1)

    async def test_values_at_the_rendering_boundary_are_accepted(self) -> None:
        async with MontyEnvironment() as env:
            adapter = InterpreterAdapter(env)
            assert await adapter.run("[0] * 33333", "python") == CodeRunResult(str([0] * 33333), 0)
            assert await adapter.run("print('😀' * 99998)\n1", "python") == CodeRunResult("😀" * 99998 + "\n1", 0)

    async def test_variable_limits_require_context(self) -> None:
        async with MontyEnvironment(limits=Variable("budget")) as env:
            with pytest.raises(ValueError, match="requires a context"):
                await InterpreterAdapter(env).run("42", "python")

    async def test_missing_limits_variable_raises_key_error(self, context: Context) -> None:
        async with MontyEnvironment(limits=Variable("budget")) as env:
            with pytest.raises(KeyError, match="budget"):
                await InterpreterAdapter(env).run("42", "python", context=context)

    async def test_limits_resolve_per_call(self, context: Context) -> None:
        code = "def f(n): return f(n-1) if n else 0\nf(20)"
        async with MontyEnvironment(limits=Variable("budget")) as env:
            adapter = InterpreterAdapter(env)
            context.variables["budget"] = {"max_recursion_depth": 50}
            assert await adapter.run(code, "python", context=context) == CodeRunResult("0", 0)
            context.variables["budget"] = {"max_recursion_depth": 5}
            result = await adapter.run(code, "python", context=context)
            assert result == CodeRunResult("RecursionError: maximum recursion depth exceeded", 1)

    async def test_adapter_deadline_caps_limits_without_mutating_them(self, context: Context) -> None:
        budget = {"max_feed_duration_secs": 5}
        context.variables["budget"] = budget
        async with MontyEnvironment(limits=Variable("budget")) as env, asyncio.timeout(2):
            adapter = InterpreterAdapter(env, timeout=0.1)
            result = await adapter.run("while True: pass", "python", context=context)
        assert asdict(result) == {"output": IsStr(regex=r"TimeoutError: .+"), "exit_code": 1}
        assert budget == {"max_feed_duration_secs": 5}

    async def test_longer_adapter_timeout_does_not_extend_interpreter_limit(self) -> None:
        async with MontyEnvironment(limits={"max_feed_duration_secs": 0.05}) as env, asyncio.timeout(2):
            result = await InterpreterAdapter(env, timeout=60).run("while True: pass", "python")
            assert asdict(result) == {
                "output": IsStr(regex=r"TimeoutError: feed time limit exceeded: .+"),
                "exit_code": 1,
            }


@pytest.mark.asyncio
class TestMontyMounts:
    async def test_read_only_mount_opens_for_each_session(self, tmp_path: Path) -> None:
        root = tmp_path / "current"
        mount = MontyMount(host_path=root, virtual_path=PurePosixPath("/work"), mode="read-only")
        env = MontyEnvironment(mount=mount, cwd=PurePosixPath("/work/data"))
        data = root / "data"
        data.mkdir(parents=True)
        report = data / "report.txt"
        report.write_text("42")
        async with MontyEnvironment() as restricted:
            denied = await InterpreterAdapter(restricted).run(f"open({str(report)!r}).read()", "python")
        assert asdict(denied) == {"output": IsStr(regex=r"PermissionError: .*report\.txt.*"), "exit_code": 1}

        async with env, env.open_interpreter() as sandbox:
            result = await sandbox.run_code("open('report.txt', 'w').write('edited')", "python")
            assert asdict(result) == {
                "output": IsStr(regex=r"PermissionError: .*Read-only file system.*report\.txt.*"),
                "exit_code": 1,
            }
            assert await sandbox.run_code("open('report.txt').read()", "python") == CodeRunResult("42", 0)
            # A reused descriptor would still point at the old directory.
            root.rename(tmp_path / "previous")
            data.mkdir(parents=True)
            report.write_text("updated")
            assert await sandbox.run_code("open('report.txt').read()", "python") == CodeRunResult("updated", 0)

    async def test_overlay_is_discarded_after_each_run(self, tmp_path: Path) -> None:
        report = tmp_path / "report.txt"
        report.write_text("original")
        mount = MontyMount(host_path=str(tmp_path), virtual_path="/work")
        async with MontyEnvironment(mount=[mount]) as env:
            adapter = InterpreterAdapter(env)
            code = "from pathlib import Path\np = Path('/work/report.txt')\np.write_text('edited')\np.read_text()"
            assert await adapter.run(code, "python") == CodeRunResult("edited", 0)
            assert await adapter.run("open('/work/report.txt').read()", "python") == CodeRunResult("original", 0)
        assert report.read_text() == "original"

    async def test_mount_memory_limit(self, tmp_path: Path) -> None:
        (tmp_path / "data").write_text("x" * 5000)
        mount = MontyMount(host_path=tmp_path, virtual_path="/work", memory_usage_limit=1024)
        async with MontyEnvironment(mount=mount) as env:
            result = await InterpreterAdapter(env).run("open('/work/data').read()", "python")
            assert result == CodeRunResult("MemoryError: mount memory usage limit of 1 KB exceeded", 1)

    async def test_mounts_have_independent_write_limits(self, tmp_path: Path) -> None:
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()
        (source / "value").write_text("hello")
        async with MontyEnvironment(
            mount=[
                MontyMount(host_path=source, virtual_path="/in", mode="read-only"),
                MontyMount(host_path=target, virtual_path="/out", mode="read-write", write_bytes_limit=5),
            ]
        ) as env:
            adapter = InterpreterAdapter(env)
            code = "from pathlib import Path\nPath('/out/result').write_text(Path('/in/value').read_text())"
            assert await adapter.run(code, "python") == CodeRunResult("5", 0)
            assert (target / "result").read_text() == "hello"
            (source / "value").write_text("too long")
            result = await adapter.run(code, "python")
            assert result == CodeRunResult("OSError: disk write limit of 5 bytes exceeded", 1)

    async def test_virtual_files_and_clock_through_agent(self) -> None:
        fs = monty.OSAccess([monty.MemoryFile("/data/price", content="21")])
        async with MontyEnvironment(
            os=fs,
            os_policy={"datetime": datetime(2025, 1, 2)},
            cwd=Variable("directory"),
            inputs=Variable("values"),
            script_name="invoice.py",
        ) as env:
            code = "from datetime import date\nprint(__file__, date.today())\nint(open('price').read()) * count"
            await _check_agent(
                env, code, "/data/invoice.py 2025-01-02\n42", variables={"directory": "/data", "values": {"count": 2}}
            )


@pytest.mark.asyncio
class TestMontyWorkerLifecycle:
    async def test_worker_startup_is_deferred_until_execution(self, tmp_path: Path) -> None:
        async with MontyEnvironment(binary_path=tmp_path / "missing") as env, env.open_interpreter() as sandbox:
            with pytest.raises(RuntimeError, match="failed to spawn"):
                await sandbox.run_code("42", "python")

    async def test_missing_mount_is_a_host_error_and_does_not_poison_pool(self, tmp_path: Path) -> None:
        directory = tmp_path / "missing"
        mount = MontyMount(host_path=directory, virtual_path="/data")
        async with MontyEnvironment(mount=mount, max_processes=1) as env, asyncio.timeout(5):
            with pytest.raises(TypeError, match="cannot open host path") as caught:
                await InterpreterAdapter(env).run("42", "python")

            call = ToolCallEvent("run_code", arguments='{"code":"42","language":"python"}')
            config = TrackingConfig(TestConfig(call, "done", raise_tool_errors=False))
            await Agent("a", config=config, tools=[SandboxCodeTool(env)]).ask("compute")
            _, follow_up = config.calls
            error, batch = follow_up.messages[-2:]
            expected = ToolErrorEvent.from_call(call, caught.value)
            assert (error, batch) == (expected, ToolResultsEvent([expected]))
            assert type(batch) is ToolResultsEvent
            [batched] = batch.results
            for event in (error, batched):
                assert type(event) is ToolErrorEvent and not event.result.final
                [part] = event.result.parts
                assert type(part) is TextInput and "cannot open host path" in part.content

            directory.mkdir()
            await _check_agent(env, "42", "42")

    @pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX file descriptor redirection")
    async def test_deadline_includes_waiting_for_worker_startup(self, tmp_path: Path) -> None:
        # Keep the pipe open on fd 3, but withhold the real worker's startup handshake.
        binary = Path(sysconfig.get_path("scripts")) / "monty"
        worker = tmp_path / "slow-worker"
        worker.write_text(f'#!/bin/sh\nexec 3>&1\nexec {shlex.quote(str(binary))} "$@" >/dev/null\n')
        worker.chmod(0o700)
        async with asyncio.timeout(5), MontyEnvironment(binary_path=worker) as env:
            result = await InterpreterAdapter(env, timeout=0.25).run("42", "python")
        assert result == CodeRunResult("TimeoutError: execution exceeded 0.25s", 1)

    async def test_expired_deadline_on_cold_start_allows_retry(self) -> None:
        async with MontyEnvironment(max_processes=1) as env, asyncio.timeout(5):
            result = await InterpreterAdapter(env, timeout=0).run("42", "python")
            assert result == CodeRunResult("TimeoutError: execution exceeded 0s", 1)
            assert await InterpreterAdapter(env).run("42", "python") == CodeRunResult("42", 0)

    async def test_agents_share_capacity_but_not_globals(self) -> None:
        gate = Gate()
        env = MontyEnvironment(max_processes=1, checkout_timeout=0.1, external_lookup={"pause": gate.pause})
        async with asyncio.timeout(5), env:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(_check_agent(env, "private = 1\nawait pause()\nprivate", "1"))
                try:
                    await gate.wait_until_running()
                    await _check_agent(
                        env,
                        "42",
                        "TimeoutError: no monty worker became available within the checkout timeout\n[exit code: 1]",
                    )
                finally:
                    gate.release()
            await _check_agent(env, "private", "NameError: name 'private' is not defined\n[exit code: 1]")
        await env.aclose()
        async with env:
            await _check_agent(env, "42", "42")

    async def test_sessions_are_isolated_even_within_one_open_sandbox(self) -> None:
        async with MontyEnvironment() as env, env.open_interpreter() as sandbox:
            assert not isinstance(sandbox, (CommandSandbox, FileSandbox))
            assert await sandbox.run_code("private = 42", "python") == CodeRunResult("", 0)
            result = await sandbox.run_code("private", "python")
            assert result == CodeRunResult("NameError: name 'private' is not defined", 1)
            assert await sandbox.run_code("42", "bash") == CodeRunResult("Monty only supports Python", 2)
            assert await sandbox.run_code("False", "python") == CodeRunResult("False", 0)
        with pytest.raises(RuntimeError, match="not open"):
            await sandbox.run_code("42", "python")

    async def test_timeout_and_cancellation_release_sessions(self, tmp_path: Path, signal: asyncio.Event) -> None:
        directory = tmp_path / "mounted"
        directory.mkdir()
        async with MontyEnvironment(
            mount=MontyMount(host_path=directory, virtual_path="/data"),
            max_processes=1,
            external_lookup={"started": signal.set},
        ) as env:
            result = await InterpreterAdapter(env, timeout=0.05).run("while True: pass", "python")
            assert asdict(result) == {"output": IsStr(regex=r"TimeoutError: .+"), "exit_code": 1}

            async with env.open_interpreter() as sandbox:
                async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
                    task = tasks.create_task(sandbox.run_code("import time\nstarted()\ntime.sleep(10)", "python"))
                    await signal.wait()
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                directory.rename(tmp_path / "old")
                directory.mkdir()
                (directory / "value").write_text("42")
                async with asyncio.timeout(2):
                    assert await sandbox.run_code("open('/data/value').read()", "python") == CodeRunResult("42", 0)
