# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from ag2 import Agent, MemoryStream, TextInput, Variable
from ag2.context import ConversationContext
from ag2.events import ToolCallEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MontyEnvironment, MontyMount, SandboxCodeTool
from ag2.tools.sandbox import CodeAdapter, CommandSandbox, FileSandbox

if TYPE_CHECKING:
    import pydantic_monty as monty
else:
    monty = pytest.importorskip("pydantic_monty")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "language", "expected"),
    [
        ("print('total')\nsum(x * x for x in range(4))", "python", "total\n14"),
        ("print('start')\n1 / 0", "python", "start\nZeroDivisionError: division by zero\n[exit code: 1]"),
        ("echo nope", "bash", "Language 'bash' is not enabled. Available: ['python']\n[exit code: 2]"),
    ],
)
async def test_monty_tool(code: str, language: str, expected: str) -> None:
    arguments = json.dumps({"code": code, "language": language})
    call = ToolCallEvent("run_code", arguments=arguments)
    config = TrackingConfig(TestConfig([call], "done"))
    async with MontyEnvironment() as env:
        tool = SandboxCodeTool(env)
        await Agent("a", config=config, tools=[tool]).ask("compute")

    assert _tool_output(config) == expected
    assert tool.environment.supported_languages == ("python",)


@pytest.mark.asyncio
async def test_agent_imports_host_module_and_uses_external_lookup() -> None:
    code = "import stats\nstats.total([base, 22])"
    call = ToolCallEvent("run_code", arguments=json.dumps({"code": code, "language": "python"}))
    config = TrackingConfig(TestConfig([call], "done"))
    async with MontyEnvironment(
        external_modules={"stats": monty.ExternalModule({"total": sum})},
        external_lookup={"base": 20},
    ) as env:
        await Agent("a", config=config, tools=[SandboxCodeTool(env)]).ask("compute")
    assert _tool_output(config) == "42"


async def _stats_module() -> monty.ExternalModule:
    return monty.ExternalModule({"total": sum})


@pytest.mark.asyncio
async def test_async_module_factory_and_custom_print_destination() -> None:
    output = monty.CollectString()
    async with MontyEnvironment(
        external_modules={"stats": _stats_module}, print_callback=output, print_flush_interval=0
    ) as env:
        result = await CodeAdapter(env).run("import stats\nprint('progress')\nstats.total([20, 22])", "python")
    assert output.output == "progress\n"
    assert result.output == "42"


@pytest.mark.asyncio
async def test_checkout_and_feed_options() -> None:
    async with MontyEnvironment(
        type_check=True,
        type_check_format="concise",
        skip_type_check=Variable("skip"),
        assert_message_annotations=False,
    ) as env:
        adapter = CodeAdapter(env)
        context = ConversationContext(stream=MemoryStream(), variables={"skip": False})
        code = "total: str = 42\ntotal"
        error = await adapter.run(code, "python", context=context)
        assert error.exit_code == 1
        assert error.output.startswith("main.py:1:14: error[")
        context.variables["skip"] = True
        assert (await adapter.run(code, "python", context=context)).output == "42"
        assert (await adapter.run("assert 1 == 2", "python", context=context)).output == "AssertionError"


async def _agent_output(env: MontyEnvironment, code: str) -> str:
    call = ToolCallEvent("run_code", arguments=json.dumps({"code": code, "language": "python"}))
    config = TrackingConfig(TestConfig([call], "done"))
    await Agent("a", config=config, tools=[SandboxCodeTool(env)]).ask("compute")
    return _tool_output(config)


def _tool_output(config: TrackingConfig) -> str:
    batch = config.calls[1].messages[-1]
    assert isinstance(batch, ToolResultsEvent)
    [result] = batch.results
    [part] = result.result.parts
    assert isinstance(part, TextInput)
    return part.content


@pytest.mark.asyncio
async def test_worker_startup_is_deferred_until_execution(tmp_path: Path) -> None:
    async with MontyEnvironment(binary_path=tmp_path / "missing") as env, env.open() as sandbox:
        with pytest.raises(RuntimeError, match="failed to spawn"):
            await sandbox.run_code("42", "python")


@pytest.mark.asyncio
async def test_agents_share_capacity_but_not_globals() -> None:
    started, release = asyncio.Event(), asyncio.Event()
    env = MontyEnvironment(
        max_processes=1, checkout_timeout=0.1, external_lookup={"started": started.set, "release": release.wait}
    )
    first = asyncio.create_task(_agent_output(env, "private = 1\nstarted()\nawait release()\nprivate"))
    try:
        async with asyncio.timeout(5):
            await started.wait()
            busy = await _agent_output(env, "42")
            assert "TimeoutError" in busy and "[exit code: 1]" in busy
            release.set()
            assert await first == "1"
            assert "NameError" in await _agent_output(env, "private")
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        await env.aclose()
    await env.aclose()
    async with env:
        assert await _agent_output(env, "42") == "42"


@pytest.mark.asyncio
async def test_adapter_deadline_includes_sleep_and_releases_worker() -> None:
    async with MontyEnvironment(max_processes=1) as env:
        async with asyncio.timeout(2):
            result = await CodeAdapter(env, timeout=0.1).run("import time\ntime.sleep(5)", "python")
            assert result.exit_code == 1 and "TimeoutError" in result.output
            assert (await CodeAdapter(env).run("42", "python")).output == "42"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["'x' * 100001", "['x' * 1000] * 200", "[set()] * 15000"])
async def test_large_final_expression_is_bounded(code: str) -> None:
    async with MontyEnvironment() as env:
        result = await CodeAdapter(env).run(code, "python")
        assert result.exit_code == 1
        assert "too large" in result.output and len(result.output) < 200


@pytest.mark.asyncio
async def test_read_only_mount_opens_for_each_session(tmp_path: Path) -> None:
    root = tmp_path / "current"
    mount = MontyMount(host_path=root, virtual_path="/work", mode="read-only")
    env = MontyEnvironment(mount=mount, cwd="/work/data")
    data = root / "data"
    data.mkdir(parents=True)
    report = data / "report.txt"
    report.write_text("42")
    async with MontyEnvironment() as restricted:
        denied = await CodeAdapter(restricted).run(f"open({str(report)!r}).read()", "python")
    assert denied.exit_code == 1
    assert "PermissionError" in denied.output

    async with env, env.open() as sandbox:
        result = await sandbox.run_code("open('report.txt', 'w').write('edited')", "python")
        assert result.exit_code == 1
        assert "PermissionError" in result.output
        assert (await sandbox.run_code("open('report.txt').read()", "python")).output == "42"
        # A reused descriptor would still point at the old directory.
        root.rename(tmp_path / "previous")
        data.mkdir(parents=True)
        report.write_text("updated")
        assert (await sandbox.run_code("open('report.txt').read()", "python")).output == "updated"


@pytest.mark.asyncio
async def test_overlay_is_discarded_after_each_run(tmp_path: Path) -> None:
    report = tmp_path / "report.txt"
    report.write_text("original")
    mount = MontyMount(host_path=str(tmp_path), virtual_path="/work")
    async with MontyEnvironment(mount=[mount]) as env:
        adapter = CodeAdapter(env)
        code = "from pathlib import Path\np = Path('/work/report.txt')\np.write_text('edited')\np.read_text()"
        assert (await adapter.run(code, "python")).output == "edited"
        assert (await adapter.run("open('/work/report.txt').read()", "python")).output == "original"
    assert report.read_text() == "original"


@pytest.mark.asyncio
async def test_mount_memory_limit(tmp_path: Path) -> None:
    (tmp_path / "data").write_text("x" * 5000)
    mount = MontyMount(host_path=tmp_path, virtual_path="/work", memory_usage_limit=1024)
    async with MontyEnvironment(mount=mount) as env:
        result = await CodeAdapter(env).run("open('/work/data').read()", "python")
        assert result.exit_code == 1 and "MemoryError" in result.output


@pytest.mark.asyncio
async def test_mounts_have_independent_write_limits(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "value").write_text("hello")
    env = MontyEnvironment(
        mount=[
            MontyMount(host_path=source, virtual_path="/in", mode="read-only"),
            MontyMount(host_path=target, virtual_path="/out", mode="read-write", write_bytes_limit=5),
        ]
    )
    adapter = CodeAdapter(env)
    code = "from pathlib import Path\nPath('/out/result').write_text(Path('/in/value').read_text())"
    assert (await adapter.run(code, "python")).exit_code == 0
    assert (target / "result").read_text() == "hello"
    (source / "value").write_text("too long")
    assert (await adapter.run(code, "python")).exit_code == 1
    await env.aclose()


@pytest.mark.asyncio
async def test_virtual_files_and_clock_through_agent() -> None:
    fs = monty.OSAccess([monty.MemoryFile("/data/price", content="21")])
    env = MontyEnvironment(
        os=fs,
        os_policy={"datetime": datetime(2025, 1, 2)},
        cwd=Variable("directory"),
        inputs=Variable("values"),
        script_name="invoice.py",
    )
    code = "from datetime import date\nprint(__file__, date.today())\nint(open('price').read()) * count"
    call = ToolCallEvent("run_code", arguments=json.dumps({"code": code, "language": "python"}))
    config = TrackingConfig(TestConfig([call], "done"))
    agent = Agent("a", config=config, tools=[SandboxCodeTool(env)])
    async with env:
        await agent.ask("compute", variables={"directory": "/data", "values": {"count": 2}})
    assert _tool_output(config) == "/data/invoice.py 2025-01-02\n42"


@pytest.mark.asyncio
async def test_type_checking_and_input_stubs() -> None:
    async with MontyEnvironment(type_check=True, type_check_stubs="amount: int", inputs={"amount": 41}) as env:
        adapter = CodeAdapter(env)
        assert (await adapter.run("amount + 1", "python")).output == "42"
        error = await adapter.run("total: str = amount", "python")
    assert error.exit_code == 1
    assert "str" in error.output


@pytest.mark.asyncio
async def test_limits_resolve_per_call_and_cannot_extend_adapter_timeout() -> None:
    environment = MontyEnvironment(limits=Variable("budget"))
    adapter = CodeAdapter(environment, timeout=0.1)
    with pytest.raises(ValueError, match="requires a context"):
        await adapter.run("42", "python")
    context = ConversationContext(stream=MemoryStream())
    with pytest.raises(KeyError, match="budget"):
        await adapter.run("42", "python", context=context)
    budget = {"max_feed_duration_secs": 5}
    context.variables["budget"] = budget
    async with asyncio.timeout(2):
        result = await adapter.run("while True: pass", "python", context=context)
    assert "TimeoutError" in result.output
    assert budget == {"max_feed_duration_secs": 5}
    context.variables["budget"] = {"max_recursion_depth": 5}
    result = await adapter.run("def f(n): return f(n-1) if n else 0\nf(20)", "python", context=context)
    await environment.aclose()
    assert "RecursionError" in result.output


@pytest.mark.asyncio
async def test_sessions_are_isolated_even_within_one_open_sandbox() -> None:
    async with MontyEnvironment() as env, env.open() as sandbox:
        assert not isinstance(sandbox, (CommandSandbox, FileSandbox))
        assert (await sandbox.run_code("private = 42", "python")).exit_code == 0
        result = await sandbox.run_code("private", "python")
        assert result.exit_code == 1
        assert "NameError" in result.output
        assert (await sandbox.run_code("42", "bash")).exit_code == 2
        assert (await sandbox.run_code("False", "python")).output == "False"
    with pytest.raises(RuntimeError, match="not open"):
        await sandbox.run_code("42", "python")


@pytest.mark.asyncio
async def test_timeout_and_cancellation_release_sessions(tmp_path: Path) -> None:
    directory = tmp_path / "mounted"
    directory.mkdir()
    started = asyncio.Event()
    environment = MontyEnvironment(
        mount=MontyMount(host_path=directory, virtual_path="/data"),
        max_processes=1,
        external_lookup={"started": started.set},
    )
    result = await CodeAdapter(environment, timeout=0.05).run("while True: pass", "python")
    assert result.exit_code == 1
    assert "TimeoutError" in result.output

    async with environment, environment.open() as sandbox:
        async with asyncio.timeout(5):
            task = asyncio.create_task(sandbox.run_code("import time\nstarted()\ntime.sleep(10)", "python"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        directory.rename(tmp_path / "old")
        directory.mkdir()
        (directory / "value").write_text("42")
        async with asyncio.timeout(2):
            assert (await sandbox.run_code("open('/data/value').read()", "python")).output == "42"
