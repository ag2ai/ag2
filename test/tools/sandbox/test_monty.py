# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import pytest

from ag2 import Agent, TextInput
from ag2.events import ToolCallEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MontyEnvironment, SandboxCodeTool
from ag2.tools.sandbox import CodeAdapter, CommandSandbox, FileSandbox

pytest.importorskip("pydantic_monty")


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
    tool = SandboxCodeTool(MontyEnvironment())
    await Agent("a", config=config, tools=[tool]).ask("compute")

    batch = config.calls[1].messages[-1]
    assert isinstance(batch, ToolResultsEvent)
    assert batch.results[0].result.parts == [TextInput(expected)]
    assert tool.environment.supported_languages == ("python",)


@pytest.mark.asyncio
async def test_sessions_are_isolated_even_within_one_open_sandbox() -> None:
    async with MontyEnvironment().open() as sandbox:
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
async def test_timeout_and_cancellation_release_sessions() -> None:
    environment = MontyEnvironment()
    result = await CodeAdapter(environment, timeout=0.05).run("while True: pass", "python")
    assert result.exit_code == 1
    assert "TimeoutError" in result.output

    async with environment.open() as sandbox:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.1):
                await sandbox.run_code("while True: pass", "python", timeout=3)
        async with asyncio.timeout(2):
            assert (await sandbox.run_code("40 + 2", "python")).output == "42"
