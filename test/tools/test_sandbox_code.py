# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, Context
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import LocalEnvironment, SandboxCodeTool
from ag2.tools.code import CodeEnvironment, CodeLanguage, CodeRunResult


class FakeEnv:
    """Tiny in-test backend satisfying the CodeEnvironment protocol."""

    def __init__(
        self,
        *,
        languages: tuple[CodeLanguage, ...] = ("python", "bash"),
        output: str = "",
        exit_code: int = 0,
    ) -> None:
        self._languages = languages
        self._output = output
        self._exit_code = exit_code
        self.calls: list[tuple[str, str]] = []

    @property
    def supported_languages(self) -> tuple[CodeLanguage, ...]:
        return self._languages

    async def run(self, code: str, language: CodeLanguage, *, context=None) -> CodeRunResult:
        self.calls.append((code, language))
        return CodeRunResult(output=self._output, exit_code=self._exit_code)


def _tool_call(code: str, language: str = "python") -> ToolCallEvent:
    return ToolCallEvent(
        arguments=json.dumps({"code": code, "language": language}),
        name="run_code",
    )


async def _check_tool_result(env: CodeEnvironment, code: str, expected: str) -> None:
    call = _tool_call(code)
    config = TrackingConfig(TestConfig([call], "done"))
    agent = Agent("a", config=config, tools=[SandboxCodeTool(env)])

    await agent.ask("run")

    config.mock.assert_called_with(ToolResultsEvent([ToolResultEvent.from_call(call, expected)]))


class TestSandboxCodeToolConstruction:
    def test_environment_is_required(self) -> None:
        with pytest.raises(TypeError, match="environment"):
            SandboxCodeTool()  # type: ignore[call-arg]

    def test_environment_preserved(self) -> None:
        env = FakeEnv()
        sandbox = SandboxCodeTool(env)
        assert sandbox.environment is env

    def test_empty_languages_cannot_produce_an_empty_enum(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="at least one language"):
            SandboxCodeTool(FakeEnv(languages=()))
        with pytest.raises(ValueError, match="at least one language"):
            SandboxCodeTool(LocalEnvironment(tmp_path), languages=())

    @pytest.mark.asyncio
    async def test_languages_are_advertised_once_in_order(self, context: Context, tmp_path: Path) -> None:
        languages: tuple[CodeLanguage, ...] = ("bash", "python", "bash")
        for sandbox in (
            SandboxCodeTool(FakeEnv(languages=languages)),
            SandboxCodeTool(LocalEnvironment(tmp_path), languages=languages),
        ):
            [schema] = await sandbox.schemas(context)
            assert schema.function.description.endswith("Supported languages: bash, python.")
            assert schema.function.parameters == IsPartialDict({
                "properties": IsPartialDict({"language": IsPartialDict({"enum": ["bash", "python"]})})
            })

    def test_custom_name_used(self) -> None:
        sandbox = SandboxCodeTool(FakeEnv(), name="my_runner")
        assert sandbox.name == "my_runner"


@pytest.mark.asyncio
class TestSandboxCodeToolExecution:
    @pytest.mark.parametrize(
        ("output", "exit_code", "expected"),
        [
            ("42", 0, "42"),
            ("boom", 7, "boom\n[exit code: 7]"),
            ("", 7, "[exit code: 7]"),
        ],
    )
    async def test_model_receives_exit_code_only_on_failure(self, output: str, exit_code: int, expected: str) -> None:
        env = FakeEnv(output=output, exit_code=exit_code)
        await _check_tool_result(env, "print(42)", expected)

    async def test_custom_environment_receives_call(self) -> None:
        env = FakeEnv(languages=("python",), output="custom output")
        await _check_tool_result(env, "print(1)", "custom output")
        assert env.calls == [("print(1)", "python")]
