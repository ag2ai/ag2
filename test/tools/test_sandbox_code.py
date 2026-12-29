# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from dataclasses import dataclass, field
from inspect import Parameter, signature
from pathlib import Path

import pytest
from dirty_equals import IsPartialDict
from pydantic import ValidationError

from ag2 import Agent, Context
from ag2.context import ConversationContext
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import LocalEnvironment, SandboxCodeTool
from ag2.tools.code import CodeLanguage, CodeRunResult
from ag2.tools.sandbox import LanguageRunner
from ag2.tools.types import FunctionToolSchema


@dataclass
class RecordingEnvironment:
    supported_languages: tuple[CodeLanguage, ...] = ("python",)
    calls: list[tuple[str, CodeLanguage]] = field(default_factory=list)

    async def run(
        self, code: str, language: CodeLanguage, *, context: ConversationContext | None = None
    ) -> CodeRunResult:
        self.calls.append((code, language))
        return CodeRunResult("custom output", 0)


class TestSandboxCodeToolConstruction:
    def test_environment_is_required(self) -> None:
        # Running model-generated code locally must never be an implicit default.
        assert signature(SandboxCodeTool).parameters["environment"].default is Parameter.empty

    def test_environment_preserved(self) -> None:
        env = RecordingEnvironment()
        assert SandboxCodeTool(env).environment is env

    def test_empty_languages_cannot_produce_an_empty_enum(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="at least one language"):
            SandboxCodeTool(RecordingEnvironment(supported_languages=()))
        with pytest.raises(ValueError, match="at least one language"):
            SandboxCodeTool(LocalEnvironment(tmp_path), languages=())

    @pytest.mark.asyncio
    async def test_languages_are_advertised_once_in_order(self, context: Context, tmp_path: Path) -> None:
        languages: tuple[CodeLanguage, ...] = ("bash", "python", "bash")
        for sandbox in (
            SandboxCodeTool(RecordingEnvironment(supported_languages=languages)),
            SandboxCodeTool(LocalEnvironment(tmp_path), languages=languages),
        ):
            [schema] = await sandbox.schemas(context)
            assert isinstance(schema, FunctionToolSchema)
            assert schema.function.description.endswith("Supported languages: bash, python.")
            assert schema.function.parameters == IsPartialDict({
                "properties": IsPartialDict({"language": IsPartialDict({"enum": ["bash", "python"]})})
            })


@pytest.mark.asyncio
class TestSandboxCodeToolExecution:
    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            ("print(42)", "42"),
            ("print('boom'); raise SystemExit(7)", "boom\n[exit code: 7]"),
            ("raise SystemExit(7)", "[exit code: 7]"),
        ],
    )
    async def test_model_receives_exit_code_only_on_failure(self, tmp_path: Path, code: str, expected: str) -> None:
        call = ToolCallEvent(name="run_code", arguments=json.dumps({"code": code, "language": "python"}))
        config = TrackingConfig(TestConfig(call, "done"))
        runner = LanguageRunner(inline_argv=(sys.executable, "-c"))
        tool = SandboxCodeTool(LocalEnvironment(tmp_path), runners={"python": runner})
        agent = Agent("a", config=config, tools=[tool])

        await agent.ask("run")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])

    @pytest.mark.parametrize("name", ["run_code", "my_runner"])
    async def test_custom_environment_receives_call(self, name: str) -> None:
        env = RecordingEnvironment()
        tool = SandboxCodeTool(env, name=name)
        assert tool.name == name
        call = ToolCallEvent(name=name, arguments='{"code":"print(1)","language":"python"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[tool])

        await agent.ask("run")

        assert env.calls == [("print(1)", "python")]
        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "custom output")])

    async def test_disabled_language_reports_failure_without_executing(self, tmp_path: Path) -> None:
        tool = SandboxCodeTool(LocalEnvironment(tmp_path), languages=("python",))
        call = ToolCallEvent(name="run_code", arguments='{"code":"touch unexpected","language":"bash"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[tool])

        await agent.ask("run")

        _, follow_up = config.calls
        expected = "Language 'bash' is not enabled. Available: ['python']\n[exit code: 2]"
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])
        assert not (tmp_path / "unexpected").exists()

    async def test_unknown_language_rejected_before_execution(self) -> None:
        env = RecordingEnvironment()
        call = ToolCallEvent(name="run_code", arguments='{"code":"42","language":"ocaml"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[SandboxCodeTool(env)])

        with pytest.raises(ValidationError, match="language"):
            await agent.ask("run")

        assert not env.calls
