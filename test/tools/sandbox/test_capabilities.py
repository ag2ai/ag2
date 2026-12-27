# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from inspect import isabstract
from pathlib import Path, PurePosixPath
from typing import Protocol, Self, assert_type

import pytest
from pydantic import JsonValue

from ag2 import Agent
from ag2.context import ConversationContext
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import SandboxCodeTool
from ag2.tools.code import CodeLanguage, CodeRunResult
from ag2.tools.sandbox import (
    CallbackSandbox,
    CodeAdapter,
    CodeSandbox,
    CommandSandbox,
    ExecResult,
    FileSandbox,
    HostCallback,
    InterpreterAdapter,
    InterpreterFactory,
    LocalEnvironment,
    Sandbox,
    SandboxFactory,
)
from ag2.tools.sandbox.adapter import ShellAdapter
from ag2.tools.types import FunctionDefinition
from test.tools.sandbox._helpers import RecordingFactory, RecordingSandbox


class Interpreter:
    def __init__(self, tenant: str) -> None:
        self.tenant = tenant

    async def run_code(self, code: str, language: CodeLanguage, *, timeout: float | None = None) -> CodeRunResult:
        return CodeRunResult(f"{self.tenant}: {language}: {code} (timeout={timeout})", 0)


class InterpreterEnvironment:
    def __init__(self) -> None:
        self.opened: list[str] = []
        self.closed: list[str] = []

    @asynccontextmanager
    async def open_interpreter(self, context: ConversationContext | None = None) -> AsyncGenerator[Interpreter]:
        tenant = str(context.variables["tenant"]) if context else "default"
        self.opened.append(tenant)
        try:
            yield Interpreter(tenant)
        finally:
            self.closed.append(tenant)


class LegacyInterpreterEnvironment(InterpreterEnvironment):
    # This name predates the optional interpreter language declaration.
    supported_languages = None
    interpreter_languages = None


class InterpreterWithLanguageMethod(InterpreterEnvironment):
    def interpreter_languages(self) -> tuple[str, ...]:
        return ("python",)


@pytest.mark.asyncio
class TestInterpreterAdapter:
    @pytest.mark.parametrize("factory", [LegacyInterpreterEnvironment, InterpreterWithLanguageMethod])
    async def test_unrelated_language_attributes_are_ignored(self, factory: type[InterpreterEnvironment]) -> None:
        tool = SandboxCodeTool(factory(), languages=("javascript",))
        assert await tool.environment.run("42", "javascript") == CodeRunResult(
            "default: javascript: 42 (timeout=None)", 0
        )

    @pytest.mark.parametrize("timeout", [None, 5])
    async def test_opens_a_code_only_session_with_the_active_context(self, timeout: float | None) -> None:
        factory = InterpreterEnvironment()
        if timeout is None:
            tool = SandboxCodeTool(factory)
        else:
            tool = SandboxCodeTool(InterpreterAdapter(factory, timeout=timeout))
        call = ToolCallEvent(name="run_code", arguments='{"code":"print(42)","language":"python"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[tool])
        assert not factory.opened

        await agent.ask("compute", variables={"tenant": "alpha"})

        _, follow_up = config.calls
        expected = f"alpha: python: print(42) (timeout={timeout})"
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])
        assert factory.opened == factory.closed == ["alpha"]

    async def test_disabled_language_does_not_open_a_session(self) -> None:
        factory = InterpreterEnvironment()
        tool = SandboxCodeTool(factory)
        assert tool.environment.supported_languages == ("python",)
        result = await tool.environment.run("echo hello", "bash")
        assert result == CodeRunResult("Language 'bash' is not enabled. Available: ['python']", 2)
        assert not factory.opened

    async def test_enabled_language_does_not_need_a_file_runner(self) -> None:
        factory: InterpreterFactory = InterpreterEnvironment()
        tool = SandboxCodeTool(factory, languages=("javascript",))
        assert await tool.environment.run("42", "javascript") == CodeRunResult(
            "default: javascript: 42 (timeout=None)", 0
        )


def test_interpreter_rejects_command_runners() -> None:
    with pytest.raises(ValueError, match="runners"):
        SandboxCodeTool(InterpreterEnvironment(), runners={})


class DualSandbox(RecordingSandbox):
    async def run_code(self, code: str, language: CodeLanguage, *, timeout: float | None = None) -> CodeRunResult:
        if code == "fail":
            raise TypeError("interpreter failed")
        return CodeRunResult(f"{language}: {code} (timeout={timeout})", 0)


class DualFactory:
    def __init__(self) -> None:
        self.session = DualSandbox()
        self.closed = False

    @asynccontextmanager
    async def open(self, context: ConversationContext | None = None) -> AsyncGenerator[DualSandbox]:
        try:
            yield self.session
        finally:
            self.closed = True

    open_interpreter = open


class JobRunner(RecordingSandbox):
    async def run_code(self, job_id: int) -> None:
        pytest.fail("Job submission is not direct code execution")


class Execute(Protocol):
    async def __call__(
        self, argv: list[str], *, env: dict[str, str] | None = None, timeout: float | None = None
    ) -> ExecResult: ...


class CommandProxy:
    def __init__(self) -> None:
        self.backend = RecordingSandbox()
        self.workdir = self.backend.workdir
        self.host_workdir = self.backend.host_workdir
        self.aclose = self.backend.aclose
        self.put_file = self.backend.put_file
        self.remove_file = self.backend.remove_file

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.backend.aclose()

    def __getattr__(self, name: str) -> Execute:
        if name == "exec":
            return self.backend.exec
        raise AttributeError(name)


@pytest.mark.asyncio
class TestExplicitExecutionPath:
    async def test_same_factory_supports_both_adapters(self) -> None:
        factory = DualFactory()
        commands = SandboxCodeTool(factory).environment
        interpreter = SandboxCodeTool(InterpreterAdapter(factory, timeout=2.5)).environment

        assert await commands.run("42", "python") == CodeRunResult("ok", 0)
        assert await interpreter.run("42", "python") == CodeRunResult("python: 42 (timeout=2.5)", 0)
        assert factory.session.execs == [["python", "-c", "42"]]

    async def test_interpreter_failure_closes_session_without_command_retry(self) -> None:
        factory = DualFactory()
        with pytest.raises(TypeError, match="interpreter failed"):
            await InterpreterAdapter(factory).run("fail", "python")
        assert factory.closed
        assert not factory.session.execs

    async def test_command_runner_ignores_unrelated_run_code(self) -> None:
        sandbox = JobRunner()
        tool = SandboxCodeTool(RecordingFactory(sandbox))
        assert tool.environment.supported_languages == ("python", "bash")
        result = await tool.environment.run("print(42)", "python")
        assert result == CodeRunResult("ok", 0)
        assert sandbox.execs == [["python", "-c", "print(42)"]]

    async def test_both_command_adapters_support_delegated_exec(self) -> None:
        proxy = CommandProxy()
        # The proxy deliberately delegates exec via __getattr__.
        factory = RecordingFactory(proxy)
        assert await CodeAdapter(factory).run("42", "python") == CodeRunResult("ok", 0)
        assert await ShellAdapter(factory, allowed=["echo"]).run("echo hello") == "ok"
        assert proxy.backend.execs == [["python", "-c", "42"], ["echo", "hello"]]


class CallbackInterpreter:
    async def run_code_with_callbacks(
        self, code: str, *, functions: Sequence[FunctionDefinition], callback: HostCallback
    ) -> CodeRunResult:
        [function] = functions
        if code != f"await tools.{function.name}(customer=7)":
            raise ValueError("Unknown program")
        value = await callback(function.name, {"customer": 7})
        return CodeRunResult(str(value), 0)


async def lookup(name: str, arguments: dict[str, JsonValue]) -> JsonValue:
    assert name == "balance"
    assert arguments == {"customer": 7}
    return 2000


@pytest.mark.asyncio
async def test_callback_execution_does_not_require_other_capabilities() -> None:
    sandbox: CallbackSandbox = CallbackInterpreter()
    assert not isinstance(sandbox, (CodeSandbox, CommandSandbox, FileSandbox))
    result = await sandbox.run_code_with_callbacks(
        "await tools.balance(customer=7)",
        functions=[FunctionDefinition(name="balance", description="Get customer balance in cents")],
        callback=lookup,
    )
    assert result == CodeRunResult("2000", 0)


class LazyWorkspace(RecordingSandbox):
    uploaded: PurePosixPath | None = None

    @property
    def workdir(self) -> PurePosixPath:
        if self.uploaded is None:
            raise RuntimeError("No workspace before the first upload")
        return super().workdir

    async def put_file(self, path: PurePosixPath, content: bytes) -> None:
        self.uploaded = path


class IncompleteFiles(FileSandbox):
    @property
    def workdir(self) -> PurePosixPath:
        return PurePosixPath("/workspace")

    async def remove_file(self, path: PurePosixPath) -> None: ...


def test_explicit_file_backend_must_implement_put_file() -> None:
    assert isabstract(IncompleteFiles)


@pytest.mark.asyncio
class TestFileRunners:
    async def test_reads_workdir_only_after_upload(self) -> None:
        sandbox = LazyWorkspace()
        adapter = CodeAdapter(RecordingFactory(sandbox), languages=("javascript",))
        assert await adapter.run("console.log(42)", "javascript") == CodeRunResult("ok", 0)
        assert sandbox.uploaded is not None
        target = str(sandbox.workdir / sandbox.uploaded)
        assert sandbox.execs == [["node", target], ["rm", "-f", target]]

    async def test_legacy_backend_without_file_writes_never_executes(self) -> None:
        sandbox = RecordingSandbox()
        with pytest.raises(NotImplementedError, match="put_file"):
            await CodeAdapter(sandbox, languages=("javascript",)).run("console.log(42)", "javascript")
        assert not sandbox.execs

    async def test_legacy_backend_shares_files_between_code_and_shell(self, tmp_path: Path) -> None:
        environment: SandboxFactory = LocalEnvironment(tmp_path, env_vars={"PATH": str(Path(sys.executable).parent)})
        async with environment.open() as sandbox:
            assert_type(sandbox, Sandbox)
            path = PurePosixPath("message.txt")
            await sandbox.put_file(path, b"hello")
            result = await CodeAdapter(environment).run("print(open('message.txt').read())", "python")
            assert result == CodeRunResult("hello", 0)
            shell = ShellAdapter(environment, allowed=["python"])
            check_file = "python -c \"import os; print(os.path.isfile('message.txt'))\""
            assert await shell.run(check_file) == "True"
            await sandbox.remove_file(path)
            assert await shell.run(check_file) == "False"
