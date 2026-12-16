# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Self

import pytest
from pydantic import JsonValue

from ag2 import Agent, MemoryStream
from ag2.context import ConversationContext
from ag2.events import ModelResponse, ToolCallEvent, ToolCallsEvent, ToolResultEvent
from ag2.testing import TestConfig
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
    LocalEnvironment,
    Sandbox,
    SandboxFactory,
)
from ag2.tools.sandbox.adapter import ShellAdapter
from ag2.tools.types import FunctionDefinition
from test.tools.sandbox._helpers import RecordingFactory, RecordingSandbox


class Session:
    def __init__(self) -> None:
        self.closed = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self.closed = True


class Interpreter(Session):
    def __init__(self, tenant: str) -> None:
        super().__init__()
        self.tenant = tenant

    async def run_code(self, code: str, language: CodeLanguage, *, timeout: float | None = None) -> CodeRunResult:
        return CodeRunResult(f"{self.tenant}: {language}: {code}", 0)


class InterpreterEnvironment:
    def __init__(self) -> None:
        self.sessions: list[Interpreter] = []

    @asynccontextmanager
    async def open(self, context: ConversationContext | None = None) -> AsyncGenerator[Interpreter]:
        tenant = str(context.variables["tenant"]) if context else "default"
        async with Interpreter(tenant) as session:
            self.sessions.append(session)
            yield session


@pytest.mark.asyncio
async def test_code_only_environment_resolves_invocation_and_closes_after_success() -> None:
    environment = InterpreterEnvironment()
    call = ToolCallEvent(name="run_code", arguments='{"code":"print(42)","language":"python"}')
    config = TestConfig(ModelResponse(tool_calls=ToolCallsEvent([call])), "done")
    agent = Agent("a", config=config, tools=[SandboxCodeTool(environment, languages=("python",))])
    results: list[str] = []
    stream = MemoryStream()
    stream.where(ToolResultEvent).subscribe(lambda event: results.append(str(event.result)))
    assert not environment.sessions

    await agent.ask("compute", stream=stream, variables={"tenant": "alpha"})

    assert "alpha: python: print(42)" in results[0]
    assert environment.sessions[0].closed


class CallbackInterpreter(Session):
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
async def test_opened_sandbox_can_execute_with_permitted_host_functions() -> None:
    environment: SandboxFactory = Environment(CallbackInterpreter())
    async with environment.open() as sandbox:
        assert isinstance(sandbox, CallbackSandbox)
        assert not isinstance(sandbox, (CodeSandbox, CommandSandbox, FileSandbox))
        result = await sandbox.run_code_with_callbacks(
            "await tools.balance(customer=7)",
            functions=[FunctionDefinition(name="balance", description="Get customer balance in cents")],
            callback=lookup,
        )
        assert result == CodeRunResult("2000", 0)


@pytest.mark.asyncio
async def test_code_only_environment_refuses_commands_and_closes_after_failure() -> None:
    environment = InterpreterEnvironment()
    with pytest.raises(NotImplementedError, match="command execution"):
        await ShellAdapter(environment).run("echo local")
    assert environment.sessions[0].closed


class CommandOnly(Session):
    async def exec(
        self, argv: list[str], *, env: dict[str, str] | None = None, timeout: float | None = None
    ) -> ExecResult:
        return ExecResult("command output", 0)


class Environment:
    def __init__(self, session: Session) -> None:
        self.session = session

    @asynccontextmanager
    async def open(self, context: ConversationContext | None = None) -> AsyncGenerator[Session]:
        async with self.session as session:
            yield session


class LegacySandbox(RecordingSandbox):
    async def run_code(self, job_id: int) -> None:
        pytest.fail("Legacy run_code is not a CodeSandbox implementation")


@pytest.mark.asyncio
async def test_legacy_sandbox_keeps_command_runner_despite_run_code_method() -> None:
    sandbox = LegacySandbox()
    result = await CodeAdapter(RecordingFactory(sandbox)).run("print(42)", "python")
    assert result == CodeRunResult("ok", 0)
    assert sandbox.execs == [["python", "-c", "print(42)"]]


@pytest.mark.asyncio
async def test_legacy_sandbox_with_inherited_put_file_rejects_file_runner() -> None:
    sandbox = RecordingSandbox()
    assert isinstance(sandbox, Sandbox)
    assert isinstance(sandbox, FileSandbox)
    with pytest.raises(NotImplementedError, match="files required for javascript"):
        await CodeAdapter(sandbox, languages=("javascript",)).run("console.log(42)", "javascript")
    assert not sandbox.execs


class CommandInterpreter(CommandOnly):
    async def run_code(self, code: str, language: CodeLanguage, *, timeout: float | None = None) -> CodeRunResult:
        if code == "fail":
            raise RuntimeError("interpreter failed")
        return CodeRunResult(f"{language}: {code} (timeout={timeout})", 0)


@pytest.mark.asyncio
async def test_nonlegacy_code_and_command_backend_prefers_direct_code_with_timeout() -> None:
    session = CommandInterpreter()
    result = await CodeAdapter(Environment(session), timeout=2.5).run("print(42)", "python")
    assert result == CodeRunResult("python: print(42) (timeout=2.5)", 0)
    assert session.closed


@pytest.mark.asyncio
async def test_run_code_failure_propagates_and_closes_without_command_fallback() -> None:
    session = CommandInterpreter()
    with pytest.raises(RuntimeError, match="interpreter failed"):
        await CodeAdapter(Environment(session)).run("fail", "python")
    assert session.closed


@pytest.mark.asyncio
async def test_lifecycle_alone_does_not_authorize_local_code_execution() -> None:
    session = Session()
    with pytest.raises(NotImplementedError, match="code execution"):
        await CodeAdapter(Environment(session)).run("print(42)", "python")
    assert session.closed


@pytest.mark.asyncio
async def test_commands_support_inline_code_but_not_file_runners() -> None:
    adapter = CodeAdapter(Environment(CommandOnly()), languages=("python", "javascript"))
    assert await adapter.run("print(42)", "python") == CodeRunResult("command output", 0)
    with pytest.raises(NotImplementedError, match="files required for javascript"):
        await adapter.run("console.log(42)", "javascript")


@pytest.mark.asyncio
async def test_legacy_backend_shares_files_between_code_and_shell(tmp_path: Path) -> None:
    environment: SandboxFactory = LocalEnvironment(tmp_path)
    async with environment.open() as sandbox:
        assert isinstance(sandbox, Sandbox)
        assert not isinstance(sandbox, (CodeSandbox, CallbackSandbox))
        path = PurePosixPath("message.txt")
        await sandbox.put_file(path, b"hello")
        result = await CodeAdapter(environment).run("print(open('message.txt').read())", "python")
        assert result == CodeRunResult("hello", 0)
        shell = ShellAdapter(environment, allowed=["python"])
        check_file = "python -c \"import os; print(os.path.isfile('message.txt'))\""
        assert await shell.run(check_file) == "True"
        await sandbox.remove_file(path)
        assert await shell.run(check_file) == "False"
