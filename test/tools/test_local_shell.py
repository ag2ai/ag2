# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath

import pytest

from ag2 import Agent, MemoryStream
from ag2.events import ModelResponse, ToolCallEvent, ToolCallsEvent, ToolResultEvent, ToolResultsEvent
from ag2.middleware import approval_required
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import LocalEnvironment, SandboxShellTool
from ag2.tools.sandbox import ExecResult, SandboxFactory
from ag2.tools.sandbox.factory import SingletonFactory
from ag2.tools.sandbox.filter import check_ignore, contains_shell_operator, matches
from test._helpers import ScriptedHuman
from test.tools.sandbox._helpers import RecordingSandbox, WorkdirDeclaringFactory


def _blocking_command(workdir: Path) -> str:
    """Write a script that marks its start and writes ``completed`` once released.

    Returns the shell command that runs it. ``; true`` keeps ``sh`` from
    exec-ing into Python, so the script runs as a grandchild of the sandbox.
    """
    (workdir / "blocking.py").write_text(
        "import time\n"
        "from pathlib import Path\n"
        "Path('started').touch()\n"
        "deadline = time.monotonic() + 5\n"
        "while not Path('release').exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "if Path('release').exists():\n"
        "    Path('completed').touch()\n"
    )
    return f'"{sys.executable}" blocking.py; true'


async def _wait_until_exists(path: Path) -> None:
    while not path.exists():  # noqa: ASYNC110 - the command signals through the filesystem
        await asyncio.sleep(0.01)


class TestContainsShellOperator:
    def test_unquoted_operator_is_found(self) -> None:
        assert contains_shell_operator("echo x; id") is True

    def test_quoted_operator_is_literal(self) -> None:
        assert contains_shell_operator("grep 'a|b' f") is False
        assert contains_shell_operator('echo "a && b" "$(c)"') is False

    def test_escaped_operator_is_literal(self) -> None:
        assert contains_shell_operator("echo a\\;b") is False

    def test_operator_after_a_closed_quote_is_found(self) -> None:
        assert contains_shell_operator("echo 'a'; id") is True

    def test_unbalanced_quote_hides_the_rest(self) -> None:
        assert contains_shell_operator("echo 'a; id") is False


class TestMatches:
    def test_plain_prefix_matches(self) -> None:
        assert matches("git", "git status") is True

    def test_plain_prefix_no_match(self) -> None:
        assert matches("git", "rm -rf /") is False

    def test_multi_word_prefix(self) -> None:
        assert matches("uv run", "uv run pytest") is True
        assert matches("uv run", "uv add requests") is False

    def test_rm_rf_blocked(self) -> None:
        assert matches("rm -rf", "rm -rf /") is True
        assert matches("rm -rf", "rm file.txt") is False

    def test_leading_whitespace_stripped(self) -> None:
        assert matches("git", "  git status") is True

    def test_exact_command_matches(self) -> None:
        # "git" alone (no args) should match
        assert matches("git", "git") is True

    def test_word_boundary_no_false_positive(self) -> None:
        # "git" must not match "gitconfig" or "gitfoo"
        assert matches("git", "gitconfig --list") is False
        assert matches("cat", "catchphrase") is False
        assert matches("py", "python3 app.py") is False


class TestCheckIgnore:
    def test_env_file_blocked(self, tmp_path: Path) -> None:
        result = check_ignore("cat .env", tmp_path, ["**/.env"])
        assert result is not None
        assert ".env" in result

    def test_key_file_blocked(self, tmp_path: Path) -> None:
        result = check_ignore("cat server.key", tmp_path, ["*.key"])
        assert result is not None
        assert "server.key" in result

    def test_secrets_dir_blocked(self, tmp_path: Path) -> None:
        result = check_ignore("cat secrets/db.key", tmp_path, ["secrets/**"])
        assert result is not None
        assert "secrets" in result

    def test_safe_file_allowed(self, tmp_path: Path) -> None:
        result = check_ignore("cat app.py", tmp_path, ["**/.env", "*.key"])
        assert result is None

    def test_quoted_path_handled(self, tmp_path: Path) -> None:
        result = check_ignore('cat ".env"', tmp_path, ["**/.env"])
        assert result is not None

    def test_plain_filename_blocked(self, tmp_path: Path) -> None:
        assert check_ignore("cat .env", tmp_path, [".env"]) is not None

    def test_plain_dirname_blocks_contents(self, tmp_path: Path) -> None:
        assert check_ignore("cat secrets/db.key", tmp_path, ["secrets"]) is not None
        assert check_ignore("cat secrets/nested/x.txt", tmp_path, ["secrets"]) is not None
        assert check_ignore("cat config/prod.yaml", tmp_path, ["secrets"]) is None

    def test_no_patterns_returns_none(self, tmp_path: Path) -> None:
        assert check_ignore("cat .env", tmp_path, []) is None

    def test_path_traversal_blocked(self, tmp_path: Path) -> None:
        # ../../../etc/passwd resolves outside workdir — must be denied
        result = check_ignore("cat ../../../etc/passwd", tmp_path, ["**/.env"])
        assert result is not None
        assert "Access denied" in result

    def test_absolute_path_outside_workdir_blocked(self, tmp_path: Path) -> None:
        # Absolute path outside workdir must be denied regardless of patterns
        result = check_ignore("cat /etc/passwd", tmp_path, ["**/.env"])
        assert result is not None
        assert "Access denied" in result

    def test_remote_pure_workdir_blocks_matching_path(self) -> None:
        # Finding #2: a remote backend has no host filesystem — paths are
        # checked lexically against a PurePosixPath workdir, no .resolve().
        result = check_ignore("cat .env", PurePosixPath("/workspace"), ["**/.env"])
        assert result is not None
        assert ".env" in result

    def test_remote_pure_workdir_allows_safe_path(self) -> None:
        assert check_ignore("cat README.md", PurePosixPath("/workspace"), ["**/.env"]) is None

    def test_remote_pure_workdir_blocks_traversal(self) -> None:
        result = check_ignore("cat ../../etc/passwd", PurePosixPath("/workspace"), ["**/.env"])
        assert result is not None
        assert "Access denied" in result

    def test_remote_pure_workdir_blocks_absolute_outside(self) -> None:
        result = check_ignore("cat /etc/passwd", PurePosixPath("/workspace"), ["**/.env"])
        assert result is not None
        assert "Access denied" in result


class TestSandboxShellToolConstruction:
    def test_auto_tempdir_created(self) -> None:
        shell = SandboxShellTool()
        assert isinstance(shell.workdir, Path)
        assert shell.workdir.exists()
        assert shell.workdir.is_dir()

    def test_explicit_path_created(self, tmp_path: Path) -> None:
        target = tmp_path / "workspace"
        shell = SandboxShellTool(LocalEnvironment(target))
        assert shell.workdir == target
        assert target.exists()

    def test_workdir_is_readonly_property(self, tmp_path: Path) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path))
        with pytest.raises(AttributeError):
            shell.workdir = tmp_path  # type: ignore[misc]


class TestShellExecution:
    def _make_tool_call(self, command: str) -> ToolCallEvent:
        return ToolCallEvent(
            arguments=json.dumps({"command": command}),
            name="run_shell_command",
        )

    def _make_config(self, command: str, final_reply: str = "done") -> TestConfig:
        return TestConfig(
            ModelResponse(tool_calls=ToolCallsEvent([self._make_tool_call(command)])),
            final_reply,
        )

    @pytest.mark.asyncio
    async def test_allowed_permits_matching_command(self, tmp_path: Path) -> None:
        output = tmp_path / "out.txt"
        shell = SandboxShellTool(LocalEnvironment(tmp_path), allowed=["echo"])
        agent = Agent("a", config=self._make_config(f"echo hello > {output}"), tools=[shell])
        await agent.ask("run it")
        assert not output.exists(), "shell redirect bypass was not blocked"

    @pytest.mark.asyncio
    async def test_allowed_blocks_non_matching_command(self, tmp_path: Path) -> None:
        output = tmp_path / "out.txt"
        shell = SandboxShellTool(LocalEnvironment(tmp_path), allowed=["echo"])
        # "touch" is not in allowed — the file must NOT be created
        agent = Agent("a", config=self._make_config(f"touch {output}"), tools=[shell])
        await agent.ask("run it")
        assert not output.exists(), "touch was blocked but file was created anyway"

    @pytest.mark.asyncio
    async def test_blocked_rejects_command(self, tmp_path: Path) -> None:
        output = tmp_path / "out.txt"
        shell = SandboxShellTool(LocalEnvironment(tmp_path), blocked=["touch"])
        agent = Agent("a", config=self._make_config(f"touch {output}"), tools=[shell])
        await agent.ask("run it")
        assert not output.exists(), "touch was blocked but file was created anyway"

    @pytest.mark.asyncio
    async def test_env_merged_not_replaced(self, tmp_path: Path) -> None:
        # Use a helper script — avoids shell variable syntax differences
        # between bash ($VAR) and cmd.exe (%VAR%) across platforms.
        script = tmp_path / "check_env.py"
        script.write_text(
            "import os\n"
            "custom = os.environ.get('MY_CUSTOM_VAR', 'MISSING')\n"
            "path = os.environ.get('PATH', '')\n"
            "print(custom + '|' + path)\n"
        )
        shell = SandboxShellTool(LocalEnvironment(tmp_path, env_vars={"MY_CUSTOM_VAR": "hello"}))
        cmd = f'"{sys.executable}" check_env.py'
        tool_results: list[str] = []
        stream = MemoryStream()
        stream.where(ToolResultEvent).subscribe(lambda e: tool_results.append(str(e.result)))

        agent = Agent("a", config=self._make_config(cmd), tools=[shell])
        await agent.ask("run it", stream=stream)

        assert tool_results, "No tool result received"
        result = tool_results[0]
        assert "hello|" in result, f"MY_CUSTOM_VAR not set: {result!r}"
        path_part = result.split("|", 1)[1] if "|" in result else ""
        assert path_part.strip(), f"PATH was lost — env was replaced instead of merged: {result!r}"

    @pytest.mark.asyncio
    async def test_timeout_returns_string_not_exception(self, tmp_path: Path) -> None:
        output_file = tmp_path / "timeout_result.txt"
        shell = SandboxShellTool(LocalEnvironment(tmp_path, timeout=1))
        # sleep 5 will time out after 1s
        cmd = f"sleep 5 && echo ok > {output_file}"
        agent = Agent("a", config=self._make_config(cmd), tools=[shell])
        # Must not raise — the tool should return a "timed out" string
        reply = await agent.ask("run it")
        assert await reply.content() == "done"
        # The file should not exist — command was killed
        assert not output_file.exists()

    @pytest.mark.asyncio
    async def test_ignore_blocks_env_file(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("SECRET=password")
        shell = SandboxShellTool(LocalEnvironment(tmp_path), ignore=["**/.env"])

        tool_results: list[str] = []

        stream = MemoryStream()
        stream.where(ToolResultEvent).subscribe(lambda e: tool_results.append(str(e.result)))

        agent = Agent("a", config=self._make_config("cat .env"), tools=[shell])
        await agent.ask("show me .env", stream=stream)

        assert tool_results, "No tool result received"
        assert "Access denied" in tool_results[0], f"Expected 'Access denied' but got: {tool_results[0]!r}"
        assert "SECRET" not in tool_results[0], "File content leaked despite ignore pattern"

    @pytest.mark.asyncio
    async def test_exit_code_included_on_failure(self, tmp_path: Path) -> None:
        tool_results: list[str] = []
        stream = MemoryStream()
        stream.where(ToolResultEvent).subscribe(lambda e: tool_results.append(str(e.result)))

        shell = SandboxShellTool(LocalEnvironment(tmp_path))
        agent = Agent("a", config=self._make_config("exit 42"), tools=[shell])
        await agent.ask("run it", stream=stream)

        assert tool_results, "No tool result received"
        assert "exit code: 42" in tool_results[0], f"Exit code missing: {tool_results[0]!r}"

    @pytest.mark.asyncio
    async def test_exit_code_absent_on_success(self, tmp_path: Path) -> None:
        tool_results: list[str] = []
        stream = MemoryStream()
        stream.where(ToolResultEvent).subscribe(lambda e: tool_results.append(str(e.result)))

        shell = SandboxShellTool(LocalEnvironment(tmp_path))
        agent = Agent("a", config=self._make_config("echo hello"), tools=[shell])
        await agent.ask("run it", stream=stream)

        assert tool_results, "No tool result received"
        assert "exit code" not in tool_results[0], f"Unexpected exit code in success: {tool_results[0]!r}"

    @pytest.mark.asyncio
    async def test_files_persist_between_ask_calls(self, tmp_path: Path) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path))
        agent = Agent(
            "a",
            config=TestConfig(
                ModelResponse(
                    tool_calls=ToolCallsEvent(
                        calls=[
                            ToolCallEvent(
                                arguments=json.dumps({"command": "echo 42 > counter.txt"}),
                                name="run_shell_command",
                            )
                        ]
                    )
                ),
                "created",
                ModelResponse(
                    tool_calls=ToolCallsEvent(
                        calls=[
                            ToolCallEvent(
                                arguments=json.dumps({"command": "cat counter.txt"}),
                                name="run_shell_command",
                            )
                        ]
                    )
                ),
                "read",
            ),
            tools=[shell],
        )

        reply1 = await agent.ask("create counter")
        assert (tmp_path / "counter.txt").exists()

        reply2 = await reply1.ask("read counter")
        assert await reply2.content() == "read"
        assert (tmp_path / "counter.txt").read_text().strip() == "42"

    @pytest.mark.asyncio
    async def test_output_truncated_when_exceeds_limit(self, tmp_path: Path) -> None:
        tool_results: list[str] = []
        stream = MemoryStream()
        stream.where(ToolResultEvent).subscribe(lambda e: tool_results.append(str(e.result)))

        shell = SandboxShellTool(LocalEnvironment(tmp_path, max_output=20))
        # Generate 100 chars of output
        agent = Agent("a", config=self._make_config("python3 -c \"print('x' * 100)\""), tools=[shell])
        await agent.ask("run it", stream=stream)

        assert tool_results, "No tool result received"
        result = tool_results[0]
        assert "truncated" in result, f"Expected truncation note but got: {result!r}"
        # Output was 100 'x' chars; with max_output=20 only 20 should appear
        result = result.replace("TextInput", "")
        assert result.count("x") == 20, f"Expected exactly 20 'x' chars, got {result.count('x')}"

    @pytest.mark.asyncio
    async def test_output_not_truncated_within_limit(self, tmp_path: Path) -> None:
        tool_results: list[str] = []
        stream = MemoryStream()
        stream.where(ToolResultEvent).subscribe(lambda e: tool_results.append(str(e.result)))

        shell = SandboxShellTool(LocalEnvironment(tmp_path, max_output=1000))
        agent = Agent("a", config=self._make_config("echo hello"), tools=[shell])
        await agent.ask("run it", stream=stream)

        assert tool_results, "No tool result received"
        assert "truncated" not in tool_results[0], "Unexpected truncation note for short output"

    @pytest.mark.asyncio
    async def test_timeout_returns_exit_code_124(self, tmp_path: Path) -> None:
        tool_results: list[str] = []
        stream = MemoryStream()
        stream.where(ToolResultEvent).subscribe(lambda e: tool_results.append(str(e.result)))

        shell = SandboxShellTool(LocalEnvironment(tmp_path, timeout=1))
        agent = Agent("a", config=self._make_config("sleep 5"), tools=[shell])
        await agent.ask("run it", stream=stream)

        assert tool_results, "No tool result received"
        assert "exit code: 124" in tool_results[0], f"Expected exit code 124 but got: {tool_results[0]!r}"

    @pytest.mark.asyncio
    @pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX-only")
    async def test_timeout_stops_everything_the_command_started(self, tmp_path: Path) -> None:
        call = self._make_tool_call(_blocking_command(tmp_path))
        config = TrackingConfig(TestConfig(ModelResponse(tool_calls=ToolCallsEvent([call])), "done"))
        shell = SandboxShellTool(LocalEnvironment(tmp_path, timeout=1))
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("run it")

        (tmp_path / "release").touch()
        await asyncio.sleep(0.3)
        assert not (tmp_path / "completed").exists()
        config.mock.assert_called_with(
            ToolResultsEvent([ToolResultEvent.from_call(call, "Command timed out after 1s\n[exit code: 124]")])
        )

    @pytest.mark.asyncio
    @pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX-only")
    async def test_cancelled_ask_stops_running_command(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path))
        agent = Agent("a", config=self._make_config(_blocking_command(tmp_path)), tools=[shell])

        ask = asyncio.create_task(agent.ask("run it"))
        await asyncio.wait_for(_wait_until_exists(tmp_path / "started"), timeout=5)
        ask.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ask

        (tmp_path / "release").touch()
        await asyncio.sleep(0.3)
        assert not (tmp_path / "completed").exists()
        assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []

    @pytest.mark.asyncio
    @pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX-only")
    async def test_closing_environment_stops_running_command(self, tmp_path: Path) -> None:
        environment = LocalEnvironment(tmp_path)
        agent = Agent("a", config=self._make_config(_blocking_command(tmp_path)), tools=[SandboxShellTool(environment)])

        ask = asyncio.create_task(agent.ask("run it"))
        await asyncio.wait_for(_wait_until_exists(tmp_path / "started"), timeout=5)
        await environment.aclose()
        (tmp_path / "release").touch()

        with pytest.raises(RuntimeError, match="closed while the command was running"):
            await ask
        await asyncio.sleep(0.3)
        assert not (tmp_path / "completed").exists()

    @pytest.mark.asyncio
    async def test_readonly_blocks_write_commands(self, tmp_path: Path) -> None:
        output = tmp_path / "should_not_exist.txt"
        shell = SandboxShellTool(LocalEnvironment(tmp_path), readonly=True)
        agent = Agent("a", config=self._make_config(f"touch {output}"), tools=[shell])
        await agent.ask("run it")
        assert not output.exists(), "touch was not blocked by readonly=True"

    @pytest.mark.asyncio
    async def test_readonly_allows_read_commands(self, tmp_path: Path) -> None:
        (tmp_path / "hello.txt").write_text("world")

        tool_results: list[str] = []
        stream = MemoryStream()
        stream.where(ToolResultEvent).subscribe(lambda e: tool_results.append(str(e.result)))

        shell = SandboxShellTool(LocalEnvironment(tmp_path), readonly=True)
        agent = Agent("a", config=self._make_config("cat hello.txt"), tools=[shell])
        await agent.ask("run it", stream=stream)

        assert tool_results, "No tool result received"
        assert "world" in tool_results[0], f"cat was blocked by readonly=True: {tool_results[0]!r}"

    @pytest.mark.asyncio
    @pytest.mark.skipif(sys.platform == "win32", reason="touch is POSIX-only")
    async def test_readonly_overridden_by_explicit_allowed(self, tmp_path: Path) -> None:
        output = tmp_path / "out.txt"
        shell = SandboxShellTool(
            LocalEnvironment(tmp_path),
            readonly=True,
            allowed=["touch"],  # user explicitly allows touch despite readonly
        )
        agent = Agent("a", config=self._make_config(f"touch {output}"), tools=[shell])
        await agent.ask("run it")
        assert output.exists(), "touch should be allowed when explicit allowed= overrides readonly"

    @pytest.mark.asyncio
    async def test_workdir_in_tool_description(self, tmp_path: Path) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path))

        schemas = await shell.schemas(None)  # type: ignore[arg-type]
        description = schemas[0].function.description
        assert str(tmp_path) in description, f"workdir not in description: {description!r}"

    @pytest.mark.asyncio
    async def test_restricted_description_says_there_is_no_shell(self, tmp_path: Path) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path), readonly=True)

        schemas = await shell.schemas(None)  # type: ignore[arg-type]
        description = schemas[0].function.description
        assert "without a shell" in description
        assert str(tmp_path) in description

    @pytest.mark.asyncio
    async def test_custom_description_is_kept_in_restricted_mode(self, tmp_path: Path) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path), readonly=True, description="Inspect {workdir}")

        schemas = await shell.schemas(None)  # type: ignore[arg-type]
        assert schemas[0].function.description == f"Inspect {tmp_path}"


class _LoopRecordingSandbox(RecordingSandbox):
    """Record the event loop each exec runs on."""

    def __init__(self, loops: list[int]) -> None:
        super().__init__()
        self._loops = loops

    async def exec(
        self, argv: list[str], *, env: dict[str, str] | None = None, timeout: float | None = None
    ) -> ExecResult:
        self._loops.append(id(asyncio.get_running_loop()))
        return await super().exec(argv, env=env, timeout=timeout)


class _RecordingFactory:
    """A SandboxFactory (not a SingletonFactory) yielding the recording sandbox."""

    def __init__(self) -> None:
        self.loops: list[int] = []
        self._sandbox = _LoopRecordingSandbox(self.loops)

    @asynccontextmanager
    async def open(self, context: object = None) -> "AsyncGenerator[_LoopRecordingSandbox]":
        yield self._sandbox


class TestShellRunsInAgentLoop:
    """Regression for finding #1: SandboxShellTool's tool fn must be async so
    every command runs in the agent's single event loop — not via a throw-away
    asyncio.run() per call (which breaks loop-bound remote clients)."""

    def _tc(self, command: str) -> ToolCallEvent:
        return ToolCallEvent(arguments=json.dumps({"command": command}), name="run_shell_command")

    @pytest.mark.asyncio
    async def test_sequential_commands_share_one_event_loop(self) -> None:
        factory = _RecordingFactory()
        assert isinstance(factory, SandboxFactory)
        shell = SandboxShellTool(factory)
        config = TestConfig(
            ModelResponse(tool_calls=ToolCallsEvent([self._tc("echo a")])),
            ModelResponse(tool_calls=ToolCallsEvent([self._tc("echo b")])),
            "done",
        )
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("run two commands")

        assert len(factory.loops) == 2, f"expected 2 exec calls, got {factory.loops}"
        assert len(set(factory.loops)) == 1, (
            f"shell commands ran on different event loops — the sync asyncio.run regression is back: {factory.loops}"
        )


class TestSandboxShellApprovalGrant:
    """Regression tests for #3909: approval grants must be scoped to shell policy and backend."""

    def _call(self, command: str) -> ToolCallEvent:
        return ToolCallEvent(arguments=json.dumps({"command": command}), name="run_shell_command")

    @pytest.mark.asyncio
    async def test_always_on_readonly_does_not_approve_full_shell(self) -> None:
        sandbox = RecordingSandbox()
        factory = WorkdirDeclaringFactory(PurePosixPath("/workspace"), sandbox=sandbox)
        ro = SandboxShellTool(factory, readonly=True, middleware=[approval_required()])
        full = SandboxShellTool(factory, middleware=[approval_required()])
        agent = Agent(
            "a",
            config=TestConfig(
                self._call("ls"),
                "ok",
                self._call("printf CANARY > canary.txt"),
                "done",
            ),
        )
        human = ScriptedHuman("always")

        reply = await agent.ask("list files", tools=[ro], hitl_hook=human)
        human.answer = "n"
        await reply.ask("write canary", tools=[full], hitl_hook=human)

        assert human.questions == 2
        assert sandbox.execs == [["ls"]]

    @pytest.mark.asyncio
    async def test_always_on_same_config_survives_rebuild_from_stored_variables(self, tmp_path: Path) -> None:
        first_sandbox = RecordingSandbox()
        first_factory = WorkdirDeclaringFactory(PurePosixPath(tmp_path.as_posix()), sandbox=first_sandbox)
        first = Agent(
            "a",
            tools=[SandboxShellTool(first_factory, readonly=True, middleware=[approval_required()])],
            config=TestConfig(self._call("ls"), "done"),
        )
        human = ScriptedHuman("always")

        reply = await first.ask("list files", hitl_hook=human)
        stored = json.loads(json.dumps(reply.context.variables))

        human.answer = "n"
        rebuilt_sandbox = RecordingSandbox()
        rebuilt_factory = WorkdirDeclaringFactory(PurePosixPath(tmp_path.as_posix()), sandbox=rebuilt_sandbox)
        rebuilt = Agent(
            "a",
            tools=[SandboxShellTool(rebuilt_factory, readonly=True, middleware=[approval_required()])],
            config=TestConfig(self._call("pwd"), "done"),
        )
        await rebuilt.ask("print dir", variables=stored, hitl_hook=human)

        assert human.questions == 1
        assert rebuilt_sandbox.execs == [["pwd"]]

    @pytest.mark.asyncio
    async def test_always_does_not_transfer_across_different_workdir(self) -> None:
        safe_sandbox = RecordingSandbox()
        other_sandbox = RecordingSandbox()
        safe = SandboxShellTool(
            WorkdirDeclaringFactory(PurePosixPath("/workspace/safe"), sandbox=safe_sandbox),
            readonly=True,
            middleware=[approval_required()],
        )
        other = SandboxShellTool(
            WorkdirDeclaringFactory(PurePosixPath("/workspace/other"), sandbox=other_sandbox),
            readonly=True,
            middleware=[approval_required()],
        )
        agent = Agent(
            "a",
            config=TestConfig(self._call("ls"), "ok", self._call("ls"), "done"),
        )
        human = ScriptedHuman("always")

        reply = await agent.ask("list safe", tools=[safe], hitl_hook=human)
        human.answer = "n"
        await reply.ask("list other", tools=[other], hitl_hook=human)

        assert human.questions == 2
        assert safe_sandbox.execs == [["ls"]]
        assert other_sandbox.execs == []

    def test_distinct_shell_policies_produce_distinct_sources(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        sources = {
            "full": SandboxShellTool(LocalEnvironment(dir_a))._tool.source,
            "readonly": SandboxShellTool(LocalEnvironment(dir_a), readonly=True)._tool.source,
            "allowed_empty": SandboxShellTool(LocalEnvironment(dir_a), allowed=[])._tool.source,
            "allowed_ls": SandboxShellTool(LocalEnvironment(dir_a), allowed=["ls"])._tool.source,
            "blocked_empty": SandboxShellTool(LocalEnvironment(dir_a), blocked=[])._tool.source,
            "blocked_rm": SandboxShellTool(LocalEnvironment(dir_a), blocked=["rm"])._tool.source,
            "ignore_empty": SandboxShellTool(LocalEnvironment(dir_a), ignore=[])._tool.source,
            "ignore_env": SandboxShellTool(LocalEnvironment(dir_a), ignore=["**/.env"])._tool.source,
            "other_workdir": SandboxShellTool(LocalEnvironment(dir_b))._tool.source,
            "local_env_safe": SandboxShellTool(LocalEnvironment(dir_a, env_vars={"MODE": "safe"}))._tool.source,
            "local_env_unsafe": SandboxShellTool(LocalEnvironment(dir_a, env_vars={"MODE": "unsafe"}))._tool.source,
            "other_backend": SandboxShellTool(SingletonFactory(RecordingSandbox()))._tool.source,
        }
        assert len(set(sources.values())) == len(sources)

    def test_equivalent_shell_policies_produce_same_source(self, tmp_path: Path) -> None:
        env_a = LocalEnvironment(tmp_path)
        env_b = LocalEnvironment(tmp_path)
        assert (
            SandboxShellTool(env_a, allowed=["ls", "cat"])._tool.source
            == SandboxShellTool(env_b, allowed=["cat", "ls", "ls"])._tool.source
        )
        assert (
            SandboxShellTool(env_a, readonly=True, allowed=["ls"])._tool.source
            == SandboxShellTool(env_b, readonly=False, allowed=["ls"])._tool.source
        )
        assert (
            SandboxShellTool(LocalEnvironment(tmp_path, env_vars=None), readonly=True)._tool.source
            == SandboxShellTool(LocalEnvironment(tmp_path, env_vars={}), readonly=True)._tool.source
        )
        assert (
            SandboxShellTool(LocalEnvironment(tmp_path, env_vars={"A": "1", "B": "2"}), readonly=True)._tool.source
            == SandboxShellTool(LocalEnvironment(tmp_path, env_vars={"B": "2", "A": "1"}), readonly=True)._tool.source
        )

    @pytest.mark.asyncio
    async def test_always_does_not_transfer_across_local_env_vars(self, tmp_path: Path) -> None:
        safe = SandboxShellTool(
            LocalEnvironment(tmp_path, env_vars={"MODE": "safe"}),
            readonly=True,
            middleware=[approval_required()],
        )
        unsafe = SandboxShellTool(
            LocalEnvironment(tmp_path, env_vars={"MODE": "unsafe"}),
            readonly=True,
            middleware=[approval_required()],
        )
        agent = Agent(
            "a",
            config=TestConfig(self._call("pwd"), "ok", self._call("pwd"), "done"),
        )
        human = ScriptedHuman("always")

        reply = await agent.ask("safe env", tools=[safe], hitl_hook=human)
        human.answer = "n"
        await reply.ask("unsafe env", tools=[unsafe], hitl_hook=human)

        assert human.questions == 2

    @pytest.mark.asyncio
    async def test_always_does_not_transfer_across_identity_aware_factory_configs(self) -> None:
        class _ConfigurableFactory(WorkdirDeclaringFactory):
            def __init__(self, profile: str, sandbox: RecordingSandbox) -> None:
                super().__init__(PurePosixPath("/workspace"), sandbox=sandbox)
                self._profile = profile

            def backend_identity(self) -> str:
                return self._profile

        sandbox_a = RecordingSandbox()
        sandbox_b = RecordingSandbox()
        tool_a = SandboxShellTool(
            _ConfigurableFactory("isolated", sandbox_a),
            readonly=True,
            middleware=[approval_required()],
        )
        tool_b = SandboxShellTool(
            _ConfigurableFactory("networked", sandbox_b),
            readonly=True,
            middleware=[approval_required()],
        )
        agent = Agent(
            "a",
            config=TestConfig(self._call("ls"), "ok", self._call("ls"), "done"),
        )
        human = ScriptedHuman("always")

        reply = await agent.ask("first", tools=[tool_a], hitl_hook=human)
        human.answer = "n"
        await reply.ask("second", tools=[tool_b], hitl_hook=human)

        assert human.questions == 2
        assert sandbox_a.execs == [["ls"]]
        assert sandbox_b.execs == []
