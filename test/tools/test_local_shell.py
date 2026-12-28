# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
import sys
from pathlib import Path, PurePosixPath

import pytest

from ag2 import Agent, Context
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.middleware import approval_required
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import LocalEnvironment, SandboxShellTool
from ag2.tools.sandbox.factory import SingletonFactory
from ag2.tools.sandbox.filter import check_ignore, contains_shell_operator, matches
from ag2.tools.types import FunctionToolSchema
from test._helpers import ScriptedHuman
from test.tools.sandbox._helpers import RecordingFactory, RecordingSandbox, WorkdirDeclaringFactory


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("echo x; id", True),
        ("grep 'a|b' f", False),
        ('echo "a && b" "$(c)"', False),
        (r"echo a\;b", False),
        ("echo 'a'; id", True),
        ("echo 'a; id", False),
    ],
)
def test_only_unquoted_unescaped_shell_operators_are_detected(command: str, expected: bool) -> None:
    assert contains_shell_operator(command) is expected


@pytest.mark.parametrize(
    ("prefix", "command", "expected"),
    [
        ("git", "git status", True),
        ("git", "rm -rf /", False),
        ("uv run", "uv run pytest", True),
        ("uv run", "uv add requests", False),
        ("rm -rf", "rm -rf /", True),
        ("rm -rf", "rm file.txt", False),
        ("git", "  git status", True),
        ("git", "git", True),
        ("git", "gitconfig --list", False),
        ("cat", "catchphrase", False),
        ("py", "python3 app.py", False),
    ],
)
def test_prefix_matches_whole_words(prefix: str, command: str, expected: bool) -> None:
    assert matches(prefix, command) is expected


class TestCheckIgnore:
    @pytest.mark.parametrize(
        ("command", "pattern", "path"),
        [
            ("cat .env", "**/.env", ".env"),
            ("cat server.key", "*.key", "server.key"),
            ("cat secrets/db.key", "secrets/**", "secrets/db.key"),
            ('cat ".env"', "**/.env", ".env"),
            ("cat .env", ".env", ".env"),
            ("cat secrets/db.key", "secrets", "secrets/db.key"),
            ("cat secrets/nested/x.txt", "secrets", "secrets/nested/x.txt"),
        ],
    )
    def test_denial_identifies_ignored_path(self, tmp_path: Path, command: str, pattern: str, path: str) -> None:
        assert check_ignore(command, tmp_path, [pattern]) == f"Access denied: {tmp_path.resolve() / path}"

    @pytest.mark.parametrize(
        ("command", "patterns"),
        [("cat app.py", ["**/.env", "*.key"]), ("cat config/prod.yaml", ["secrets"]), ("cat .env", [])],
    )
    def test_unmatched_files_allowed(self, tmp_path: Path, command: str, patterns: list[str]) -> None:
        assert check_ignore(command, tmp_path, patterns) is None

    @pytest.mark.parametrize("command", ["cat ../../../etc/passwd", "cat /etc/passwd"])
    def test_paths_outside_workdir_blocked(self, tmp_path: Path, command: str) -> None:
        result = check_ignore(command, tmp_path, ["**/.env"])
        assert result is not None
        assert "Access denied" in result

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            ("cat .env", "Access denied: /workspace/.env"),
            ("cat README.md", None),
            ("cat ../../etc/passwd", "Access denied: /etc/passwd"),
            ("cat /etc/passwd", "Access denied: /etc/passwd"),
        ],
    )
    def test_remote_paths_checked_without_host_filesystem(self, command: str, expected: str | None) -> None:
        assert check_ignore(command, PurePosixPath("/workspace"), ["**/.env"]) == expected


class TestSandboxShellToolConstruction:
    def test_auto_tempdir_created(self) -> None:
        shell = SandboxShellTool()
        assert isinstance(shell.workdir, Path)
        assert shell.workdir.is_dir()

    def test_explicit_path_created(self, tmp_path: Path) -> None:
        target = tmp_path / "workspace"
        shell = SandboxShellTool(LocalEnvironment(target))
        assert shell.workdir == target.resolve()
        assert target.is_dir()

    def test_workdir_cannot_be_reassigned(self, tmp_path: Path) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path))
        with pytest.raises(AttributeError, match="workdir"):
            setattr(shell, "workdir", tmp_path / "other")
        assert shell.workdir == tmp_path.resolve()


@pytest.mark.asyncio
class TestShellDescription:
    @pytest.mark.parametrize("readonly", [True, False])
    async def test_describes_workdir_and_shell_availability(
        self, context: Context, tmp_path: Path, readonly: bool
    ) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path), readonly=readonly)

        [schema] = await shell.schemas(context)

        assert isinstance(schema, FunctionToolSchema)
        description = schema.function.description
        assert str(tmp_path.resolve()) in description
        assert ("without a shell" in description) is readonly

    async def test_custom_description_is_kept_in_restricted_mode(self, context: Context, tmp_path: Path) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path), readonly=True, description="Inspect {workdir}")

        [schema] = await shell.schemas(context)

        assert isinstance(schema, FunctionToolSchema)
        assert schema.function.description == f"Inspect {tmp_path.resolve()}"


def _shell_call(command: str) -> ToolCallEvent:
    return ToolCallEvent(name="run_shell_command", arguments=json.dumps({"command": command}))


@pytest.mark.asyncio
class TestShellExecution:
    @pytest.mark.parametrize(
        ("allowed", "blocked", "readonly"),
        [(["echo"], None, False), (None, ["touch"], False), (None, None, True)],
        ids=["not-allowed", "blocked", "readonly"],
    )
    async def test_denied_command_reports_refusal_and_does_not_run(
        self, tmp_path: Path, allowed: list[str] | None, blocked: list[str] | None, readonly: bool
    ) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path), allowed=allowed, blocked=blocked, readonly=readonly)
        call = _shell_call("touch out.txt")
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("run it")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([
            ToolResultEvent.from_call(call, "Command not allowed: 'touch out.txt'")
        ])
        assert not (tmp_path / "out.txt").exists()

    async def test_allowed_command_cannot_redirect_output(self, tmp_path: Path) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path), allowed=["echo"])
        call = _shell_call("echo hello > out.txt")
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("run it")

        _, follow_up = config.calls
        reason = "Command not allowed (shell syntax is not available in restricted mode): 'echo hello > out.txt'"
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, reason)])
        assert not (tmp_path / "out.txt").exists()

    async def test_env_merged_not_replaced(self, tmp_path: Path) -> None:
        (tmp_path / "check_env.py").write_text(
            "import os\nprint(os.environ['MY_CUSTOM_VAR'], bool(os.environ['PATH']))\n"
        )
        shell = SandboxShellTool(LocalEnvironment(tmp_path, env_vars={"MY_CUSTOM_VAR": "hello"}))
        call = _shell_call(f'"{sys.executable}" check_env.py')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("run it")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "hello True")])

    async def test_timeout_returns_message_and_exit_code_instead_of_raising(self, tmp_path: Path) -> None:
        # Run Python directly: Windows only terminates the immediate process on timeout.
        (tmp_path / "slow.py").write_text(
            "import time\nfrom pathlib import Path\ntime.sleep(5)\nPath('timeout_result.txt').touch()\n"
        )
        shell = SandboxShellTool(LocalEnvironment(tmp_path, timeout=1), blocked=[])
        call = _shell_call(f'"{sys.executable}" slow.py')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[shell])

        reply = await agent.ask("run it")

        assert await reply.content() == "done"
        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([
            ToolResultEvent.from_call(call, "Command timed out after 1s\n[exit code: 124]")
        ])
        assert not (tmp_path / "timeout_result.txt").exists()

    async def test_ignore_blocks_env_file(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("SECRET=password")
        shell = SandboxShellTool(LocalEnvironment(tmp_path), ignore=["**/.env"])
        call = _shell_call("cat .env")
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("show me .env")

        _, follow_up = config.calls
        denial = f"Access denied: {tmp_path.resolve() / '.env'}"
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, denial)])

    @pytest.mark.parametrize(
        ("command", "expected"),
        [("exit 42", "[exit code: 42]"), ("echo hello", "hello"), ("echo oops; exit 7", "oops\n[exit code: 7]")],
    )
    async def test_model_receives_exit_code_only_on_failure(self, tmp_path: Path, command: str, expected: str) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path))
        call = _shell_call(command)
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("run it")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])

    async def test_changing_directory_does_not_move_the_workspace(self, tmp_path: Path) -> None:
        (tmp_path / "sub").mkdir()
        shell = SandboxShellTool(LocalEnvironment(tmp_path))
        change = _shell_call("cd sub && echo inside > child.txt")
        write = _shell_call("echo outside > parent.txt")
        agent = Agent("a", config=TestConfig(change, write, "done"), tools=[shell])

        await agent.ask("run both commands")

        assert shell.workdir == tmp_path.resolve()
        assert (tmp_path / "sub" / "child.txt").read_text().strip() == "inside"
        assert (tmp_path / "parent.txt").read_text().strip() == "outside"

    async def test_files_persist_between_ask_calls(self, tmp_path: Path) -> None:
        write = _shell_call("echo 42 > counter.txt")
        read = _shell_call("cat counter.txt")
        config = TrackingConfig(TestConfig(write, "created", read, "read"))
        agent = Agent("a", config=config, tools=[SandboxShellTool(LocalEnvironment(tmp_path))])

        first = await agent.ask("create counter")
        assert (tmp_path / "counter.txt").read_text().strip() == "42"
        second = await first.ask("read counter")

        assert await second.content() == "read"
        _, _, _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(read, "42")])

    @pytest.mark.parametrize(
        ("limit", "expected"),
        [(20, "x" * 20 + "\n[truncated: showing first 20 of 100 chars]"), (100, "x" * 100), (1000, "x" * 100)],
        ids=["truncated", "at-limit", "below-limit"],
    )
    async def test_output_limit(self, tmp_path: Path, limit: int, expected: str) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path, max_output=limit))
        call = _shell_call("echo " + "x" * 100)
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("run it")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])

    @pytest.mark.parametrize("readonly", [True, False], ids=["readonly", "explicitly-allowed"])
    async def test_read_commands_run(self, tmp_path: Path, readonly: bool) -> None:
        (tmp_path / "hello.txt").write_text("world")
        shell = SandboxShellTool(LocalEnvironment(tmp_path), readonly=readonly, allowed=None if readonly else ["cat"])
        call = _shell_call("cat hello.txt")
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("run it")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "world")])

    @pytest.mark.skipif(sys.platform == "win32", reason="touch is POSIX-only")
    async def test_readonly_overridden_by_explicit_allowed(self, tmp_path: Path) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path), readonly=True, allowed=["touch"])
        agent = Agent("a", config=TestConfig(_shell_call("touch out.txt"), "done"), tools=[shell])

        await agent.ask("run it")

        assert (tmp_path / "out.txt").is_file()


@pytest.fixture
def blocking_call(tmp_path: Path) -> ToolCallEvent:
    # Keep sh from exec-ing into Python so the script is a grandchild of the sandbox.
    (tmp_path / "blocking.py").write_text(
        "import time\n"
        "from pathlib import Path\n"
        "Path('started').touch()\n"
        "deadline = time.monotonic() + 5\n"
        "while not Path('release').exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "if Path('release').exists():\n"
        "    Path('completed').touch()\n"
    )
    return _shell_call(f'"{sys.executable}" blocking.py; true')


async def _wait_until_started(workdir: Path, ask: asyncio.Task[object]) -> None:
    try:
        async with asyncio.timeout(5):
            while not (workdir / "started").exists():
                done, _ = await asyncio.wait([ask], timeout=0.01)
                if done:
                    await ask
                    pytest.fail("The shell command ended before it could be stopped")
    except TimeoutError:
        ask.cancel()
        await asyncio.gather(ask, return_exceptions=True)
        raise


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX-only")
class TestRunningCommands:
    async def test_timeout_stops_everything_the_command_started(
        self, tmp_path: Path, blocking_call: ToolCallEvent
    ) -> None:
        config = TrackingConfig(TestConfig(blocking_call, "done"))
        shell = SandboxShellTool(LocalEnvironment(tmp_path, timeout=1))
        agent = Agent("a", config=config, tools=[shell])

        await agent.ask("run it")

        assert (tmp_path / "started").exists()
        (tmp_path / "release").touch()
        await asyncio.sleep(0.3)
        assert not (tmp_path / "completed").exists()
        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([
            ToolResultEvent.from_call(blocking_call, "Command timed out after 1s\n[exit code: 124]")
        ])

    async def test_cancelled_ask_stops_running_command(
        self, tmp_path: Path, blocking_call: ToolCallEvent, caplog: pytest.LogCaptureFixture
    ) -> None:
        shell = SandboxShellTool(LocalEnvironment(tmp_path))
        agent = Agent("a", config=TestConfig(blocking_call, "done"), tools=[shell])

        ask = asyncio.create_task(agent.ask("run it"))
        await _wait_until_started(tmp_path, ask)
        ask.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ask

        (tmp_path / "release").touch()
        await asyncio.sleep(0.3)
        assert not (tmp_path / "completed").exists()
        assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []

    async def test_closing_environment_stops_running_command(
        self, tmp_path: Path, blocking_call: ToolCallEvent
    ) -> None:
        environment = LocalEnvironment(tmp_path)
        agent = Agent("a", config=TestConfig(blocking_call, "done"), tools=[SandboxShellTool(environment)])

        ask = asyncio.create_task(agent.ask("run it"))
        await _wait_until_started(tmp_path, ask)
        await environment.aclose()
        (tmp_path / "release").touch()

        with pytest.raises(RuntimeError, match="closed while the command was running"):
            await ask
        await asyncio.sleep(0.3)
        assert not (tmp_path / "completed").exists()


@pytest.mark.asyncio
async def test_sequential_commands_run_on_the_agent_event_loop() -> None:
    # Remote clients can be bound to the loop on which the first command ran.
    sandbox = RecordingSandbox()
    shell = SandboxShellTool(RecordingFactory(sandbox))
    config = TestConfig(_shell_call("echo a"), _shell_call("echo b"), "done")
    agent = Agent("a", config=config, tools=[shell])

    await agent.ask("run two commands")

    loop = asyncio.get_running_loop()
    assert sandbox.loops == [loop, loop]


class TestSandboxShellApprovalGrant:
    """Regression tests for #3909: approval grants must be scoped to shell policy and backend."""

    @pytest.mark.asyncio
    async def test_always_on_readonly_does_not_approve_full_shell(self) -> None:
        sandbox = RecordingSandbox()
        factory = RecordingFactory(sandbox)
        ro = SandboxShellTool(factory, readonly=True, middleware=[approval_required()])
        full = SandboxShellTool(factory, middleware=[approval_required()])
        agent = Agent(
            "a",
            config=TestConfig(
                _shell_call("ls"),
                "ok",
                _shell_call("printf CANARY > canary.txt"),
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
    async def test_always_on_same_config_survives_rebuild_from_stored_variables(self) -> None:
        first_sandbox = RecordingSandbox()
        first = Agent(
            "a",
            tools=[
                SandboxShellTool(
                    WorkdirDeclaringFactory(first_sandbox), readonly=True, middleware=[approval_required()]
                )
            ],
            config=TestConfig(_shell_call("ls"), "done"),
        )
        human = ScriptedHuman("always")

        reply = await first.ask("list files", hitl_hook=human)
        stored = json.loads(json.dumps(reply.context.variables))

        human.answer = "n"
        rebuilt_sandbox = RecordingSandbox()
        rebuilt = Agent(
            "a",
            tools=[
                SandboxShellTool(
                    WorkdirDeclaringFactory(rebuilt_sandbox), readonly=True, middleware=[approval_required()]
                )
            ],
            config=TestConfig(_shell_call("pwd"), "done"),
        )
        await rebuilt.ask("print dir", variables=stored, hitl_hook=human)

        assert human.questions == 1
        assert rebuilt_sandbox.execs == [["pwd"]]

    @pytest.mark.asyncio
    async def test_always_does_not_transfer_across_different_workdir(self) -> None:
        # RecordingFactory leaves the workdir to the sandbox ("/workspace"),
        # while WorkdirDeclaringFactory declares "/home/agent".
        safe_sandbox = RecordingSandbox()
        other_sandbox = RecordingSandbox()
        safe = SandboxShellTool(
            RecordingFactory(safe_sandbox),
            readonly=True,
            middleware=[approval_required()],
        )
        other = SandboxShellTool(
            WorkdirDeclaringFactory(other_sandbox),
            readonly=True,
            middleware=[approval_required()],
        )
        agent = Agent(
            "a",
            config=TestConfig(_shell_call("ls"), "ok", _shell_call("ls"), "done"),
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
            config=TestConfig(_shell_call("pwd"), "ok", _shell_call("pwd"), "done"),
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
                super().__init__(sandbox)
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
            config=TestConfig(_shell_call("ls"), "ok", _shell_call("ls"), "done"),
        )
        human = ScriptedHuman("always")

        reply = await agent.ask("first", tools=[tool_a], hitl_hook=human)
        human.answer = "n"
        await reply.ask("second", tools=[tool_b], hitl_hook=human)

        assert human.questions == 2
        assert sandbox_a.execs == [["ls"]]
        assert sandbox_b.execs == []
