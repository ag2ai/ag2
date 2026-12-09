# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import sys
from copy import deepcopy
from pathlib import Path, PurePosixPath
from unittest.mock import MagicMock

import pytest
from dirty_equals import IsPartialDict, IsStr
from sprites import AsyncSprite, AsyncSpritesClient
from sprites.async_filesystem import AsyncSpriteFilesystem, AsyncSpritePath
from sprites.exceptions import APIError, FilesystemError, IsADirectoryError_, NetworkError, PermissionError_
from sprites.exceptions import TimeoutError as SpriteTimeoutError
from sprites.exec import CompletedProcess

from ag2 import Agent, Context, TextInput, Variable
from ag2.events import ToolCallEvent, ToolResultsEvent
from ag2.extensions.sprites import SpritesEnvironment, SpritesSandbox
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import SandboxCodeTool, SandboxShellTool
from ag2.tools.sandbox import CodeAdapter, ExecResult, LanguageRunner, Sandbox, SandboxFactory, WorkdirAware
from ag2.tools.sandbox.adapter import ShellAdapter


@pytest.fixture
def sprite() -> MagicMock:
    remote = MagicMock(spec=AsyncSprite)
    remote.client = MagicMock(spec=AsyncSpritesClient)
    remote.run.return_value = CompletedProcess(args=["pwd"], returncode=0, stdout=b"ok\n", stderr=b"")
    remote.filesystem.return_value = MagicMock(spec=AsyncSpriteFilesystem)
    remote.filesystem.return_value.path.return_value = MagicMock(spec=AsyncSpritePath)
    return remote


@pytest.mark.asyncio
async def test_protocols_and_caller_owned_lifecycle(sprite: MagicMock) -> None:
    env = SpritesEnvironment(sprite, workdir="/home/sprite/project")
    assert isinstance(env, SandboxFactory)
    assert isinstance(env, WorkdirAware)
    assert env.workdir == PurePosixPath("/home/sprite/project")
    assert SandboxShellTool(env).workdir == env.workdir
    assert deepcopy(env) is env
    assert isinstance(deepcopy(SandboxCodeTool(env)), SandboxCodeTool)
    async with env.open() as sandbox:
        assert isinstance(sandbox, Sandbox)
        assert sandbox.workdir == env.workdir
        assert sandbox.host_workdir is None
        assert deepcopy(sandbox) is sandbox
    sprite.run.assert_not_called()
    sprite.filesystem.assert_not_called()


@pytest.mark.parametrize("timeout", [None, "60", True, 0, -1, float("inf"), float("nan")])
def test_rejects_invalid_timeout(sprite: MagicMock, timeout: object) -> None:
    with pytest.raises(ValueError, match="timeout"):
        SpritesEnvironment(sprite, timeout=timeout)


@pytest.mark.parametrize("limit", [0, -1, 0.5, None, True])
def test_rejects_invalid_output_limit(sprite: MagicMock, limit: object) -> None:
    with pytest.raises(ValueError, match="max_output"):
        SpritesEnvironment(sprite, max_output=limit)


def test_rejects_relative_workdir(sprite: MagicMock) -> None:
    with pytest.raises(ValueError, match="workdir"):
        SpritesEnvironment(sprite, workdir="project")


@pytest.mark.asyncio
async def test_output_and_env_and_per_call_timeout(sprite: MagicMock) -> None:
    sprite.run.return_value = CompletedProcess(args=["test"], returncode=7, stdout=b"start\n", stderr=b"error\xff")
    env_vars = {"BASE": "one", "OVERRIDE": "old"}
    sandbox = SpritesSandbox(sprite, env_vars=env_vars, max_output=6)
    env_vars["BASE"] = "changed"
    result = await sandbox.exec(["test", "$(literal) 'arg'"], env={"OVERRIDE": "new"}, timeout=0.5)
    assert result == ExecResult(output="error\ufffd\n[truncated: showing last 6 of 12 chars]", exit_code=7)
    sprite.run.assert_awaited_once_with(
        "test",
        "$(literal) 'arg'",
        capture_output=True,
        check=False,
        cwd="/home/sprite",
        env={"BASE": "one", "OVERRIDE": "new"},
        timeout=0.5,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [SpriteTimeoutError("private diagnostic"), TimeoutError()])
async def test_deadline_returns_124_without_claiming_termination(sprite: MagicMock, error: Exception) -> None:
    sprite.run.side_effect = error
    result = await SpritesSandbox(sprite, timeout=30).exec(["sleep", "60"])
    assert result == ExecResult(
        output="Sprite command timed out after 30s; it may still be running in the Sprite.", exit_code=124
    )
    sprite.run.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            NetworkError("private diagnostic"),
            "Sprite execution status is unknown (NetworkError); no retry was attempted.",
        ),
        (
            APIError("private diagnostic", status_code=429),
            "Sprite execution status is unknown (APIError, HTTP 429); no retry was attempted.",
        ),
    ],
)
async def test_sdk_failure_returns_unknown_status_without_diagnostics(
    sprite: MagicMock, error: Exception, message: str, caplog: pytest.LogCaptureFixture
) -> None:
    sprite.run.side_effect = error
    result = await SpritesSandbox(sprite).exec(["sleep", "30"])
    assert result == ExecResult(output=message, exit_code=1)
    assert any(record.exc_info and record.exc_info[1] is error for record in caplog.records)
    sprite.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_sdk_failure_reaches_the_model_as_a_tool_result(sprite: MagicMock) -> None:
    sprite.run.side_effect = NetworkError("private diagnostic")
    config = TrackingConfig(
        TestConfig(ToolCallEvent(name="run_shell_command", arguments=json.dumps({"command": "ls"})), "done")
    )
    agent = Agent("developer", config=config, tools=[SandboxShellTool(SpritesEnvironment(sprite))])
    reply = await agent.ask("List files.")
    assert await reply.content() == "done"
    results: ToolResultsEvent = config.mock.call_args_list[1].args[0]
    assert results.results[0].result.parts == [
        TextInput(IsStr(regex=r"(?s).*execution status is unknown \(NetworkError\).*"))
    ]


@pytest.mark.asyncio
async def test_context_and_close_leave_sprite_and_client_usable(sprite: MagicMock) -> None:
    env = SpritesEnvironment(sprite)
    async with env:
        async with env.open() as first:
            await first.exec(["pwd"])
        async with env.open() as second:
            assert second is first
    await env.aclose()
    await second.exec(["pwd"])
    sprite.delete.assert_not_called()
    sprite.client.aclose.assert_not_called()
    sprite.client.create_sprite.assert_not_called()
    assert sprite.run.await_count == 2


@pytest.mark.asyncio
async def test_empty_argv_never_calls_sdk(sprite: MagicMock) -> None:
    assert await SpritesSandbox(sprite).exec([]) == ExecResult(output="", exit_code=2)
    sprite.run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/etc/passwd", "../outside", "nested/../../outside", "."])
async def test_file_paths_reject_escaping_and_directory_targets(sprite: MagicMock, path: str) -> None:
    sandbox = SpritesSandbox(sprite)
    with pytest.raises(ValueError):
        await sandbox.put_file(PurePosixPath(path), b"content")
    with pytest.raises(ValueError):
        await sandbox.remove_file(PurePosixPath(path))
    sprite.filesystem.assert_not_called()


@pytest.mark.asyncio
async def test_file_io_uses_sdk_and_missing_file_cleanup_is_idempotent(sprite: MagicMock) -> None:
    sandbox = SpritesSandbox(sprite, workdir="/home/sprite/project")
    await sandbox.put_file(PurePosixPath("script.js"), b"console.log(42)")
    await sandbox.remove_file(PurePosixPath("script.js"))
    sprite.filesystem.assert_called_with("/home/sprite/project")
    path = sprite.filesystem.return_value.path
    path.assert_called_with("script.js")
    path.return_value.write_bytes.assert_awaited_once_with(b"console.log(42)")
    path.return_value.unlink.assert_awaited_once_with(missing_ok=True)


@pytest.mark.asyncio
async def test_file_mode_adapter_cleans_only_its_script(sprite: MagicMock) -> None:
    adapter = CodeAdapter(SpritesEnvironment(sprite), languages=("javascript",))
    assert (await adapter.run("console.log(42)", "javascript")).exit_code == 0
    remote_path = sprite.filesystem.return_value.path
    names = [call.args[0] for call in remote_path.call_args_list]
    assert len(names) == 2 and names[0] == names[1]
    assert names[0].startswith("ag2_") and names[0].endswith(".js")
    remote_path.return_value.unlink.assert_awaited_once_with(missing_ok=True)


class LocalTransport:
    """Execute SDK argv in a temporary directory, standing in for the Sprite's shared filesystem."""

    def __init__(self, path: Path) -> None:
        self.path = path

    async def run(self, *args: str, **kwargs: object) -> CompletedProcess:
        env = {**os.environ, **(kwargs.get("env") or {})}  # type: ignore[dict-item]
        process = await asyncio.create_subprocess_exec(
            *args,
            cwd=self.path,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=10)
        return CompletedProcess(args=list(args), returncode=process.returncode, stdout=stdout, stderr=stderr)


@pytest.fixture
def local_sprite(sprite: MagicMock, tmp_path: Path) -> MagicMock:
    if sys.platform == "win32":
        pytest.skip("Sprites run POSIX processes; local execution tests require POSIX")
    sprite.run.side_effect = LocalTransport(tmp_path).run
    return sprite


@pytest.mark.asyncio
async def test_two_tools_share_files_through_agent(local_sprite: MagicMock) -> None:
    env = SpritesEnvironment(local_sprite)
    config = TrackingConfig(
        TestConfig(
            ToolCallEvent(
                name="run_code",
                arguments=json.dumps({
                    "code": "from pathlib import Path; Path('shared.txt').write_text('persistent')",
                    "language": "python",
                }),
            ),
            ToolCallEvent(name="run_shell_command", arguments=json.dumps({"command": "cat shared.txt"})),
            "done",
        )
    )
    agent = Agent(
        "developer",
        config=config,
        tools=[
            SandboxCodeTool(env, runners={"python": LanguageRunner(inline_argv=(sys.executable, "-c"))}),
            SandboxShellTool(env),
        ],
    )
    reply = await agent.ask("Write a file with Python, then read it with the shell.")
    assert await reply.content() == "done"
    results: ToolResultsEvent = config.mock.call_args_list[2].args[0]
    assert results.results[0].result.parts == [TextInput("persistent")]
    assert local_sprite.run.await_count == 2
    assert "persistent" in await ShellAdapter(env).run("cat shared.txt")


@pytest.mark.asyncio
async def test_cancellation_propagates_without_retry_or_deleting_sprite(sprite: MagicMock) -> None:
    sprite.run.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await SpritesSandbox(sprite).exec(["sleep", "30"])
    sprite.run.assert_awaited_once()
    sprite.delete.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
async def test_invalid_per_call_timeout_never_starts_a_command(sprite: MagicMock, timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout"):
        await SpritesSandbox(sprite).exec(["pwd"], timeout=timeout)
    sprite.run.assert_not_called()


@pytest.mark.asyncio
async def test_file_errors_do_not_expose_sdk_diagnostics(sprite: MagicMock, caplog: pytest.LogCaptureFixture) -> None:
    path = sprite.filesystem.return_value.path.return_value
    path.write_bytes.side_effect = NetworkError("private diagnostic")
    path.unlink.side_effect = NetworkError("private diagnostic")
    sandbox = SpritesSandbox(sprite)
    with pytest.raises(RuntimeError, match="file write status is unknown") as write_error:
        await sandbox.put_file(PurePosixPath("script.js"), b"content")
    with pytest.raises(RuntimeError, match="file removal status is unknown") as remove_error:
        await sandbox.remove_file(PurePosixPath("script.js"))
    assert "private diagnostic" not in str(write_error.value)
    assert "private diagnostic" not in str(remove_error.value)
    path.write_bytes.assert_awaited_once()
    path.unlink.assert_awaited_once()
    errors = [record.exc_info[1] for record in caplog.records if record.exc_info]
    assert errors == [path.write_bytes.side_effect, path.unlink.side_effect]


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [b"  hello\n\t", b"\n\t ", b"123456"])
async def test_output_is_trimmed_without_false_truncation(sprite: MagicMock, output: bytes) -> None:
    sprite.run.return_value = CompletedProcess(args=["test"], returncode=0, stdout=output, stderr=b"")
    result = await SpritesSandbox(sprite, max_output=6).exec(["test"])
    assert result == ExecResult(output=output.decode().strip(), exit_code=0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "message"),
    [
        (PermissionError_("write", "/home/sprite/a.py"), "Sprite file write was rejected (PermissionError_)"),
        (IsADirectoryError_("write", "/home/sprite/a.py"), "Sprite file write was rejected (IsADirectoryError_)"),
        (FilesystemError("connect timeout", "write", "/home/sprite/a.py"), "Sprite file write status is unknown"),
    ],
)
async def test_file_write_distinguishes_rejection_from_unknown_outcome(
    sprite: MagicMock, error: Exception, message: str
) -> None:
    sprite.filesystem.return_value.path.return_value.write_bytes.side_effect = error
    with pytest.raises(RuntimeError, match=message.replace("(", r"\(").replace(")", r"\)")):
        await SpritesSandbox(sprite).put_file(PurePosixPath("a.py"), b"x")


@pytest.mark.asyncio
async def test_code_environment_sends_code_as_a_file_not_an_argument(sprite: MagicMock) -> None:
    code = "print('x')\n" + "#" * 20_000
    adapter = SpritesEnvironment(sprite, workdir="/home/sprite/project").code_environment()
    assert (await adapter.run(code, "python")).exit_code == 0
    remote_path = sprite.filesystem.return_value.path
    [name] = {call.args[0] for call in remote_path.call_args_list}
    assert name.endswith(".py")
    remote_path.return_value.write_bytes.assert_awaited_once_with(code.encode())
    sprite.run.assert_awaited_once_with(
        "python",
        f"/home/sprite/project/{name}",
        capture_output=True,
        check=False,
        cwd="/home/sprite/project",
        env={},
        timeout=60,
    )
    remote_path.return_value.unlink.assert_awaited_once_with(missing_ok=True)


@pytest.mark.asyncio
class TestOpenVariables:
    async def test_open_resolves_env_vars_variable_from_context(self, sprite: MagicMock) -> None:
        env = SpritesEnvironment(sprite, env_vars=Variable("sprite_env"))
        context = Context(stream=MagicMock(), variables={"sprite_env": {"API_KEY": "from-context"}})
        async with env.open(context) as sandbox:
            await sandbox.exec(["pwd"])
        assert sprite.run.await_args.kwargs == IsPartialDict({"env": {"API_KEY": "from-context"}})

    async def test_variable_reaches_sprite_through_agent(self, sprite: MagicMock) -> None:
        agent = Agent(
            "developer",
            config=TestConfig(
                ToolCallEvent(name="run_shell_command", arguments=json.dumps({"command": "env"})), "done"
            ),
            tools=[SandboxShellTool(SpritesEnvironment(sprite, env_vars=Variable("sprite_env")))],
        )
        await agent.ask("Print the environment.", variables={"sprite_env": {"API_KEY": "tenant-secret"}})
        assert sprite.run.await_args.kwargs == IsPartialDict({"env": {"API_KEY": "tenant-secret"}})

    async def test_open_caches_sandbox_per_resolved_env_vars(self, sprite: MagicMock) -> None:
        env = SpritesEnvironment(sprite, env_vars=Variable("sprite_env"))
        first = Context(stream=MagicMock(), variables={"sprite_env": {"A": "1", "B": "2"}})
        reordered = Context(stream=MagicMock(), variables={"sprite_env": {"B": "2", "A": "1"}})
        second = Context(stream=MagicMock(), variables={"sprite_env": {"A": "2", "B": "2"}})
        async with env.open(first) as one, env.open(reordered) as again, env.open(second) as other:
            assert again is one
            assert other is not one

    async def test_open_missing_variable_raises_key_error(self, sprite: MagicMock) -> None:
        env = SpritesEnvironment(sprite, env_vars=Variable("sprite_env"))
        with pytest.raises(KeyError, match="sprite_env"):
            async with env.open(Context(stream=MagicMock(), variables={})):
                pass

    async def test_missing_context_for_variable_raises(self, sprite: MagicMock) -> None:
        env = SpritesEnvironment(sprite, env_vars=Variable("sprite_env"))
        with pytest.raises(RuntimeError, match="Variable but no Context"):
            async with env.open():
                pass


def test_sandbox_rejects_variable_env_vars(sprite: MagicMock) -> None:
    with pytest.raises(TypeError, match="concrete value"):
        SpritesSandbox(sprite, env_vars=Variable("sprite_env"))  # type: ignore[arg-type]
