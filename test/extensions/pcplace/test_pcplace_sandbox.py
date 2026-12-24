# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for PCPlaceSandbox; the PC Place client is fully mocked."""

import asyncio
import io
import tarfile
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from ag2.annotations import Variable
from ag2.extensions.pcplace import PCPlaceError
from ag2.extensions.pcplace.sandbox import PCPlaceSandbox, build_command
from ag2.tools.sandbox import ExecResult


def _answer(stdout: str = "", stderr: str = "", exit_code: int = 0, timed_out: bool = False) -> dict[str, Any]:
    return {"stdout": stdout, "stderr": stderr, "exit_code": exit_code, "timed_out": timed_out}


def _fake_client(*answers: dict[str, Any], state: str = "running") -> Any:
    # The first exec is the `mkdir -p <workdir>` run while the PC is prepared;
    # tests pass the answers of their own commands after it.
    return SimpleNamespace(
        base_url="https://api.pc.place",
        create_pc=AsyncMock(return_value={"name": "ag2-test", "state": state}),
        wait_running=AsyncMock(return_value=None),
        set_internet=AsyncMock(return_value=None),
        exec=AsyncMock(side_effect=[_answer(), *answers] if answers else None, return_value=_answer()),
        upload_tar=AsyncMock(return_value=None),
        pause_pc=AsyncMock(return_value={}),
        start_pc=AsyncMock(return_value={}),
        delete_pc=AsyncMock(return_value=None),
        close=AsyncMock(return_value=None),
    )


def _sandbox(client: Any, **kwargs: Any) -> PCPlaceSandbox:
    return PCPlaceSandbox(client=client, api_key="pcp_test", **kwargs)


class TestConstruction:
    def test_invalid_timeouts_rejected(self) -> None:
        with pytest.raises(ValueError, match="timeout"):
            _sandbox(_fake_client(), timeout=0)
        with pytest.raises(ValueError, match="create_timeout"):
            _sandbox(_fake_client(), create_timeout=0)

    def test_workdir_is_posix(self) -> None:
        assert _sandbox(_fake_client(), workdir="/srv").workdir == PurePosixPath("/srv")

    def test_host_workdir_none(self) -> None:
        assert _sandbox(_fake_client()).host_workdir is None

    def test_invalid_default_env_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="environment variable name"):
            _sandbox(_fake_client(), env={"1BAD": "x"})

    @pytest.mark.parametrize("name", ["A-upper", "x", "-dash", "ends-", "a" * 33, "has_underscore"])
    def test_invalid_pc_name_rejected(self, name: str) -> None:
        with pytest.raises(ValueError, match="PC name"):
            _sandbox(_fake_client(), name=name)

    def test_variable_rejected_in_constructor(self) -> None:
        with pytest.raises(TypeError):
            PCPlaceSandbox(client=Variable("client"), api_key="pcp_test")  # type: ignore[arg-type]


class TestBuildCommand:
    def test_quotes_argv(self) -> None:
        assert build_command(["python", "-c", "print('a b')"], {}) == "python -c 'print('\"'\"'a b'\"'\"')'; exit $?"

    def test_exports_env_before_the_command(self) -> None:
        assert build_command(["env"], {"A": "x y", "B": "it's"}) == "export A='x y' B='it'\"'\"'s'; env; exit $?"


@pytest.mark.asyncio
class TestExec:
    async def test_maps_command_workdir_timeout_and_output(self) -> None:
        client = _fake_client(_answer(stdout="out\n", stderr="err\n", exit_code=3))
        sandbox = _sandbox(client, timeout=30, env={"BASE": "1"})

        actual = await sandbox.exec(["python", "-c", "print(42)"], env={"FOO": "bar"}, timeout=12)

        # `ExecResult.output` is contracted to arrive already trimmed.
        assert actual == ExecResult(output="out\nerr", exit_code=3)
        assert client.exec.await_args_list[-1].args == (
            "ag2-test",
            "export BASE=1 FOO=bar; python -c 'print(42)'; exit $?",
        )
        assert client.exec.await_args_list[-1].kwargs == {"cwd": "/home/pc", "timeout": 12}

    async def test_per_call_env_overrides_default_env(self) -> None:
        client = _fake_client(_answer())
        await _sandbox(client, env={"A": "1"}).exec(["true"], env={"A": "2"})
        assert client.exec.await_args_list[-1].args[1] == "export A=2; true; exit $?"

    async def test_default_timeout_used(self) -> None:
        client = _fake_client(_answer())
        await _sandbox(client, timeout=45).exec(["ls"])
        assert client.exec.await_args_list[-1].kwargs["timeout"] == 45

    @pytest.mark.parametrize(("given", "sent"), [(0.2, 1), (2.5, 3), (3600, 600)])
    async def test_timeout_is_whole_seconds_within_the_api_limit(self, given: float, sent: int) -> None:
        client = _fake_client(_answer())
        await _sandbox(client).exec(["ls"], timeout=given)
        assert client.exec.await_args_list[-1].kwargs["timeout"] == sent

    async def test_empty_argv_returns_failure(self) -> None:
        client = _fake_client()
        assert await _sandbox(client).exec([]) == ExecResult(output="", exit_code=2)
        client.create_pc.assert_not_awaited()

    async def test_invalid_env_name_rejected_before_anything_runs(self) -> None:
        client = _fake_client()
        with pytest.raises(ValueError, match="environment variable name"):
            await _sandbox(client).exec(["ls"], env={"BAD NAME": "x"})
        client.create_pc.assert_not_awaited()

    @pytest.mark.parametrize(("label", "exit_code"), [("not found", 127), ("not executable", 126), ("killed", 137)])
    async def test_shell_exit_codes_pass_through(self, label: str, exit_code: int) -> None:
        client = _fake_client(_answer(stderr=label, exit_code=exit_code))
        assert await _sandbox(client).exec(["x"]) == ExecResult(output=label, exit_code=exit_code)

    async def test_timeout_returns_124_with_partial_output(self) -> None:
        client = _fake_client(_answer(stdout="partial\n", exit_code=124, timed_out=True))
        result = await _sandbox(client).exec(["sleep", "99"], timeout=3)
        assert result == ExecResult(output="partial\nPC Place execution timed out after 3s", exit_code=124)

    async def test_timeout_without_output(self) -> None:
        client = _fake_client(_answer(exit_code=-1, timed_out=True))
        result = await _sandbox(client).exec(["sleep", "99"], timeout=3)
        assert result == ExecResult(output="PC Place execution timed out after 3s", exit_code=124)

    @pytest.mark.parametrize("exit_code", [None, -1])
    async def test_missing_exit_status_is_a_failure(self, exit_code: Any) -> None:
        client = _fake_client({"stdout": "x", "stderr": "", "exit_code": exit_code, "timed_out": False})
        result = await _sandbox(client).exec(["ls"])
        assert result == ExecResult(output="x\nPC Place execution ended without an exit status", exit_code=1)

    async def test_api_errors_become_a_failed_result(self) -> None:
        client = _fake_client()
        client.exec.side_effect = [_answer(), PCPlaceError("ag2-test is paused: start it first", status=409)]
        result = await _sandbox(client).exec(["ls"])
        assert result == ExecResult(output="PC Place error: ag2-test is paused: start it first", exit_code=1)

    async def test_silent_success_stays_silent(self) -> None:
        client = _fake_client(_answer())
        assert await _sandbox(client).exec(["true"]) == ExecResult(output="", exit_code=0)


@pytest.mark.asyncio
class TestFiles:
    async def test_put_file_uploads_a_tar_into_the_workdir(self) -> None:
        client = _fake_client()
        await _sandbox(client, workdir="/home/pc/work").put_file(PurePosixPath("a/b.txt"), b"hello")

        name, directory, archive = client.upload_tar.await_args.args
        assert (name, directory) == ("ag2-test", "/home/pc/work")
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            (member,) = tar.getmembers()
            assert member.name == "a/b.txt"
            assert member.mode == 0o644
            assert member.mtime > 0
            extracted = tar.extractfile(member)
            assert extracted is not None and extracted.read() == b"hello"

    async def test_remove_file_runs_rm_f_in_workdir(self) -> None:
        client = _fake_client(_answer())
        await _sandbox(client).remove_file(PurePosixPath("a/b.txt"))
        assert client.exec.await_args_list[-1].args[1] == "rm -f /home/pc/a/b.txt; exit $?"

    async def test_absolute_paths_rejected(self) -> None:
        client = _fake_client()
        sandbox = _sandbox(client)
        with pytest.raises(ValueError, match="Absolute"):
            await sandbox.put_file(PurePosixPath("/etc/passwd"), b"x")
        with pytest.raises(ValueError, match="Absolute"):
            await sandbox.remove_file(PurePosixPath("/etc/passwd"))
        client.create_pc.assert_not_awaited()


@pytest.mark.asyncio
class TestLifecycle:
    async def test_scope_creates_prepares_workdir_and_deletes_on_exit(self) -> None:
        client = _fake_client()
        async with _sandbox(client, size="4gb", image="my-image", workdir="/home/pc/w") as sandbox:
            assert sandbox.pc_name == "ag2-test"
            kwargs = client.create_pc.await_args.kwargs
            assert kwargs["size"] == "4gb" and kwargs["image"] == "my-image"
            assert kwargs["name"].startswith("ag2-")
            client.wait_running.assert_not_awaited()  # created already running
            client.set_internet.assert_not_awaited()
            assert client.exec.await_args_list[0].args == ("ag2-test", "mkdir -p /home/pc/w")
            assert client.exec.await_args_list[0].kwargs["cwd"] == "/"
        client.delete_pc.assert_awaited_once_with("ag2-test")
        client.close.assert_awaited_once()
        assert sandbox.closed and sandbox.pc_name is None

    async def test_waits_for_a_pc_that_is_still_being_made(self) -> None:
        client = _fake_client(state="creating")
        async with _sandbox(client, create_timeout=90):
            client.wait_running.assert_awaited_once_with("ag2-test", timeout=90)

    async def test_given_name_and_internet_are_used(self) -> None:
        client = _fake_client()
        async with _sandbox(client, name="my-box", internet=["pypi.org"]):
            assert client.create_pc.await_args.kwargs["name"] == "my-box"
            client.set_internet.assert_awaited_once_with("ag2-test", ["pypi.org"])

    async def test_pc_is_created_once_across_calls(self) -> None:
        client = _fake_client(_answer(), _answer())
        sandbox = _sandbox(client)
        await asyncio.gather(sandbox.exec(["a"]), sandbox.exec(["b"]))
        client.create_pc.assert_awaited_once()

    async def test_use_after_close_raises(self) -> None:
        sandbox = _sandbox(_fake_client())
        await sandbox.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            await sandbox.exec(["ls"])

    async def test_failed_close_is_not_raised_and_stays_retryable(self) -> None:
        client = _fake_client()
        sandbox = _sandbox(client)
        await sandbox.__aenter__()
        client.delete_pc.side_effect = [PCPlaceError("boom", status=500), None]

        await sandbox.aclose()
        assert sandbox.pc_name == "ag2-test"
        client.close.assert_not_awaited()

        await sandbox.aclose()
        assert sandbox.pc_name is None
        client.close.assert_awaited_once()

    @pytest.mark.parametrize(
        "failure",
        [PCPlaceError("PC Place could not make the PC ag2-test (state: failed)"), asyncio.CancelledError()],
    )
    async def test_readiness_failure_deletes_created_pc(self, failure: BaseException) -> None:
        client = _fake_client(state="creating")
        client.wait_running.side_effect = failure
        sandbox = _sandbox(client)
        with pytest.raises(type(failure)):
            await sandbox.__aenter__()
        client.delete_pc.assert_awaited_once_with("ag2-test")
        assert sandbox.pc_name is None

    async def test_workdir_failure_deletes_created_pc(self) -> None:
        client = _fake_client()
        client.exec.side_effect = [_answer(stderr="Permission denied", exit_code=1)]
        sandbox = _sandbox(client, workdir="/root/x")
        with pytest.raises(RuntimeError, match="Permission denied"):
            await sandbox.__aenter__()
        client.delete_pc.assert_awaited_once_with("ag2-test")

    async def test_failed_cleanup_keeps_the_pc_for_aclose(self) -> None:
        client = _fake_client(state="creating")
        client.wait_running.side_effect = PCPlaceError("not ready")
        client.delete_pc.side_effect = [PCPlaceError("down", status=503), None]
        sandbox = _sandbox(client)
        with pytest.raises(PCPlaceError, match="not ready"):
            await sandbox.__aenter__()
        assert sandbox.pc_name == "ag2-test"

        await sandbox.aclose()
        assert sandbox.pc_name is None

    async def test_no_new_pc_while_a_failed_one_is_still_alive(self) -> None:
        client = _fake_client(state="creating")
        client.wait_running.side_effect = [PCPlaceError("not ready"), None]
        client.delete_pc.side_effect = [PCPlaceError("down", status=503), PCPlaceError("down", status=503)]
        sandbox = _sandbox(client)
        with pytest.raises(PCPlaceError):
            await sandbox.__aenter__()
        with pytest.raises(RuntimeError, match="could not be deleted"):
            await sandbox.__aenter__()
        client.create_pc.assert_awaited_once()

    async def test_create_refusal_leaves_nothing_to_delete(self) -> None:
        client = _fake_client()
        client.create_pc.side_effect = PCPlaceError("add a card", status=402)
        sandbox = _sandbox(client)
        with pytest.raises(PCPlaceError, match="add a card"):
            await sandbox.__aenter__()
        assert sandbox.pc_name is None
        client.delete_pc.assert_not_awaited()

    async def test_close_waits_for_a_pc_being_created(self) -> None:
        gate = asyncio.Event()
        client = _fake_client()

        async def create(**kwargs: Any) -> dict[str, Any]:
            await gate.wait()
            return {"name": "ag2-test", "state": "running"}

        client.create_pc.side_effect = create
        sandbox = _sandbox(client)
        opening = asyncio.create_task(sandbox.__aenter__())
        await asyncio.sleep(0)
        closing = asyncio.create_task(sandbox.aclose())
        await asyncio.sleep(0)
        gate.set()
        await opening
        await closing
        client.delete_pc.assert_awaited_once_with("ag2-test")

    async def test_pause_and_resume_on_next_command(self) -> None:
        client = _fake_client(_answer(stdout="back"))
        sandbox = _sandbox(client)
        await sandbox.pause()  # nothing to pause before the PC exists
        client.pause_pc.assert_not_awaited()

        await sandbox.__aenter__()
        await sandbox.pause()
        await sandbox.pause()
        client.pause_pc.assert_awaited_once_with("ag2-test")

        assert await sandbox.exec(["echo", "back"]) == ExecResult(output="back", exit_code=0)
        client.start_pc.assert_awaited_once_with("ag2-test")

    async def test_explicit_resume(self) -> None:
        client = _fake_client()
        sandbox = _sandbox(client)
        await sandbox.__aenter__()
        await sandbox.resume()
        client.start_pc.assert_not_awaited()
        await sandbox.pause()
        await sandbox.resume()
        client.start_pc.assert_awaited_once_with("ag2-test")

    async def test_atexit_fallback_deletes_a_pc_left_behind(self) -> None:
        client = _fake_client()
        client.delete_pc.side_effect = PCPlaceError("down", status=503)
        sandbox = _sandbox(client)
        with patch("ag2.extensions.pcplace.sandbox.atexit") as atexit_mod:
            await sandbox.__aenter__()
            await sandbox.aclose()
            atexit_mod.register.assert_called_once()
        with patch("ag2.extensions.pcplace.sandbox.delete_pc_sync") as delete_sync:
            sandbox._atexit_close()
        delete_sync.assert_called_once_with(api_key="pcp_test", base_url="https://api.pc.place", name="ag2-test")

    async def test_deepcopy_returns_self(self) -> None:
        from copy import deepcopy

        sandbox = _sandbox(_fake_client())
        assert deepcopy(sandbox) is sandbox
