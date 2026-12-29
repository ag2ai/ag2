# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from base64 import b64encode
from collections.abc import AsyncGenerator
from contextlib import aclosing
from copy import deepcopy
from pathlib import PurePosixPath

import grpc
import pytest
import pytest_asyncio
from tenki import AsyncClient, CommandTimeoutError, PermissionDeniedError, SandboxError

from ag2.extensions.tenki.sandbox import TenkiSandbox
from ag2.testing import Gate
from ag2.tools.sandbox import ExecResult, Sandbox
from test.extensions._helpers import run_module

from ._helpers import TenkiApi
from ._helpers import api as api


@pytest_asyncio.fixture
async def client(api: TenkiApi) -> AsyncGenerator[AsyncClient]:
    async with AsyncClient(auth_token="tk_test", base_url=api.url) as client:
        yield client


@pytest_asyncio.fixture
async def sandbox(client: AsyncClient) -> AsyncGenerator[TenkiSandbox]:
    instance = TenkiSandbox(
        client=client, create_options={"workspace_id": "workspace-1", "max_duration": 900}, timeout=7
    )
    try:
        yield instance
    finally:
        await instance.aclose()


class TestConstruction:
    def test_invalid_timeout_rejected(self, client: AsyncClient) -> None:
        with pytest.raises(ValueError, match="timeout"):
            TenkiSandbox(client=client, create_options={}, timeout=0)

    def test_remote_workdir_and_deepcopy(self, client: AsyncClient) -> None:
        instance = TenkiSandbox(client=client, create_options={}, workdir="/srv")
        assert isinstance(instance, Sandbox)
        assert instance.workdir == PurePosixPath("/srv")
        assert instance.host_workdir is None
        assert deepcopy(instance) is instance


@pytest.mark.asyncio
class TestExec:
    async def test_maps_argv_environment_workdir_timeout_and_output(self, sandbox: TenkiSandbox, api: TenkiApi) -> None:
        api.stdout, api.stderr = b"  out\n", b"err\n"
        api.exit = {"exit_code": 3, "reason": "exit"}
        result = await sandbox.exec(["python", "-c", "print('a b')"], env={"FOO": "two words"}, timeout=12)

        assert result == ExecResult(output="out\nerr", exit_code=3)
        assert api.commands == [
            {
                "session_id": "sb-1",
                "cmd": ["python", "-c", "print('a b')"],
                "cwd": "/home/tenki",
                "env": {"FOO": "two words"},
                "stream_stdin": True,
                "timeout_ms": 12000,
            }
        ]

    async def test_empty_argv_does_not_create_a_session(self, sandbox: TenkiSandbox, api: TenkiApi) -> None:
        assert await sandbox.exec([]) == ExecResult(output="", exit_code=2)
        assert api.creates == api.commands == []

    @pytest.mark.parametrize(
        ("exit_code", "reason", "error_number", "expected"),
        [
            (0, "exit", 0, ExecResult("", 0)),
            (1, "process exited", 0, ExecResult("Tenki execution ended: process exited", 1)),
            (3, "exit", 0, ExecResult("Tenki execution ended: exit", 3)),
            # Commands without a wait status can have only the prose reason, only errno, or both.
            (
                -1,
                'exec: "nope": executable file not found in $PATH',
                0,
                ExecResult('Tenki execution ended: exec: "nope": executable file not found in $PATH', 127),
            ),
            (-1, "", 2, ExecResult("", 127)),
            (-1, "permission denied", 0, ExecResult("Tenki execution ended: permission denied", 126)),
            (
                -1,
                "fork/exec /home/tenki: permission denied",
                13,
                ExecResult("Tenki execution ended: fork/exec /home/tenki: permission denied", 126),
            ),
            (-1, "", 13, ExecResult("", 126)),
            (-1, "something else", 0, ExecResult("Tenki execution ended: something else", 1)),
        ],
    )
    async def test_silent_exits_and_start_failures(
        self, sandbox: TenkiSandbox, api: TenkiApi, exit_code: int, reason: str, error_number: int, expected: ExecResult
    ) -> None:
        api.exit = {"exit_code": exit_code, "reason": reason, "errno": error_number}
        assert await sandbox.exec(["sh"]) == expected

    @pytest.mark.parametrize("signal", ["killed", "terminated"])
    async def test_signal_is_preserved_without_a_wait_status(
        self, sandbox: TenkiSandbox, api: TenkiApi, signal: str
    ) -> None:
        api.exit = {"exit_code": -1, "reason": "signaled", "signal": signal}
        assert await sandbox.exec(["sh"]) == ExecResult(
            f"Tenki execution ended: signaled\nTenki execution signal: {signal}", 128
        )

    @pytest.mark.parametrize("exit_code", [0, 3, -1])
    async def test_timeout_flag_overrides_status_but_keeps_output(
        self, sandbox: TenkiSandbox, api: TenkiApi, exit_code: int
    ) -> None:
        api.stdout, api.stderr = b"partial output\n", b"partial error\n"
        api.exit = {"exit_code": exit_code, "reason": "exit", "timed_out": True}
        assert await sandbox.exec(["sh"], timeout=2) == ExecResult(
            "partial output\npartial error\nTenki execution timed out after 2s", 124
        )

    async def test_timeout_reason_takes_precedence_over_signal(self, sandbox: TenkiSandbox, api: TenkiApi) -> None:
        api.exit = {"exit_code": -1, "signal": "terminated", "reason": "timeout"}
        assert await sandbox.exec(["sleep", "10"], timeout=2) == ExecResult("Tenki execution timed out after 2s", 124)

    async def test_silent_timeout_uses_default_budget(self, sandbox: TenkiSandbox, api: TenkiApi) -> None:
        api.exit = {"exit_code": 0, "timed_out": True}
        assert await sandbox.exec(["sleep", "10"]) == ExecResult("Tenki execution timed out after 7s", 124)
        assert api.commands == [
            {
                "session_id": "sb-1",
                "cmd": ["sleep", "10"],
                "cwd": "/home/tenki",
                "stream_stdin": True,
                "timeout_ms": 7000,
            }
        ]

    @pytest.mark.parametrize(
        ("code", "details", "expected"),
        [
            (
                grpc.StatusCode.DEADLINE_EXCEEDED,
                "deadline exceeded",
                ExecResult("Tenki execution timed out after 2s: deadline exceeded", 124),
            ),
            (grpc.StatusCode.PERMISSION_DENIED, "execution denied", ExecResult("Tenki error: execution denied", 1)),
        ],
    )
    async def test_sdk_errors_return_results_and_leave_session_usable(
        self, sandbox: TenkiSandbox, api: TenkiApi, code: grpc.StatusCode, details: str, expected: ExecResult
    ) -> None:
        api.run_error = (code, details)
        assert await sandbox.exec(["sleep", "10"], timeout=2) == expected
        api.run_error = None
        assert await sandbox.exec(["true"]) == ExecResult("", 0)
        assert len(api.creates) == 1


@pytest.mark.asyncio
class TestFileIO:
    async def test_relative_write_and_nonrecursive_remove(self, client: AsyncClient, api: TenkiApi) -> None:
        path = PurePosixPath("dir/hello world.txt")
        content = b"\x00world\xff"
        async with TenkiSandbox(
            client=client, create_options={"workspace_id": "workspace-1"}, workdir="/srv"
        ) as sandbox:
            await sandbox.put_file(path, content)
            await sandbox.remove_file(path)
            api.remove_error = (grpc.StatusCode.NOT_FOUND, "no such file or directory")
            await sandbox.remove_file(path)
        target = {"session_id": "sb-1", "path": "/srv/dir/hello world.txt"}
        assert api.writes == [{**target, "content": b64encode(content).decode()}]
        # Proto3 omits recursive=False on the wire.
        assert api.removes == [target, target]
        assert api.terminations == ["sb-1"]

    async def test_file_operations_propagate_permission_errors(self, sandbox: TenkiSandbox, api: TenkiApi) -> None:
        path = PurePosixPath("file.txt")
        api.write_error = api.remove_error = (grpc.StatusCode.PERMISSION_DENIED, "read-only directory")
        with pytest.raises(PermissionDeniedError, match="read-only directory"):
            await sandbox.put_file(path, b"data")
        with pytest.raises(PermissionDeniedError, match="read-only directory"):
            await sandbox.remove_file(path)

    async def test_absolute_paths_rejected_before_creation(self, sandbox: TenkiSandbox, api: TenkiApi) -> None:
        path = PurePosixPath("/etc/passwd")
        with pytest.raises(ValueError, match="Absolute paths are not allowed in put_file"):
            await sandbox.put_file(path, b"x")
        with pytest.raises(ValueError, match="Absolute paths are not allowed in remove_file"):
            await sandbox.remove_file(path)
        assert api.creates == api.writes == api.removes == []


@pytest.mark.asyncio
class TestLifecycle:
    async def test_close_releases_client_after_workspace_discovery_fails(
        self, client: AsyncClient, api: TenkiApi
    ) -> None:
        api.workspaces = ("one", "two")
        async with aclosing(TenkiSandbox(client=client, create_options={})) as sandbox:
            with pytest.raises(RuntimeError, match="multiple workspaces.*workspace_id"):
                await sandbox.exec(["ls"])
        assert sandbox.closed
        with pytest.raises(SandboxError, match="Channel is closed"):
            await client.who_am_i()
        assert api.identities == [{}]
        assert api.creates == []
        assert api.terminations == []

    async def test_exit_terminates_once_and_releases_client(
        self, sandbox: TenkiSandbox, client: AsyncClient, api: TenkiApi
    ) -> None:
        assert not sandbox.closed and api.creates == []
        async with sandbox as opened:
            assert opened is sandbox
            assert len(api.creates) == 1
            assert api.waits == []
            assert api.terminations == []
        await sandbox.aclose()
        assert sandbox.closed
        with pytest.raises(RuntimeError, match="has been closed"):
            await sandbox.exec(["true"])
        with pytest.raises(SandboxError, match="Channel is closed"):
            await client.who_am_i()
        assert api.terminations == ["sb-1"]
        assert api.identities == api.commands == []

    async def test_failed_close_retains_a_working_client_for_retry(
        self, sandbox: TenkiSandbox, client: AsyncClient, api: TenkiApi
    ) -> None:
        api.fail_close_once = True
        async with sandbox:
            pass
        assert sandbox.closed
        assert api.terminations == ["sb-1"]
        await client.who_am_i()
        assert api.identities == [{}]
        await sandbox.aclose()
        await sandbox.aclose()
        assert api.terminations == ["sb-1", "sb-1"]
        with pytest.raises(SandboxError, match="Channel is closed"):
            await client.who_am_i()

    @pytest.mark.parametrize("cleanup_fails", [False, True])
    async def test_readiness_failure_attempts_cleanup_and_preserves_original_error(
        self, sandbox: TenkiSandbox, api: TenkiApi, cleanup_fails: bool
    ) -> None:
        api.creating = api.fail_ready = True
        api.fail_close_once = cleanup_fails
        with pytest.raises(PermissionDeniedError, match="readiness failed"):
            async with sandbox:
                pass
        [(session_id, remaining)] = api.waits
        assert session_id == "sb-1" and remaining == pytest.approx(7, abs=1)
        assert api.terminations == ["sb-1"]
        assert api.commands == []

    async def test_readiness_deadline_terminates_created_session(self, client: AsyncClient, api: TenkiApi) -> None:
        api.creating = True
        api.ready_gate = Gate()
        sandbox = TenkiSandbox(client=client, create_options={"workspace_id": "workspace-1"}, timeout=0.2)
        try:
            with pytest.raises(CommandTimeoutError):
                await asyncio.wait_for(sandbox.exec(["true"]), timeout=5)
        finally:
            api.ready_gate.release()
            await sandbox.aclose()
        assert api.ready_gate.entered
        assert api.terminations == ["sb-1"]
        assert api.commands == []

    async def test_cancelled_readiness_terminates_before_retry(self, sandbox: TenkiSandbox, api: TenkiApi) -> None:
        api.creating = True
        api.ready_gate = Gate()
        async with asyncio.TaskGroup() as group:
            creating = group.create_task(sandbox.exec(["true"]))
            await api.ready_gate.wait_until_running()
            creating.cancel()
        assert creating.cancelled()
        assert api.terminations == ["sb-1"]
        assert api.commands == []
        api.creating = False
        assert await sandbox.exec(["true"]) == ExecResult("", 0)
        await sandbox.aclose()
        assert api.terminations == ["sb-1", "sb-2"]

    async def test_concurrent_first_use_waits_for_one_ready_session(self, sandbox: TenkiSandbox, api: TenkiApi) -> None:
        api.creating = True
        api.ready_gate = Gate()
        async with asyncio.TaskGroup() as group:
            first = group.create_task(sandbox.exec(["true"]))
            await api.ready_gate.wait_until_running()
            second = group.create_task(sandbox.exec(["true"]))
            await asyncio.sleep(0)  # Give the second caller a turn while readiness is blocked.
            assert not second.done() and api.commands == []
            api.ready_gate.release()
        assert first.result() == second.result() == ExecResult("", 0)
        assert len(api.creates) == 1
        [(session_id, remaining)] = api.waits
        assert session_id == "sb-1" and remaining == pytest.approx(7, abs=1)
        assert [command["session_id"] for command in api.commands] == ["sb-1", "sb-1"]

    async def test_sync_exit_fallback_only_retries_outstanding_sessions(self, api: TenkiApi) -> None:
        api.fail_close_once = True
        await asyncio.to_thread(
            run_module,
            "test.extensions.tenki._exit",
            str(api.port),
            env={"TENKI_API_URL": api.url, "TENKI_API_KEY": "tk_dummy"},
        )
        assert api.lookups == [("sb-3", "Bearer tk_unclosed"), ("sb-1", "Bearer tk_retry")]
        assert api.terminations == ["sb-1", "sb-2", "sb-3", "sb-1"]
