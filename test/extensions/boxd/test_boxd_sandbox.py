# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from base64 import b64encode
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, aclosing
from copy import deepcopy
from pathlib import PurePosixPath

import grpc
import pytest
import pytest_asyncio
from boxd import AsyncBoxd, AuthenticationError, BoxdError

from ag2.extensions.boxd.sandbox import BoxdSandbox
from ag2.testing import Gate
from ag2.tools.sandbox import ExecResult
from test.extensions.boxd._helpers import BoxdApi, Output, in_workdir
from test.extensions.boxd._helpers import boxd_api as boxd_api


class TrackedBoxd(AsyncBoxd):
    # The SDK transparently reopens a closed channel on the next request.
    closes: int = 0

    async def close(self) -> None:
        await super().close()
        self.closes += 1


@pytest_asyncio.fixture
async def client(api: BoxdApi) -> AsyncGenerator[TrackedBoxd]:
    client = TrackedBoxd(api_key="test", base_url=api.url, region="fra", max_retries=0)
    async with client:
        yield client


@pytest_asyncio.fixture
async def sandbox(client: AsyncBoxd, api: BoxdApi) -> AsyncGenerator[BoxdSandbox]:
    sandbox = BoxdSandbox(client=client, api_key="test", create_options={})
    try:
        yield sandbox
    finally:
        api.delete_errors.clear()
        await sandbox.aclose()


async def assert_exec_rejected(sandbox: BoxdSandbox) -> None:
    with pytest.raises(RuntimeError, match="closed"):
        await sandbox.exec(["ls"])


class TestConstruction:
    def test_invalid_timeout_rejected(self, client: AsyncBoxd) -> None:
        with pytest.raises(ValueError, match="timeout"):
            BoxdSandbox(client=client, api_key="test", create_options={}, timeout=0)

    def test_remote_workdir_and_deepcopy(self, client: AsyncBoxd) -> None:
        sandbox = BoxdSandbox(client=client, api_key="test", create_options={}, workdir="/srv")
        assert sandbox.workdir == PurePosixPath("/srv")
        assert sandbox.host_workdir is None
        assert deepcopy(sandbox) is sandbox

    def test_invalid_default_env_name_rejected(self, client: AsyncBoxd) -> None:
        with pytest.raises(ValueError, match="environment variable name"):
            BoxdSandbox(client=client, api_key="test", create_options={}, env={"1BAD": "x"})


@pytest.mark.asyncio
class TestExec:
    async def test_maps_argv_environment_workdir_timeout_and_output(self, client: AsyncBoxd, api: BoxdApi) -> None:
        async with BoxdSandbox(client=client, api_key="test", create_options={}, timeout=30) as sandbox:
            api.results = [Output(b" out\n", b"err\n", 3)]
            result = await sandbox.exec(["python", "-c", "print(42)"], env={"FOO": "two words"}, timeout=12)

        assert result == ExecResult(output="out\nerr", exit_code=3)
        assert api.commands[-1] == {
            "vm_id": "m-1",
            "command": in_workdir("/home/boxd", "python -c 'print(42)'", env="FOO='two words'"),
        }
        assert api.deadlines[-2:] == [pytest.approx(30, abs=1), pytest.approx(12, abs=1)]

    async def test_default_timeout_and_no_env(self, client: AsyncBoxd, api: BoxdApi) -> None:
        async with BoxdSandbox(client=client, api_key="test", create_options={}, timeout=7) as sandbox:
            assert await sandbox.exec(["true"]) == ExecResult(output="", exit_code=0)

        assert api.commands[-1] == {"vm_id": "m-1", "command": in_workdir("/home/boxd", "true")}
        assert api.deadlines[-1] == pytest.approx(7, abs=1)

    async def test_empty_argv_returns_failure(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        assert await sandbox.exec([]) == ExecResult(output="", exit_code=2)
        assert api.creates == []

    async def test_invalid_env_name_rejected_before_creation(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        with pytest.raises(ValueError, match="environment variable name"):
            await sandbox.exec(["env"], env={"A; B": "x"})
        assert api.creates == []

    @pytest.mark.parametrize("exit_code", [127, 126, 137, 3], ids=["not-found", "permission", "sigkill", "failure"])
    async def test_shell_exit_codes_pass_through(self, sandbox: BoxdSandbox, api: BoxdApi, exit_code: int) -> None:
        async with sandbox:
            api.results = [Output(stderr=b"error\n", exit_code=exit_code)]
            assert await sandbox.exec(["sh"]) == ExecResult(output="error", exit_code=exit_code)

    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            (Output(b"a\xff"), ExecResult(output="a�", exit_code=0)),
            (Output(), ExecResult(output="", exit_code=0)),
            (Output(exit_code=-1), ExecResult(output="boxd execution ended without an exit status", exit_code=1)),
            (
                Output(b"partial", exit_code=-1),
                ExecResult(output="partial\nboxd execution ended without an exit status", exit_code=1),
            ),
            (grpc.StatusCode.DEADLINE_EXCEEDED, ExecResult(output="boxd execution timed out after 2s", exit_code=124)),
            (grpc.StatusCode.UNAVAILABLE, ExecResult(output="boxd error: agent gone", exit_code=1)),
        ],
        ids=["invalid-utf8", "silent", "no-status", "partial", "deadline", "connection-error"],
    )
    async def test_sdk_results(
        self, sandbox: BoxdSandbox, api: BoxdApi, response: Output | grpc.StatusCode, expected: ExecResult
    ) -> None:
        async with sandbox:
            api.results = [response]
            assert await sandbox.exec(["sleep", "10"], timeout=2) == expected


@pytest.mark.asyncio
class TestFileIO:
    async def test_write_and_remove_under_workdir(self, client: AsyncBoxd, api: BoxdApi) -> None:
        path = PurePosixPath("sub/hello world.txt")
        content = b"world\x00\xff"
        async with BoxdSandbox(client=client, api_key="test", create_options={}, workdir="/srv") as sandbox:
            await sandbox.put_file(path, content)
            await sandbox.remove_file(path)

        assert api.writes == [
            {
                "vm_id": "m-1",
                "path": b64encode(b"/srv/sub/hello world.txt").decode(),
                "data": b64encode(content).decode(),
                "expected_size": str(len(content)),
            }
        ]
        assert api.commands[-1] == {"vm_id": "m-1", "command": in_workdir("/srv", "rm -f '/srv/sub/hello world.txt'")}

    async def test_absolute_paths_rejected(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        with pytest.raises(ValueError, match="Absolute"):
            await sandbox.put_file(PurePosixPath("/etc/passwd"), b"x")
        with pytest.raises(ValueError, match="Absolute"):
            await sandbox.remove_file(PurePosixPath("/etc/passwd"))
        assert api.creates == []


@pytest.mark.asyncio
class TestLifecycle:
    async def test_close_releases_client_after_authentication_failure(self, api: BoxdApi) -> None:
        client = TrackedBoxd(api_key="wrong", base_url=api.url, region="fra", max_retries=0)
        async with client:
            async with aclosing(BoxdSandbox(client=client, api_key="wrong", create_options={})) as sandbox:
                with pytest.raises(AuthenticationError, match="API key not recognized"):
                    await sandbox.exec(["ls"])
            assert sandbox.closed and sandbox.machine_id is None
            assert client.closes == 1
        assert api.credentials == ["Bearer wrong"]
        assert api.deletes == []
        assert api.commands == []

    async def test_scope_creates_prepares_workdir_and_deletes_on_exit(self, client: TrackedBoxd, api: BoxdApi) -> None:
        sandbox = BoxdSandbox(
            client=client, api_key="test", create_options={"name": "n", "isolated": True}, workdir="/home/boxd/w"
        )
        assert sandbox.machine_id is None
        async with sandbox:
            assert sandbox.machine_id == "m-1"
        await sandbox.aclose()

        assert api.creates == [{"name": "n", "isolated": True, "restart_policy": "always"}]
        assert api.reads == ["m-1"]
        assert api.commands == [
            {"vm_id": "m-1", "command": "true"},
            {"vm_id": "m-1", "command": "mkdir -p /home/boxd/w"},
        ]
        assert api.deadlines[-1] == pytest.approx(60, abs=1)
        assert api.deletes == ["m-1"]
        assert sandbox.closed and sandbox.machine_id is None
        assert client.closes == 1

    async def test_machine_is_created_once_across_calls(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        api.create_gate = Gate()
        async with asyncio.TaskGroup() as group:
            first = group.create_task(sandbox.exec(["true"]))
            await api.create_gate.wait_until_running()
            second = group.create_task(sandbox.exec(["ls"]))
            group.create_task(sandbox.put_file(PurePosixPath("f"), b""))
            api.create_gate.release()

        assert first.result() == second.result() == ExecResult(output="", exit_code=0)
        assert len(api.creates) == 1
        assert api.writes == [{"vm_id": "m-1", "path": b64encode(b"/home/boxd/f").decode(), "expected_size": "0"}]

    async def test_use_after_close_raises(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        await sandbox.aclose()
        await assert_exec_rejected(sandbox)
        assert api.creates == []

    async def test_failed_close_is_not_raised_and_stays_retryable(
        self, sandbox: BoxdSandbox, api: BoxdApi, client: TrackedBoxd
    ) -> None:
        api.delete_errors = [grpc.StatusCode.UNAVAILABLE]
        async with sandbox:
            assert sandbox.machine_id == "m-1"

        assert sandbox.closed and sandbox.machine_id == "m-1"
        assert api.deletes == ["m-1"]
        assert client.closes == 0
        await sandbox.aclose()
        assert client.closes == 1
        assert api.deletes == ["m-1", "m-1"]
        assert sandbox.machine_id is None

    async def test_machine_already_gone_counts_as_deleted(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        api.delete_errors = [grpc.StatusCode.NOT_FOUND]
        async with sandbox:
            assert sandbox.machine_id == "m-1"
        await sandbox.aclose()
        assert api.deletes == ["m-1"]
        assert sandbox.machine_id is None

    async def test_readiness_timeout_deletes_created_machine(self, client: AsyncBoxd, api: BoxdApi) -> None:
        api.status = "starting"
        sandbox = BoxdSandbox(client=client, api_key="test", create_options={}, timeout=0.01)
        async with aclosing(sandbox):
            with pytest.raises(TimeoutError, match="did not reach 'running' within 0.01s"):
                await sandbox.exec(["ls"])
            assert sandbox.machine_id is None
            assert api.commands == []
            assert api.deletes == ["m-1"]

    async def test_workdir_failure_deletes_created_machine(self, client: AsyncBoxd, api: BoxdApi) -> None:
        api.results = [Output(stderr=b"Permission denied", exit_code=1)]
        sandbox = BoxdSandbox(client=client, api_key="test", create_options={}, workdir="/root/x")
        async with aclosing(sandbox):
            with pytest.raises(RuntimeError, match="Could not create workdir /root/x.*Permission denied"):
                await sandbox.exec(["ls"])
            assert api.deletes == ["m-1"]

    async def test_cancellation_deletes_created_machine(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        api.ready_gate = Gate()
        async with asyncio.TaskGroup() as group:
            task = group.create_task(sandbox.exec(["true"]))
            await api.ready_gate.wait_until_running()
            task.cancel()
        assert task.cancelled()
        assert api.deletes == ["m-1"]
        assert sandbox.machine_id is None

    async def test_failed_cleanup_keeps_the_machine_for_aclose(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        api.status = "failed"
        api.delete_errors = [grpc.StatusCode.UNAVAILABLE]
        with pytest.raises(BoxdError, match="terminal state 'failed'"):
            await sandbox.exec(["true"])
        assert sandbox.machine_id == "m-1"
        await sandbox.aclose()
        assert api.deletes == ["m-1", "m-1"]
        assert sandbox.machine_id is None

    async def test_no_new_machine_while_a_failed_one_is_still_alive(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        api.status = "failed"
        api.delete_errors = [grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.UNAVAILABLE]
        with pytest.raises(BoxdError, match="terminal state 'failed'"):
            await sandbox.exec(["true"])
        with pytest.raises(RuntimeError, match="could not be deleted"):
            await sandbox.exec(["true"])
        assert len(api.creates) == 1
        assert api.deletes == ["m-1", "m-1"]

        api.status = "running"
        assert await sandbox.exec(["true"]) == ExecResult(output="", exit_code=0)
        assert sandbox.machine_id == "m-2"
        await sandbox.aclose()
        assert len(api.creates) == 2
        assert api.deletes == ["m-1", "m-1", "m-1", "m-2"]

    async def test_close_waits_for_creation_and_rejects_waiters(self, sandbox: BoxdSandbox, api: BoxdApi) -> None:
        api.create_gate = Gate()
        async with AsyncExitStack() as stack, asyncio.TaskGroup() as group:
            group.create_task(stack.enter_async_context(sandbox))
            await api.create_gate.wait_until_running()
            group.create_task(assert_exec_rejected(sandbox))
            closing = group.create_task(sandbox.aclose())
            await asyncio.sleep(0)  # Let both calls contend while creation is paused.
            assert sandbox.closed and not closing.done()
            api.create_gate.release()

        assert api.deletes == ["m-1"]
        assert sandbox.machine_id is None
