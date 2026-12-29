# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
from collections.abc import AsyncGenerator
from copy import deepcopy
from pathlib import PurePosixPath

import pytest
import pytest_asyncio

from test.extensions.daytona import sdk_env

if not sdk_env().items() <= os.environ.items():
    raise RuntimeError("Run Daytona cases via test_daytona_sdk.py")
pytest.importorskip("daytona")

from daytona import AsyncDaytona, CreateSandboxFromSnapshotParams, DaytonaConfig, DaytonaError

from ag2 import Variable
from ag2.extensions.daytona.sandbox import DaytonaSandbox
from ag2.testing import Gate
from ag2.tools.sandbox import ExecResult
from test.extensions.daytona._helpers import DaytonaApi
from test.extensions.daytona._helpers import api as api


@pytest_asyncio.fixture
async def client(api: DaytonaApi) -> AsyncGenerator[AsyncDaytona]:
    client = AsyncDaytona(DaytonaConfig(api_key="test", api_url=api.url, target="local"))
    async with client:
        yield client


@pytest_asyncio.fixture
async def sandbox(client: AsyncDaytona) -> AsyncGenerator[DaytonaSandbox]:
    sandbox = DaytonaSandbox(client=client, params=CreateSandboxFromSnapshotParams(), workdir="/srv", timeout=17)
    try:
        yield sandbox
    finally:
        await sandbox.aclose()


class TestConstruction:
    def test_invalid_timeout_rejected(self, client: AsyncDaytona) -> None:
        with pytest.raises(ValueError, match="timeout"):
            DaytonaSandbox(client=client, params=CreateSandboxFromSnapshotParams(), timeout=0)

    def test_variable_rejected(self, client: AsyncDaytona) -> None:
        with pytest.raises(TypeError, match="params must be a concrete value; got Variable"):
            DaytonaSandbox(client=client, params=Variable("params"))

    def test_remote_workdir(self, sandbox: DaytonaSandbox) -> None:
        assert sandbox.workdir == PurePosixPath("/srv")
        assert sandbox.host_workdir is None


@pytest.mark.asyncio
class TestExec:
    async def test_empty_argv_fails_without_creating_a_sandbox(self, sandbox: DaytonaSandbox, api: DaytonaApi) -> None:
        assert await sandbox.exec([]) == ExecResult(output="", exit_code=2)
        assert api.creates == api.commands == []

    async def test_quotes_argv_and_preserves_output_and_status(self, sandbox: DaytonaSandbox, api: DaytonaApi) -> None:
        api.result = "42"
        assert await sandbox.exec(["python", "-c", "print(40+2)"]) == ExecResult(output="42", exit_code=0)

        api.result, api.exit_code = "starting\nmissing input", 7
        assert await sandbox.exec(["run", "an input; $x"], timeout=3) == ExecResult(
            output="starting\nmissing input", exit_code=7
        )
        assert api.commands == [
            {"command": "python -c 'print(40+2)'", "timeout": 17},
            {"command": "run 'an input; $x'", "timeout": 3},
        ]

    @pytest.mark.parametrize(
        ("status", "prefix", "exit_code"),
        [(408, "Execution timed out", 124), (429, "Daytona rate limit exceeded", 1), (403, "Daytona error", 1)],
    )
    async def test_sdk_errors_become_failed_results(
        self, sandbox: DaytonaSandbox, api: DaytonaApi, status: int, prefix: str, exit_code: int
    ) -> None:
        api.exec_status = status
        assert await sandbox.exec(["ls"]) == ExecResult(
            output=f"{prefix}: Failed to execute command: command failed", exit_code=exit_code
        )
        assert api.commands == [{"command": "ls", "timeout": 17}]

    async def test_cancelled_command_does_not_close_the_sandbox(self, sandbox: DaytonaSandbox, api: DaytonaApi) -> None:
        api.exec_gate = Gate()
        async with asyncio.TaskGroup() as group:
            command = group.create_task(sandbox.exec(["slow"]))
            await api.exec_gate.wait_until_running()
            command.cancel()
        assert command.cancelled()
        api.exec_gate.release()
        assert await sandbox.exec(["retry"]) == ExecResult(output="ok", exit_code=0)
        assert len(api.creates) == 1
        assert api.commands == [{"command": "slow", "timeout": 17}, {"command": "retry", "timeout": 17}]
        assert api.deletes == []


@pytest.mark.asyncio
class TestFileIO:
    async def test_upload_and_remove_under_workdir(self, sandbox: DaytonaSandbox, api: DaytonaApi) -> None:
        path = PurePosixPath("data/hello world.bin")
        await sandbox.put_file(path, b"\x00world\xff")
        await sandbox.remove_file(path)
        api.remove_status = 404
        await sandbox.remove_file(path)

        assert api.uploads == [("/srv/data/hello world.bin", b"\x00world\xff")]
        assert api.removals == [{"path": "/srv/data/hello world.bin", "recursive": "false"}] * 2
        assert len(api.creates) == 1

    async def test_remove_propagates_other_errors(self, sandbox: DaytonaSandbox, api: DaytonaApi) -> None:
        api.remove_status = 403
        with pytest.raises(DaytonaError, match="cannot remove"):
            await sandbox.remove_file(PurePosixPath("file"))

    async def test_rejects_absolute_paths_before_creation(self, sandbox: DaytonaSandbox, api: DaytonaApi) -> None:
        path = PurePosixPath("/outside")
        with pytest.raises(ValueError, match="Absolute"):
            await sandbox.put_file(path, b"x")
        with pytest.raises(ValueError, match="Absolute"):
            await sandbox.remove_file(path)
        assert api.creates == []


@pytest.mark.asyncio
class TestLifecycle:
    @pytest.mark.parametrize("delete_status", [200, 404, 403])
    async def test_context_exit_releases_the_sandbox_and_client(
        self, sandbox: DaytonaSandbox, api: DaytonaApi, delete_status: int
    ) -> None:
        api.delete_status = delete_status
        async with sandbox as opened:
            assert opened is sandbox and not sandbox.closed
            assert deepcopy(sandbox) is sandbox
            assert len(api.creates) == 1
            assert api.deletes == []

        assert sandbox.closed
        await sandbox.aclose()
        with pytest.raises(RuntimeError, match="DaytonaSandbox has been closed"):
            await sandbox.exec(["ls"])
        assert api.deletes == ["sb-1"]
        # Observe the SDK's keep-alive connection closing before fixture teardown.
        _, pending = await asyncio.wait(api.connections, timeout=3)
        assert not pending

    async def test_concurrent_first_commands_share_one_creation(self, sandbox: DaytonaSandbox, api: DaytonaApi) -> None:
        api.create_gate = Gate()
        async with asyncio.TaskGroup() as group:
            first = group.create_task(sandbox.exec(["ls"]))
            await api.create_gate.wait_until_running()
            second = group.create_task(sandbox.exec(["ls"]))
            await asyncio.sleep(0)  # Let the second command contend for the pending sandbox.
            api.create_gate.release()

        assert first.result() == second.result() == ExecResult(output="ok", exit_code=0)
        assert len(api.creates) == 1
        assert api.commands == [{"command": "ls", "timeout": 17}] * 2
        await sandbox.aclose()
        await sandbox.aclose()
        assert api.deletes == ["sb-1"]
