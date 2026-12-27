# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import asdict
from pathlib import PurePosixPath

import pytest

pytest.importorskip("aiohttp")

import pytest_asyncio
from dirty_equals import IsStr
from e2b import InvalidArgumentException
from freezegun import freeze_time
from freezegun.api import FrozenDateTimeFactory

from ag2.extensions.e2b.sandbox import E2BSandbox
from ag2.tools.code import CodeRunResult
from ag2.tools.sandbox import CodeAdapter, ExecResult
from test.extensions._helpers import lazy_modules, run_module

from ._helpers import E2BApi, command_error, command_output, error, process
from ._helpers import api as api


@pytest_asyncio.fixture
async def sandbox(api: E2BApi) -> AsyncGenerator[E2BSandbox]:
    # Leave creation lazy for first-use and cancellation tests.
    instance = E2BSandbox(create_options=api.sandbox_options)
    try:
        yield instance
    finally:
        await instance.aclose()


@pytest.mark.asyncio
class TestExec:
    async def test_maps_arguments_environment_workdir_timeouts_and_output(self, api: E2BApi) -> None:
        api.replies["/process.Process/Start"] = [
            command_output(b"  out\n", b"err\n"),
            command_output(b"partial\n", b"boom\n", 3),
        ]
        async with E2BSandbox(timeout=7, workdir="/srv", create_options=api.sandbox_options) as instance:
            result = await instance.exec(["python", "-c", "print('a b')"], env={"FOO": "bar"}, timeout=12)
            failure = await instance.exec(["sh"])

        assert result == ExecResult("out\nerr", 0)
        assert failure == ExecResult("partial\nboom", 3)
        assert api.commands == [
            process("python -c 'print('\"'\"'a b'\"'\"')'", cwd="/srv", env={"FOO": "bar"}),
            process("sh", cwd="/srv"),
        ]
        assert api.deadlines == [12000, 7000]
        assert api.refreshes == []

    async def test_empty_argv_does_not_create_a_sandbox(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        assert await sandbox.exec([]) == ExecResult("", 2)
        assert api.creates == []

    async def test_command_deadline_expires_during_execution(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        gate = api.pause_next("/process.Process/Start")
        try:
            result = await asyncio.wait_for(sandbox.exec(["sleep", "10"], timeout=0.2), timeout=5)
        finally:
            gate.release()
        assert gate.entered
        assert result == ExecResult("E2B execution timed out after 0.2s", 124)
        assert api.health_checks == ["sbx-1"]
        assert await sandbox.exec(["true"]) == ExecResult("ok", 0)
        assert len(api.creates) == 1

    async def test_unverifiable_state_is_not_reported_as_gone(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        api.replies["/process.Process/Start"] = [command_error("deadline_exceeded", "timeout")]
        api.replies["/health"] = [error(500, "network blip")]
        assert await sandbox.exec(["sleep", "99"], timeout=5) == ExecResult(
            "E2B execution timed out after 5s, and the sandbox state could not be checked: 500: network blip", 1
        )
        assert api.health_checks == ["sbx-1"]

    async def test_expired_sandbox_is_not_a_command_timeout(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        api.replies["/process.Process/Start"] = [command_error("unavailable", "The sandbox was not found")]
        api.replies["/health"] = [error(502, "The sandbox was not found")]
        result = await sandbox.exec(["ls"])
        assert asdict(result) == {
            "output": IsStr(regex=r"E2B sandbox is no longer available .*: The sandbox was not found: .*"),
            "exit_code": 1,
        }
        assert api.health_checks == ["sbx-1"]

    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            ("not_found", "E2B sandbox is no longer available (it expired, was paused, or was killed): missing"),
            ("invalid_argument", "E2B error: missing"),
        ],
    )
    async def test_rpc_errors(self, sandbox: E2BSandbox, api: E2BApi, code: str, expected: str) -> None:
        api.replies["/process.Process/Start"] = [command_error(code, "missing")]
        assert await sandbox.exec(["ls"]) == ExecResult(expected, 1)
        assert api.health_checks == []


@pytest.mark.asyncio
class TestKeepAlive:
    async def test_refreshes_once_when_half_the_lifetime_has_passed(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        # Advance the public clock, leaving the loop's transport deadlines alone.
        with freeze_time(real_asyncio=True, ignore=lazy_modules()) as clock:
            assert isinstance(clock, FrozenDateTimeFactory)
            assert await sandbox.exec(["true"]) == ExecResult("ok", 0)
            clock.tick(149)
            assert await sandbox.exec(["true"]) == ExecResult("ok", 0)
            assert api.refreshes == []
            clock.tick(2)
            assert await sandbox.exec(["true"]) == ExecResult("ok", 0)
            assert await sandbox.exec(["true"]) == ExecResult("ok", 0)
        assert api.refreshes == [("sbx-1", {"timeout": 300})]

    async def test_cancelled_refresh_is_retried_before_execution(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        gate = api.pause_next("/sandboxes/sbx-1/timeout")
        task = asyncio.create_task(sandbox.exec(["first"], timeout=600))
        await gate.wait_until_running()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        gate.release()
        assert await sandbox.exec(["second"], timeout=400) == ExecResult("ok", 0)
        assert api.refreshes == [("sbx-1", {"timeout": 630}), ("sbx-1", {"timeout": 430})]
        assert api.commands == [process("second")]

    async def test_concurrent_commands_keep_the_longest_deadline(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        gate = api.pause_next("/sandboxes/sbx-1/timeout")
        long_run = asyncio.create_task(sandbox.exec(["make"], timeout=600.1))
        await gate.wait_until_running()
        shorter_run = asyncio.create_task(sandbox.exec(["test"], timeout=400))
        await asyncio.sleep(0)  # Contend for the same refresh.
        gate.release()
        long_result, shorter_result = await asyncio.gather(long_run, shorter_run)
        assert long_result == shorter_result == ExecResult("ok", 0)
        assert api.refreshes == [("sbx-1", {"timeout": 631})]
        assert sorted(api.deadlines) == [400000, 600100]

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (
                404,
                "E2B sandbox is no longer available (it expired, was paused, or was killed): Sandbox sbx-1 not found",
            ),
            (504, "E2B could not extend the sandbox lifetime: 504: Request timed out"),
        ],
    )
    async def test_failed_refresh_does_not_run_or_recreate(
        self, sandbox: E2BSandbox, api: E2BApi, status: int, expected: str
    ) -> None:
        api.replies["/sandboxes/sbx-1/timeout"] = [error(status, "Request timed out") for _ in range(2)]
        for _ in range(2):
            assert await sandbox.exec(["make"], timeout=600) == ExecResult(expected, 1)
        assert api.commands == []
        assert api.refreshes == [("sbx-1", {"timeout": 630})] * 2
        assert len(api.creates) == 1


@pytest.mark.asyncio
class TestFileIO:
    async def test_put_and_remove_binary_file_relative_to_workdir(self, api: E2BApi) -> None:
        path = PurePosixPath("sub/hello world.bin")
        content = b"\x00\xff\r\n"
        async with E2BSandbox(workdir="/srv", create_options=api.sandbox_options) as instance:
            await instance.put_file(path, content)
            await instance.remove_file(path)
        assert api.uploads == [("/srv/sub/hello world.bin", content)]
        assert api.removals == [{"path": "/srv/sub/hello world.bin"}]

    async def test_absolute_paths_rejected_before_creation(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        with pytest.raises(ValueError, match="Absolute paths are not allowed in put_file"):
            await sandbox.put_file(PurePosixPath("/etc/passwd"), b"x")
        with pytest.raises(ValueError, match="Absolute paths are not allowed in remove_file"):
            await sandbox.remove_file(PurePosixPath("/etc/passwd"))
        assert api.creates == []

    async def test_upload_and_remove_errors_propagate(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        api.replies["/files"] = [error(400, "bad file")]
        api.replies["/filesystem.Filesystem/Remove"] = [error(400, "read-only", code="invalid_argument")]
        path = PurePosixPath("file.bin")
        with pytest.raises(InvalidArgumentException, match="bad file"):
            await sandbox.put_file(path, b"x")
        with pytest.raises(InvalidArgumentException, match="read-only"):
            await sandbox.remove_file(path)
        assert api.uploads == [("/home/user/file.bin", b"x")]
        assert api.removals == [{"path": "/home/user/file.bin"}]

    async def test_cancelled_upload_does_not_run_script(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        gate = api.pause_next("/files")
        adapter = CodeAdapter(sandbox, languages=("javascript",))
        uploading = asyncio.create_task(adapter.run("console.log(42)", "javascript"))
        await gate.wait_until_running()
        uploading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await uploading
        gate.release()
        assert api.commands == []
        await sandbox.put_file(PurePosixPath("retry.js"), b"ok")
        assert api.uploads[-1] == ("/home/user/retry.js", b"ok")
        assert len(api.creates) == 1

    @pytest.mark.parametrize(("exit_code", "already_removed"), [(0, False), (3, False), (0, True)])
    async def test_code_adapter_attempts_cleanup_without_masking_result(
        self, sandbox: E2BSandbox, api: E2BApi, exit_code: int, already_removed: bool
    ) -> None:
        api.replies["/process.Process/Start"] = [command_output(b"js\n", exit_code=exit_code)]
        if already_removed:
            api.replies["/filesystem.Filesystem/Remove"] = [error(404, "missing", code="not_found")]
        code = "console.log('js')"
        result = await CodeAdapter(sandbox, languages=("javascript",)).run(code, "javascript")
        assert result == CodeRunResult("js", exit_code)
        [(path, content)] = api.uploads
        assert path == IsStr(regex=r"/home/user/ag2_[0-9a-f]+\.js")
        assert content == code.encode()
        assert api.commands == [process(f"node {path}")]
        assert api.removals == [{"path": path}]

    async def test_cancelled_execution_still_removes_script(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        gate = api.pause_next("/process.Process/Start")
        adapter = CodeAdapter(sandbox, languages=("javascript",))
        running = asyncio.create_task(adapter.run("console.log(42)", "javascript"))
        await gate.wait_until_running()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        gate.release()
        [(path, content)] = api.uploads
        assert content == b"console.log(42)"
        assert api.removals == [{"path": path}]
        assert api.health_checks == []
        assert await sandbox.exec(["true"]) == ExecResult("ok", 0)
        assert len(api.creates) == 1


@pytest.mark.asyncio
class TestLifecycle:
    async def test_context_manager_forwards_options_and_kills_once(self, api: E2BApi) -> None:
        async with E2BSandbox(
            template="code-interpreter-v1",
            env_vars={"A": "1"},
            sandbox_timeout=120,
            workdir="/workspace",
            create_options={**api.sandbox_options, "metadata": {"app": "ag2"}},
        ) as instance:
            assert instance.sandbox_id == "sbx-1" and not instance.closed
            assert api.deletes == []
        await instance.aclose()
        assert instance.closed and instance.sandbox_id is None
        assert api.creates == [
            (
                "dummy",
                {
                    "templateID": "code-interpreter-v1",
                    "timeout": 120,
                    "metadata": {"app": "ag2"},
                    "envVars": {"A": "1"},
                },
            )
        ]
        assert api.directories == [{"path": "/workspace"}]
        assert api.deletes == [("dummy", "sbx-1")]
        with pytest.raises(RuntimeError, match="closed"):
            await instance.exec(["ls"])

    async def test_setup_failure_kills_new_sandbox(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        api.replies["/filesystem.Filesystem/MakeDir"] = [error(400, "read-only", code="invalid_argument")]
        with pytest.raises(InvalidArgumentException, match="read-only"):
            await sandbox.exec(["ls"])
        assert sandbox.sandbox_id is None
        assert api.deletes == [("dummy", "sbx-1")]
        assert api.commands == []

    @pytest.mark.parametrize("setup_fails", [True, False])
    async def test_failed_kill_keeps_handle_for_retry(
        self, sandbox: E2BSandbox, api: E2BApi, setup_fails: bool
    ) -> None:
        api.replies["/sandboxes/sbx-1"] = [error(500, "server unreachable"), error(404, "already gone")]
        if setup_fails:
            api.replies["/filesystem.Filesystem/MakeDir"] = [error(400, "read-only", code="invalid_argument")]
            with pytest.raises(InvalidArgumentException, match="read-only"):
                await sandbox.exec(["ls"])
        else:
            async with sandbox:
                assert not sandbox.closed
            assert sandbox.closed
        assert sandbox.sandbox_id == "sbx-1"
        await sandbox.aclose()
        assert sandbox.sandbox_id is None
        assert api.deletes == [("dummy", "sbx-1")] * 2

    async def test_sync_exit_fallback_only_deletes_outstanding_sandboxes(self, api: E2BApi) -> None:
        api.replies["/filesystem.Filesystem/MakeDir"] = [error(400, "read-only", code="invalid_argument")]
        api.replies["/sandboxes/sbx-3"] = [error(500, "retry at exit")]
        api.replies["/sandboxes/sbx-4"] = [error(500, "unreachable at exit")]
        await asyncio.to_thread(
            run_module,
            "test.extensions.e2b._exit",
            api.url,
            env={
                "E2B_API_KEY": "dummy",
                "E2B_API_URL": f"{api.url}/unexpected-default",
                "E2B_SANDBOX_URL": f"{api.url}/unexpected-default",
            },
        )
        assert api.deletes == [
            ("failed-setup", "sbx-1"),
            ("dummy", "sbx-2"),
            ("retry", "sbx-3"),
            ("unclosed", "sbx-4"),
            ("retry", "sbx-3"),
        ]


@pytest.mark.asyncio
class TestConcurrency:
    async def test_concurrent_commands_share_one_creation(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        gate = api.pause_next("/v2/sandboxes")
        tasks = [asyncio.create_task(sandbox.exec(["true"])) for _ in range(5)]
        await gate.wait_until_running()
        gate.release()
        results = await asyncio.gather(*tasks)
        assert results == [ExecResult("ok", 0)] * 5
        assert api.commands == [process("true")] * 5
        assert len(api.creates) == 1
        assert api.directories == [{"path": "/home/user"}]

    async def test_concurrent_first_use_waits_for_the_workdir(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        gate = api.pause_next("/filesystem.Filesystem/MakeDir")
        first = asyncio.create_task(sandbox.put_file(PurePosixPath("a.txt"), b"a"))
        await gate.wait_until_running()
        second = asyncio.create_task(sandbox.put_file(PurePosixPath("b.txt"), b"b"))
        await asyncio.sleep(0)
        assert api.uploads == []
        gate.release()
        await asyncio.gather(first, second)
        assert sorted(api.uploads) == [("/home/user/a.txt", b"a"), ("/home/user/b.txt", b"b")]
        assert len(api.creates) == 1
        assert api.directories == [{"path": "/home/user"}]

    async def test_cancelling_setup_reclaims_handle_and_allows_retry(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        gate = api.pause_next("/filesystem.Filesystem/MakeDir")
        creating = asyncio.create_task(sandbox.exec(["first"]))
        await gate.wait_until_running()
        creating.cancel()
        with pytest.raises(asyncio.CancelledError):
            await creating
        gate.release()
        assert sandbox.sandbox_id is None
        assert api.deletes == [("dummy", "sbx-1")]
        assert await sandbox.exec(["second"]) == ExecResult("ok", 0)
        assert sandbox.sandbox_id == "sbx-2"
        assert api.commands == [process("second")]

    async def test_close_during_creation_rejects_creator_and_waiter(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        gate = api.pause_next("/v2/sandboxes")
        creating = asyncio.create_task(sandbox.exec(["first"]))
        await gate.wait_until_running()
        waiting = asyncio.create_task(sandbox.exec(["second"]))
        closing = asyncio.create_task(sandbox.aclose())
        await asyncio.sleep(0)
        assert sandbox.closed and not closing.done()
        gate.release()
        await closing
        assert api.deletes == [("dummy", "sbx-1")]
        for task in (creating, waiting):
            with pytest.raises(RuntimeError, match="closed"):
                await task
        assert sandbox.sandbox_id is None
        assert api.commands == []
        assert len(api.creates) == 1

    async def test_late_cleanup_of_failed_setup_keeps_replacement(self, sandbox: E2BSandbox, api: E2BApi) -> None:
        api.replies["/filesystem.Filesystem/MakeDir"] = [error(400, "read-only", code="invalid_argument")]
        gate = api.pause_next("/sandboxes/sbx-1")
        first = asyncio.create_task(sandbox.exec(["first"]))
        await gate.wait_until_running()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await sandbox.exec(["second"]) == ExecResult("ok", 0)
        assert sandbox.sandbox_id == "sbx-2"
        assert gate.running == 1 and not gate.cancelled
        gate.release()
        await asyncio.wait_for(api.delayed_delete_replied.wait(), timeout=5)
        assert await sandbox.exec(["third"]) == ExecResult("ok", 0)
        assert sandbox.sandbox_id == "sbx-2"
        await sandbox.aclose()
        assert api.deletes == [("dummy", "sbx-1"), ("dummy", "sbx-1"), ("dummy", "sbx-2")]
        assert api.commands == [process("second"), process("third")]
