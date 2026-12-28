# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
import tarfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from pathlib import PurePosixPath

import pytest
from dirty_equals import IsPartialDict
from docker.errors import APIError

from ag2.extensions.docker.sandbox import DockerSandbox
from ag2.testing import Gate
from ag2.tools.sandbox import ExecResult
from test.extensions.docker._engine import Engine


@pytest.mark.asyncio
class TestExec:
    async def test_lazy_creation_reuse_and_exec_options(self, engine: Engine) -> None:
        async with aclosing(DockerSandbox()) as sandbox:
            assert await sandbox.exec([]) == ExecResult("", 2)
            assert engine.creates == []
            engine.stdout = b"42\n"
            assert await sandbox.exec(["python", "-c", "print(40+2)"]) == ExecResult("42", 0)
            engine.stdout = b" hello world\n"
            engine.stderr = b"warning: \xff\n"
            engine.exit_code = 7
            result = await sandbox.exec(["sh", "-c", "echo $MSG"], env={"MSG": "hello world"})
            assert result == ExecResult("hello world\nwarning: �", 7)

        assert engine.creates == [
            IsPartialDict({
                "Image": "python:3.12-slim",
                "WorkingDir": "/workspace",
                "HostConfig": IsPartialDict({"NetworkMode": "none", "Memory": 512 * 1024**2, "AutoRemove": True}),
            })
        ]
        common = {"Container": "c1", "AttachStdout": True, "AttachStderr": True, "WorkingDir": "/workspace"}
        assert engine.commands == [
            IsPartialDict({**common, "Cmd": ["python", "-c", "print(40+2)"]}),
            IsPartialDict({**common, "Cmd": ["sh", "-c", "echo $MSG"], "Env": ["MSG=hello world"]}),
        ]
        assert engine.stops == [("c1", "1")]
        assert engine.removes == []

    async def test_api_error_becomes_failed_command(self, engine: Engine) -> None:
        engine.errors["/containers/c1/exec"] = 409
        async with DockerSandbox() as sandbox:
            result = await sandbox.exec(["ls"])
        assert result == ExecResult(
            f"Docker API error: 409 Client Error for http://127.0.0.1:{engine.port}/v1.45/containers/c1/exec: "
            'Conflict ("operation failed")',
            1,
        )
        assert engine.stops == [("c1", "1")]

    @pytest.mark.parametrize(
        ("timeout", "auto_remove", "cleanup_error"),
        [(None, True, False), (0.25, False, False), (0.25, False, True)],
        ids=["default", "override", "cleanup-failure"],
    )
    async def test_timeout_discards_container_and_next_exec_restarts(
        self, engine: Engine, timeout: float | None, auto_remove: bool, cleanup_error: bool
    ) -> None:
        if cleanup_error:
            engine.errors = {"/containers/c1/stop": 500, "/containers/c1": 500}
        gate = engine.exec_gate = Gate()
        async with DockerSandbox(timeout=1, auto_remove=auto_remove) as sandbox:
            result = await sandbox.exec(["sleep", "60"], timeout=timeout)
            assert gate.entered
            assert result == ExecResult(f"Execution timed out after {timeout or 1}s", 124)
            assert engine.stops == [("c1", "1")]
            assert engine.removes == ([] if auto_remove else [("c1", "True")])
            engine.exec_gate = None
            engine.stdout = b"ready"
            assert await sandbox.exec(["echo", "ready"]) == ExecResult("ready", 0)
        assert engine.starts == ["c1", "c2"]
        assert engine.commands == [
            IsPartialDict({"Container": "c1", "Cmd": ["sleep", "60"]}),
            IsPartialDict({"Container": "c2", "Cmd": ["echo", "ready"]}),
        ]
        assert engine.stops == [("c1", "1"), ("c2", "1")]
        assert engine.removes == ([] if auto_remove else [("c1", "True"), ("c2", "True")])

    async def test_cancellation_propagates_and_context_exit_cleans_up(self, engine: Engine) -> None:
        gate = engine.exec_gate = Gate()
        async with DockerSandbox() as sandbox, asyncio.TaskGroup() as group:
            task = group.create_task(sandbox.exec(["sleep", "60"]))
            await gate.wait_until_running()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert sandbox.closed
        assert engine.stops == [("c1", "1")]

    async def test_cancellation_discards_container_and_next_exec_restarts(self, engine: Engine) -> None:
        gate = engine.exec_gate = Gate()
        async with DockerSandbox() as sandbox:
            task = asyncio.create_task(sandbox.exec(["sleep", "60"]))
            await gate.wait_until_running()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert engine.stops == [("c1", "1")]
            engine.exec_gate = None
            engine.stdout = b"ready"
            assert await sandbox.exec(["echo", "ready"]) == ExecResult("ready", 0)
        assert engine.starts == ["c1", "c2"]
        assert engine.stops == [("c1", "1"), ("c2", "1")]

    async def test_outer_timeout_stops_container(self, engine: Engine) -> None:
        gate = engine.exec_gate = Gate()
        async with DockerSandbox() as sandbox:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.25):
                    await sandbox.exec(["sleep", "60"])
            assert gate.entered
            assert engine.stops == [("c1", "1")]

    async def test_restart_finishes_when_cancelled_again(self, engine: Engine) -> None:
        running = engine.exec_gate = Gate()
        stopping = engine.stop_gate = Gate()
        async with DockerSandbox() as sandbox:
            task = asyncio.create_task(sandbox.exec(["sleep", "60"]))
            await running.wait_until_running()
            task.cancel()
            await stopping.wait_until_running()
            task.cancel()
            await asyncio.sleep(0.05)
            assert not task.done()
            stopping.release()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert engine.stops == [("c1", "1")]

    @pytest.mark.parametrize("outer", [True, False], ids=["outer-timeout", "own-timeout"])
    async def test_timeout_is_not_held_by_running_execs(self, engine: Engine, outer: bool) -> None:
        # Every running exec holds a worker of the default executor until its command ends.
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=3))
        gate = engine.exec_gate = Gate()
        async with DockerSandbox() as sandbox, asyncio.timeout(10):
            others = [asyncio.create_task(sandbox.exec(["sleep", "60"])) for _ in range(2)]
            await gate.wait_until_running(2)
            if outer:
                with pytest.raises(TimeoutError):
                    async with asyncio.timeout(0.25):
                        await sandbox.exec(["sleep", "60"])
            else:
                result = await sandbox.exec(["sleep", "60"], timeout=0.25)
                assert result == ExecResult("Execution timed out after 0.25s", 124)
            assert gate.peak == 3
            assert engine.stops == [("c1", "1")]
            await asyncio.gather(*others)


@pytest.mark.asyncio
class TestLifecycle:
    async def test_context_starts_container_and_close_is_idempotent(self, engine: Engine) -> None:
        engine.disconnected = asyncio.Event()
        async with DockerSandbox() as sandbox:
            assert engine.starts == ["c1"]
            assert not sandbox.closed
        # Observe the SDK releasing its idle HTTP connection, not just stopping the container.
        await asyncio.wait_for(engine.disconnected.wait(), timeout=5)
        await sandbox.aclose()
        assert sandbox.closed
        with pytest.raises(RuntimeError, match="closed"):
            await sandbox.exec(["true"])
        assert engine.stops == [("c1", "1")]
        assert engine.removes == []

    async def test_close_without_use_does_not_create_container(self, engine: Engine) -> None:
        sandbox = DockerSandbox()
        await sandbox.aclose()
        assert sandbox.closed
        assert engine.creates == []

    @pytest.mark.parametrize("status", [404, 500])
    async def test_cleanup_is_best_effort(self, engine: Engine, status: int) -> None:
        engine.errors = {"/containers/c1/stop": status, "/containers/c1": status}
        with pytest.raises(ValueError, match="original error"):
            async with DockerSandbox(auto_remove=False) as sandbox:
                raise ValueError("original error")
        assert sandbox.closed
        assert engine.stops == [("c1", "1")]
        assert engine.removes == [("c1", "True")]


@pytest.mark.asyncio
class TestFileIO:
    async def test_put_archive_and_remove_relative_to_workdir(self, engine: Engine) -> None:
        path = PurePosixPath("sub dir/hello world.txt")
        content = b"world\x00\xff"
        async with aclosing(DockerSandbox(workdir="/sandbox")) as sandbox:
            await sandbox.put_file(path, content)
            await sandbox.remove_file(path)

        [(container, destination, archive)] = engine.uploads
        assert (container, destination) == ("c1", "/sandbox/sub dir")
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            assert tar.getnames() == ["hello world.txt"]
            member = tar.extractfile("hello world.txt")
            assert member is not None and member.read() == content
        assert engine.commands == [IsPartialDict({"Cmd": ["rm", "-f", "/sandbox/sub dir/hello world.txt"]})]

    async def test_absolute_paths_are_rejected_before_start(self, engine: Engine) -> None:
        async with aclosing(DockerSandbox()) as sandbox:
            with pytest.raises(ValueError, match="Absolute"):
                await sandbox.put_file(PurePosixPath("/absolute.txt"), b"x")
            with pytest.raises(ValueError, match="Absolute"):
                await sandbox.remove_file(PurePosixPath("/absolute.txt"))
        assert engine.creates == []

    async def test_upload_error_propagates(self, engine: Engine) -> None:
        engine.errors["/containers/c1/archive"] = 403
        with pytest.raises(APIError, match="operation failed"):
            async with DockerSandbox() as sandbox:
                await sandbox.put_file(PurePosixPath("hello.txt"), b"x")
        assert engine.stops == [("c1", "1")]
