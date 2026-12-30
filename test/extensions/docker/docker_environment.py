# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from pathlib import Path, PurePosixPath

import pytest
from dirty_equals import IsPartialDict
from docker.errors import APIError

from ag2 import Context, Variable
from ag2.extensions.docker import DockerEnvironment
from ag2.extensions.docker.sandbox import DockerSandbox
from ag2.testing import Gate
from ag2.tools.sandbox import ExecResult
from test.extensions.docker._engine import Engine


@pytest.mark.asyncio
class TestOpen:
    async def test_resolved_container_options(self, engine: Engine, context: Context, tmp_path: Path) -> None:
        context.variables.update({"image": "python:3.11-slim", "network": "bridge", "env": {"MODE": "dev"}})
        async with (
            DockerEnvironment(
                image=Variable("image"),
                env_vars=Variable("env"),
                network_mode=Variable("network"),
                mem_limit="256m",
                cpu_quota=25000,
                user="1000:1000",
                host_path=tmp_path,
                workdir="/sandbox",
                auto_remove=False,
            ) as factory,
            factory.open(context) as sandbox,
        ):
            assert isinstance(sandbox, DockerSandbox)
            assert sandbox.workdir == PurePosixPath("/sandbox")
            assert sandbox.host_workdir == tmp_path.resolve()
            assert engine.starts == ["c1"]
            assert await sandbox.exec(["python", "--version"]) == ExecResult("", 0)

        assert engine.creates == [
            IsPartialDict({
                "Image": "python:3.11-slim",
                "Cmd": ["sh", "-c", "mkdir -p /sandbox && sleep infinity"],
                "Env": ["MODE=dev"],
                "User": "1000:1000",
                "WorkingDir": "/sandbox",
                "HostConfig": IsPartialDict({
                    "NetworkMode": "bridge",
                    "Memory": 256 * 1024**2,
                    "CpuQuota": 25000,
                    "Binds": [f"{tmp_path.resolve()}:/sandbox:rw"],
                }),
            })
        ]
        assert engine.commands == [IsPartialDict({"Cmd": ["python", "--version"], "WorkingDir": "/sandbox"})]
        assert engine.stops == [("c1", "1")]
        assert engine.removes == [("c1", "True")]

    @pytest.mark.parametrize(
        "factory",
        [
            DockerEnvironment(image=Variable("tenant")),
            DockerEnvironment(network_mode=Variable("tenant")),
            DockerEnvironment(env_vars=Variable("tenant")),
        ],
        ids=["image", "network_mode", "env_vars"],
    )
    async def test_missing_variable(self, factory: DockerEnvironment, context: Context, engine: Engine) -> None:
        async with factory:
            with pytest.raises(KeyError, match="tenant"):
                async with factory.open(context):
                    pass
        assert engine.creates == []

    @pytest.mark.parametrize(
        "factory",
        [DockerEnvironment(image=Variable("tenant")), DockerEnvironment(network_mode=Variable("tenant"))],
        ids=["image", "network_mode"],
    )
    async def test_no_context(self, factory: DockerEnvironment, engine: Engine) -> None:
        async with factory:
            with pytest.raises(RuntimeError, match="Variable but no Context"):
                async with factory.open():
                    pass
        assert engine.creates == []

    async def test_unresolved_image_is_rejected_before_creation(self, engine: Engine, context: Context) -> None:
        context.variables["image"] = Variable("unresolved")
        async with DockerEnvironment(image=Variable("image")) as factory:
            with pytest.raises(RuntimeError, match="image.*Variable"):
                async with factory.open(context):
                    pytest.fail("opened with an unresolved image")
        assert engine.creates == []

    async def test_failed_creation_can_be_retried(self, engine: Engine) -> None:
        engine.errors["/containers/create"] = 403
        async with DockerEnvironment() as factory:
            with pytest.raises(APIError, match="operation failed"):
                async with factory.open():
                    pass
            assert engine.starts == []
            engine.errors.clear()
            async with factory.open() as sandbox:
                assert not sandbox.closed
        assert engine.starts == ["c2"]
        assert engine.stops == [("c2", "1")]


async def _open(factory: DockerEnvironment) -> DockerSandbox:
    async with factory.open() as sandbox:
        return sandbox


@pytest.mark.asyncio
class TestLifecycle:
    async def test_reuses_concurrent_opens_until_explicit_close(self, engine: Engine) -> None:
        engine.create_gate = Gate()
        async with DockerEnvironment(image="alpine:3") as factory:
            async with asyncio.TaskGroup() as group:
                first = group.create_task(_open(factory))
                await engine.create_gate.wait_until_running()
                second = group.create_task(_open(factory))
                await asyncio.sleep(0)
                assert not second.done()
                engine.create_gate.release()
            assert first.result() is second.result()
            assert engine.creates == [IsPartialDict({"Image": "alpine:3"})]
            assert engine.starts == ["c1"]
            assert engine.stops == []
            async with factory.open() as sandbox:
                assert sandbox is first.result()
                assert await sandbox.exec(["echo", "hi"]) == ExecResult("", 0)
                await sandbox.aclose()
            async with factory.open() as replacement:
                assert replacement is not sandbox and not replacement.closed
        await factory.aclose()
        assert engine.starts == ["c1", "c2"]
        assert engine.stops == [("c1", "1"), ("c2", "1")]

    async def test_cache_uses_resolved_values_not_environment_order(self, engine: Engine, context: Context) -> None:
        async with DockerEnvironment(env_vars=Variable("env")) as factory:
            context.variables["env"] = {"MODE": "dev", "LANG": "C"}
            async with factory.open(context) as first:
                assert not first.closed
            context.variables["env"] = {"MODE": "prod", "LANG": "C"}
            async with factory.open(context) as second:
                assert second is not first
            context.variables["env"] = {"LANG": "C", "MODE": "dev"}
            async with factory.open(context) as reopened:
                assert reopened is first
            assert engine.stops == []
        assert first.closed and second.closed
        assert engine.creates == [
            IsPartialDict({"Env": ["MODE=dev", "LANG=C"]}),
            IsPartialDict({"Env": ["MODE=prod", "LANG=C"]}),
        ]
        assert engine.stops == [("c1", "1"), ("c2", "1")]
