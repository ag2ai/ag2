# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from copy import deepcopy
from pathlib import Path, PurePosixPath

import pytest

from ag2.extensions.docker import DockerEnvironment
from ag2.extensions.docker import sandbox as sandbox_module
from ag2.extensions.docker.sandbox import DockerSandbox
from ag2.tools import SandboxShellTool
from ag2.tools.sandbox import SandboxFactory
from test.extensions._helpers import run_sdk_cases


class TestConstruction:
    def test_invalid_timeout_rejected(self) -> None:
        with pytest.raises(ValueError, match="timeout"):
            DockerSandbox(timeout=0)

    def test_workdir_and_deepcopy(self) -> None:
        sandbox = DockerSandbox(workdir="/sandbox")
        assert sandbox.workdir == PurePosixPath("/sandbox")
        assert sandbox.host_workdir is None
        assert deepcopy(sandbox) is sandbox

    def test_tools_can_copy_the_shared_factory(self) -> None:
        factory: SandboxFactory = DockerEnvironment()
        assert isinstance(factory, SandboxFactory)
        assert deepcopy(factory) is factory
        assert isinstance(deepcopy(SandboxShellTool(factory)), SandboxShellTool)


class TestRunInOwnThread:
    def test_finish_after_the_loop_closed_is_ignored(self) -> None:
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        loop.close()

        sandbox_module._run_and_resolve(lambda: None, loop, future)

        assert not future.done()

    @pytest.mark.asyncio
    async def test_finish_after_the_future_was_cancelled_is_ignored(self) -> None:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        future.cancel()

        sandbox_module._run_and_resolve(lambda: None, loop, future)
        await asyncio.sleep(0)

        assert future.cancelled()

    @pytest.mark.asyncio
    async def test_error_reaches_the_caller(self) -> None:
        with pytest.raises(OSError, match="stop failed"):
            await sandbox_module._run_in_own_thread(_raise_os_error)


def _raise_os_error() -> None:
    raise OSError("stop failed")


def test_docker_sdk(tmp_path: Path, unused_tcp_port: int) -> None:
    """The sandbox calls docker.from_env() directly. Keep all SDK cases out of the host environment."""
    env = {
        "AG2_TEST_DOCKER_PORT": str(unused_tcp_port),
        "DOCKER_HOST": f"tcp://127.0.0.1:{unused_tcp_port}",
        "DOCKER_CONFIG": str(tmp_path),
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "NO_PROXY": "*",
    }
    cases = [Path(__file__).with_name(f"docker_{suite}.py") for suite in ("environment", "sandbox", "shell")]
    run_sdk_cases(tmp_path, *cases, env=env)
