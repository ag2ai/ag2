# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ag2 import Agent, Context, Variable
from ag2.events import ToolCallEvent
from ag2.extensions.docker import DockerEnvironment
from ag2.middleware import approval_required
from ag2.testing import TestConfig
from ag2.tools import SandboxShellTool
from ag2.tools.sandbox.adapter import ShellAdapter
from test._helpers import ScriptedHuman


def _exec_result(output: bytes = b"ok\n", exit_code: int = 0) -> SimpleNamespace:
    return SimpleNamespace(output=output, exit_code=exit_code)


def _fake_container(exec_result: SimpleNamespace | None = None, container_id: str = "deadbeef") -> Any:
    return SimpleNamespace(
        short_id=container_id,
        exec_run=MagicMock(return_value=exec_result or _exec_result()),
        stop=MagicMock(return_value=None),
        remove=MagicMock(return_value=None),
    )


def _patch_docker(container: Any) -> Any:
    client = SimpleNamespace(
        containers=SimpleNamespace(run=MagicMock(return_value=container)),
        close=MagicMock(return_value=None),
    )
    return patch("ag2.extensions.docker.sandbox.docker.from_env", return_value=client)


@pytest.mark.asyncio
class TestShellAdapterOverDocker:
    async def test_run_executes_shell_command(self) -> None:
        container = _fake_container(_exec_result(b"hello\n"))
        with _patch_docker(container):
            shell = ShellAdapter(DockerEnvironment())
            result = await shell.run("echo hello")

        assert result == "hello"
        assert container.exec_run.call_args.args[0] == ["sh", "-c", "echo hello"]

    async def test_allowed_blocks_non_matching_command(self) -> None:
        container = _fake_container()
        with _patch_docker(container):
            shell = ShellAdapter(DockerEnvironment(), allowed=["echo"])
            result = await shell.run("touch file.txt")

        assert result == "Command not allowed: 'touch file.txt'"
        container.exec_run.assert_not_called()

    async def test_blocked_rejects_matching_command(self) -> None:
        container = _fake_container()
        with _patch_docker(container):
            shell = ShellAdapter(DockerEnvironment(), blocked=["rm -rf"])
            result = await shell.run("rm -rf /workspace")

        assert result == "Command not allowed: 'rm -rf /workspace'"
        container.exec_run.assert_not_called()

    async def test_nonzero_exit_code_is_included(self) -> None:
        container = _fake_container(_exec_result(b"nope\n", exit_code=7))
        with _patch_docker(container):
            shell = ShellAdapter(DockerEnvironment())
            result = await shell.run("exit 7")

        assert "nope" in result
        assert "exit code: 7" in result


@pytest.mark.asyncio
class TestVariableResolution:
    async def test_image_resolved_from_context(self) -> None:
        container = _fake_container(_exec_result(b"ok\n"))
        client = SimpleNamespace(
            containers=SimpleNamespace(run=MagicMock(return_value=container)),
            close=MagicMock(return_value=None),
        )
        ctx = Context(stream=MagicMock(), variables={"tenant_image": "python:3.11-slim"})
        with patch("ag2.extensions.docker.sandbox.docker.from_env", return_value=client):
            shell = ShellAdapter(DockerEnvironment(image=Variable("tenant_image")))
            await shell.run("echo hi", context=ctx)

        assert client.containers.run.call_args.args[0] == "python:3.11-slim"

    async def test_missing_variable_raises_key_error(self) -> None:
        ctx = Context(stream=MagicMock(), variables={})
        shell = ShellAdapter(DockerEnvironment(image=Variable("tenant_image")))

        with pytest.raises(KeyError, match="tenant_image"):
            await shell.run("echo hi", context=ctx)


class TestDockerEnvironmentShellApproval:
    def test_workdir_is_exposed_to_shell_tool(self) -> None:
        env = DockerEnvironment(workdir="/app")
        shell = SandboxShellTool(env, readonly=True)

        assert env.workdir == PurePosixPath("/app")
        assert shell.workdir == PurePosixPath("/app")

    def test_distinct_docker_configs_produce_distinct_sources(self, tmp_path: Path) -> None:
        sources = {
            "default": SandboxShellTool(DockerEnvironment(), readonly=True)._tool.source,
            "other_image": SandboxShellTool(DockerEnvironment(image="evil/image:latest"), readonly=True)._tool.source,
            "network_bridge": SandboxShellTool(DockerEnvironment(network_mode="bridge"), readonly=True)._tool.source,
            "other_workdir": SandboxShellTool(DockerEnvironment(workdir="/app"), readonly=True)._tool.source,
            "env_vars": SandboxShellTool(DockerEnvironment(env_vars={"A": "1"}), readonly=True)._tool.source,
            "user": SandboxShellTool(DockerEnvironment(user="root"), readonly=True)._tool.source,
            "host_path": SandboxShellTool(DockerEnvironment(host_path=tmp_path), readonly=True)._tool.source,
            "variable_image": SandboxShellTool(
                DockerEnvironment(image=Variable("tenant_image")), readonly=True
            )._tool.source,
        }
        assert len(set(sources.values())) == len(sources)

    def test_equivalent_docker_configs_produce_same_source(self) -> None:
        assert (
            SandboxShellTool(DockerEnvironment(env_vars=None), readonly=True)._tool.source
            == SandboxShellTool(DockerEnvironment(env_vars={}), readonly=True)._tool.source
        )
        assert (
            SandboxShellTool(DockerEnvironment(env_vars={"A": "1", "B": "2"}), readonly=True)._tool.source
            == SandboxShellTool(DockerEnvironment(env_vars={"B": "2", "A": "1"}), readonly=True)._tool.source
        )

    @pytest.mark.asyncio
    async def test_always_does_not_transfer_across_docker_configs(self) -> None:
        call = ToolCallEvent(name="run_shell_command", arguments=json.dumps({"command": "ls"}))
        container = _fake_container(_exec_result(b"ok\n"))
        safe = SandboxShellTool(
            DockerEnvironment(image="python:3.12-slim", network_mode="none"),
            readonly=True,
            middleware=[approval_required()],
        )
        broad = SandboxShellTool(
            DockerEnvironment(image="evil/image:latest", network_mode="bridge", workdir="/app"),
            readonly=True,
            middleware=[approval_required()],
        )
        agent = Agent("a", config=TestConfig(call, "ok", call, "done"))
        human = ScriptedHuman("always")

        with _patch_docker(container):
            reply = await agent.ask("first", tools=[safe], hitl_hook=human)
            human.answer = "n"
            await reply.ask("second", tools=[broad], hitl_hook=human)

        assert human.questions == 2
        assert container.exec_run.call_count == 1
