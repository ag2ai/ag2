# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
from copy import deepcopy
from pathlib import PurePosixPath

import pytest

from test.extensions.daytona import require_isolated_sdk, sdk_env

if not sdk_env().items() <= os.environ.items():
    raise RuntimeError("Run Daytona cases via test_daytona_sdk.py")
pytest.importorskip("daytona")

from daytona import DaytonaError
from dirty_equals import IsPartialDict

from ag2 import Agent, Context, Variable
from ag2.events import ModelRequest, TextInput, ToolCallEvent
from ag2.extensions.daytona import DaytonaEnvironment, DaytonaResources
from ag2.extensions.daytona.sandbox import DaytonaSandbox
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import SandboxCodeTool, SandboxShellTool
from ag2.tools.sandbox import ExecResult, SandboxFactory
from test.extensions._helpers import assert_tool_round
from test.extensions.daytona._helpers import DaytonaApi
from test.extensions.daytona._helpers import api as api


async def _run_with_environment_endpoint() -> None:
    assert os.environ["DAYTONA_API_URL"].startswith("http://127.0.0.1:")
    async with DaytonaEnvironment(api_key="dummy", image="python:3.12") as factory, factory.open() as sandbox:
        assert await sandbox.exec(["ls"]) == ExecResult("ok", 0)


class TestConstruction:
    def test_snapshot_and_image_mutually_exclusive(self, api: DaytonaApi) -> None:
        with pytest.raises(ValueError, match="snapshot.*image"):
            DaytonaEnvironment(api_key="test", api_url=api.url, snapshot="snap", image="python:3.12")

    def test_invalid_timeout_rejected(self, api: DaytonaApi) -> None:
        with pytest.raises(ValueError, match="timeout"):
            DaytonaEnvironment(api_key="test", api_url=api.url, timeout=0)

    def test_tool_copy_shares_the_factory(self, api: DaytonaApi) -> None:
        factory: SandboxFactory = DaytonaEnvironment(api_key="test", api_url=api.url, image="python:3.12")
        assert isinstance(factory, SandboxFactory)
        assert deepcopy(factory) is factory
        assert isinstance(deepcopy(SandboxShellTool(factory)), SandboxShellTool)


@pytest.mark.asyncio
class TestOpen:
    async def test_resolves_image_resources_and_credentials(self, api: DaytonaApi, context: Context) -> None:
        context.variables.update({
            "key": "tenant-key",
            "endpoint": api.url,
            "region": "tenant-region",
            "tenant_image": "python:3.11",
            "env": {"MODE": "dev"},
        })
        async with (
            DaytonaEnvironment(
                api_key=Variable("key"),
                api_url=Variable("endpoint"),
                target=Variable("region"),
                image=Variable("tenant_image"),
                env_vars=Variable("env"),
                resources=DaytonaResources(cpu=2, memory=4, disk=10),
                workdir="/srv",
                timeout=15,
            ) as factory,
            factory.open(context) as sandbox,
        ):
            assert isinstance(sandbox, DaytonaSandbox)
            assert sandbox.workdir == PurePosixPath("/srv")
            assert await sandbox.exec(["echo", "ok"]) == ExecResult(output="ok", exit_code=0)

        assert api.credentials == ["Bearer tenant-key"]
        assert api.creates == [
            {
                "buildInfo": {"dockerfileContent": "FROM python:3.11\n"},
                "env": {"MODE": "dev"},
                "target": "tenant-region",
                "cpu": 2,
                "memory": 4,
                "disk": 10,
                "autoStopInterval": 0,
                "labels": {"code-toolbox-language": "python"},
                "volumes": [],
            }
        ]
        assert api.commands == [IsPartialDict({"command": "echo ok", "timeout": 15})]
        assert api.deletes == ["sb-1"]

    @pytest.mark.parametrize("snapshot", [None, "my-snapshot"])
    async def test_snapshots_use_their_own_resources(
        self, api: DaytonaApi, context: Context, snapshot: str | None
    ) -> None:
        context.variables["snapshot"] = snapshot
        async with (
            DaytonaEnvironment(
                api_key="test",
                api_url=api.url,
                target="local",
                snapshot=Variable("snapshot"),
                env_vars={"MODE": "test"},
                resources=DaytonaResources(cpu=8),
            ) as factory,
            factory.open(context) as sandbox,
        ):
            assert sandbox.workdir == PurePosixPath("/workspace")

        assert api.creates == [
            {
                **({"snapshot": snapshot} if snapshot else {}),
                "env": {"MODE": "test"},
                "target": "local",
                "autoStopInterval": 0,
                "labels": {"code-toolbox-language": "python"},
                "volumes": [],
            }
        ]
        assert api.deletes == ["sb-1"]

    async def test_resolved_snapshot_and_image_conflict(self, api: DaytonaApi, context: Context) -> None:
        context.variables["image"] = "python:3.12"
        async with DaytonaEnvironment(
            api_key="test", api_url=api.url, snapshot="snap", image=Variable("image")
        ) as factory:
            with pytest.raises(ValueError, match="snapshot.*image"):
                async with factory.open(context):
                    pass
        assert api.creates == []

    async def test_missing_variable(self, api: DaytonaApi, context: Context) -> None:
        async with DaytonaEnvironment(api_key="test", api_url=api.url, image=Variable("tenant_image")) as factory:
            with pytest.raises(KeyError, match="tenant_image"):
                async with factory.open(context):
                    pass
        assert api.creates == []

    async def test_variable_credentials_without_context(self, api: DaytonaApi) -> None:
        async with DaytonaEnvironment(api_key=Variable("key"), api_url=api.url) as factory:
            with pytest.raises(RuntimeError, match="Variable but no Context"):
                async with factory.open():
                    pass
        assert api.creates == []

    async def test_failed_creation_can_be_retried(self, api: DaytonaApi) -> None:
        api.create_status = 403
        async with DaytonaEnvironment(api_key="test", api_url=api.url) as factory:
            with pytest.raises(DaytonaError, match="creation denied"):
                async with factory.open():
                    pass
            assert api.deletes == []
            api.create_status = 200
            async with factory.open() as sandbox:
                assert not sandbox.closed
        assert len(api.creates) == 2
        assert api.deletes == ["sb-2"]


@pytest.mark.asyncio
class TestLifecycle:
    async def test_reuses_sandbox_by_resolved_environment_until_close(self, api: DaytonaApi, context: Context) -> None:
        async with DaytonaEnvironment(
            api_key="test", api_url=api.url, image="python:3.12", env_vars=Variable("env")
        ) as factory:
            context.variables["env"] = {"MODE": "a", "LANG": "C"}
            async with factory.open(context) as first:
                assert await first.exec(["ls"]) == ExecResult(output="ok", exit_code=0)
            assert not first.closed
            context.variables["env"] = {"MODE": "b", "LANG": "C"}
            async with factory.open(context) as second:
                assert second is not first
            context.variables["env"] = {"LANG": "C", "MODE": "a"}
            async with factory.open(context) as reopened:
                assert reopened is first
            assert api.deletes == []

        await factory.aclose()
        assert first.closed and second.closed
        assert [body["env"] for body in api.creates] == [{"MODE": "a", "LANG": "C"}, {"MODE": "b", "LANG": "C"}]
        assert api.deletes == ["sb-1", "sb-2"]

    async def test_explicitly_closed_sandbox_is_replaced(self, api: DaytonaApi) -> None:
        async with DaytonaEnvironment(api_key="test", api_url=api.url) as factory:
            async with factory.open() as first:
                await first.aclose()
            assert api.deletes == ["sb-1"]
            async with factory.open() as second:
                assert second is not first and not second.closed
        assert api.deletes == ["sb-1", "sb-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "command", "output", "exit_code", "expected"),
    [
        (
            ToolCallEvent("run_code", arguments='{"code":"print(42)","language":"python"}'),
            "python -c 'print(42)'",
            "42",
            0,
            "42",
        ),
        (
            ToolCallEvent("run_shell_command", arguments='{"command":"cat missing"}'),
            "sh -c 'cat missing'",
            "not found",
            1,
            "not found\n[exit code: 1]",
        ),
    ],
    ids=["python", "shell-failure"],
)
async def test_agent_receives_daytona_result(
    api: DaytonaApi, context: Context, call: ToolCallEvent, command: str, output: str, exit_code: int, expected: str
) -> None:
    api.result, api.exit_code = output, exit_code
    config = TrackingConfig(TestConfig(call, "done"))
    async with DaytonaEnvironment(api_key=Variable("key"), api_url=api.url) as factory:
        code, shell = SandboxCodeTool(factory), SandboxShellTool(factory)
        schemas = (*await code.schemas(context), *await shell.schemas(context))
        agent = Agent("tester", config=config, tools=[code, shell])
        reply = await agent.ask("Run it", variables={"key": "agent-key"})

    assert reply.body == "done"
    first, follow_up = config.calls
    assert first.tools == follow_up.tools == schemas
    assert first.messages == (ModelRequest([TextInput("Run it")]),)
    assert_tool_round(first, follow_up, call, expected)
    assert api.credentials == ["Bearer agent-key"]
    assert api.commands == [{"command": command, "timeout": 60}]
    assert api.deletes == ["sb-1"]


if __name__ == "__main__":
    require_isolated_sdk()
    asyncio.run(_run_with_environment_endpoint())
