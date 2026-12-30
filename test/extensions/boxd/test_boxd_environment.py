# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from copy import deepcopy
from pathlib import PurePosixPath

import grpc
import pytest
from boxd import AuthenticationError

from ag2 import Agent, Context, Variable
from ag2.events import (
    ModelRequest,
    TextInput,
    ToolCallEvent,
)
from ag2.extensions.boxd import BoxdEnvironment, BoxdResources
from ag2.extensions.boxd.sandbox import BoxdSandbox
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools import SandboxCodeTool, SandboxShellTool
from ag2.tools.sandbox import ExecResult, SandboxFactory, WorkdirAware
from test.extensions._helpers import assert_tool_round
from test.extensions.boxd._helpers import BoxdApi, Output, in_workdir
from test.extensions.boxd._helpers import boxd_api as boxd_api


async def run_ls(factory: BoxdEnvironment, context: Context | None = None) -> ExecResult:
    async with factory.open(context) as sandbox:
        return await sandbox.exec(["ls"])


class TestConstruction:
    def test_invalid_durations_rejected(self, api: BoxdApi) -> None:
        with pytest.raises(ValueError, match="timeout"):
            BoxdEnvironment(api_key="test", base_url=api.url, region="fra", timeout=0)
        with pytest.raises(ValueError, match="delete_after"):
            BoxdEnvironment(api_key="test", base_url=api.url, region="fra", delete_after=0)

    def test_factory_declares_workdir_to_shell_tool(self, api: BoxdApi) -> None:
        factory = BoxdEnvironment(api_key="test", base_url=api.url, region="fra", workdir="/home/boxd/project")
        assert isinstance(factory, SandboxFactory)
        assert isinstance(factory, WorkdirAware)
        assert factory.workdir == PurePosixPath("/home/boxd/project")
        assert SandboxShellTool(factory).workdir == factory.workdir

    def test_deepcopy_preserves_factory_and_default_workdir(self, api: BoxdApi) -> None:
        factory = BoxdEnvironment(api_key="test", base_url=api.url, region="fra")
        assert deepcopy(factory) is factory
        tool = deepcopy(SandboxShellTool(factory))
        assert isinstance(tool, SandboxShellTool)
        assert tool.workdir == PurePosixPath("/home/boxd")


@pytest.mark.asyncio
class TestOpen:
    async def test_resolved_creation_options_and_command_environment(self, api: BoxdApi, context: Context) -> None:
        context.variables.update({
            "key": "tenant-key",
            "endpoint": api.url,
            "region": "fra",
            "name": "my-sandbox",
            "image": "ubuntu:24.04",
            "env": {"APP_ENV": "sandbox", "MODE": "a"},
            "labels": {"created-by": "someone-else", "team": "data"},
        })
        async with (
            BoxdEnvironment(
                api_key=Variable("key"),
                base_url=Variable("endpoint"),
                region=Variable("region"),
                name=Variable("name"),
                image=Variable("image"),
                env_vars=Variable("env"),
                labels=Variable("labels"),
                resources=BoxdResources(vcpu=4, memory="16G", disk="50G"),
                delete_after=600,
            ) as factory,
            factory.open(context) as sandbox,
        ):
            assert isinstance(sandbox, BoxdSandbox)
            await sandbox.exec(["env"], env={"MODE": "b"})
            await sandbox.exec(["env"])

        assert api.region_requests == [{}]
        assert api.credentials == ["Bearer tenant-key"]
        assert api.creates == [
            {
                "name": "my-sandbox",
                "image_ref": "ubuntu:24.04",
                "restart_policy": "always",
                "labels": {"created-by": "ag2", "team": "data"},
                "config": {"vcpu": 4, "memory_bytes": str(16 * 1024**3), "disk_bytes": str(50 * 1024**3)},
                "isolated": True,
                "delete_after_secs": "600",
            }
        ]
        assert api.commands[-2:] == [
            {"vm_id": "m-1", "command": in_workdir("/home/boxd", "env", env="APP_ENV=sandbox MODE=b")},
            {"vm_id": "m-1", "command": in_workdir("/home/boxd", "env", env="APP_ENV=sandbox MODE=a")},
        ]
        assert api.deletes == ["m-1"]

    async def test_defaults_let_boxd_pick_name_and_size(self, api: BoxdApi) -> None:
        async with (
            BoxdEnvironment(api_key="test", base_url=api.url, region="fra") as factory,
            factory.open() as sandbox,
        ):
            assert sandbox.workdir == factory.workdir == PurePosixPath("/home/boxd")

        assert api.creates == [
            {
                "restart_policy": "always",
                "labels": {"created-by": "ag2"},
                "isolated": True,
                "delete_after_secs": "3600",
            }
        ]

    async def test_can_disable_isolation_and_delete_timer(self, api: BoxdApi) -> None:
        async with (
            BoxdEnvironment(
                api_key="test", base_url=api.url, region="fra", isolated=False, delete_after=None
            ) as factory,
            factory.open() as sandbox,
        ):
            assert sandbox.machine_id == "m-1"

        assert api.creates == [{"restart_policy": "always", "labels": {"created-by": "ag2"}}]
        assert api.deletes == ["m-1"]

    async def test_missing_variable(self, api: BoxdApi, context: Context) -> None:
        async with BoxdEnvironment(
            api_key="test", base_url=api.url, region="fra", image=Variable("tenant_image")
        ) as factory:
            with pytest.raises(KeyError, match="tenant_image"):
                await run_ls(factory, context)
        assert api.creates == []

    async def test_unresolved_credentials_never_reach_the_client(self, api: BoxdApi, context: Context) -> None:
        context.variables["key"] = Variable("unresolved")
        async with BoxdEnvironment(api_key=Variable("key"), base_url=api.url, region="fra") as factory:
            with pytest.raises(RuntimeError, match="Variable"):
                await run_ls(factory, context)
        assert api.creates == []

    async def test_missing_context(self, api: BoxdApi) -> None:
        async with BoxdEnvironment(api_key=Variable("key"), base_url=api.url, region="fra") as factory:
            with pytest.raises(RuntimeError, match="Variable but no Context"):
                await run_ls(factory)
        assert api.creates == []

    async def test_invalid_env_var_name_is_refused_before_creation(self, api: BoxdApi, context: Context) -> None:
        context.variables["env"] = {"A; B": "x"}
        async with BoxdEnvironment(api_key="test", base_url=api.url, region="fra", env_vars=Variable("env")) as factory:
            with pytest.raises(ValueError, match="environment variable name"):
                await run_ls(factory, context)
        assert api.creates == []

    async def test_create_error_propagates_without_deleting_a_machine(self, api: BoxdApi) -> None:
        async with BoxdEnvironment(api_key="wrong", base_url=api.url, region="fra") as factory:
            with pytest.raises(AuthenticationError, match="API key not recognized"):
                await run_ls(factory)
        assert api.credentials == ["Bearer wrong"]
        assert api.reads == []
        assert api.commands == []
        assert api.deletes == []


@pytest.mark.asyncio
class TestLifecycle:
    async def test_reuses_sandbox_until_environment_close(self, api: BoxdApi) -> None:
        async with BoxdEnvironment(api_key="test", base_url=api.url, region="fra") as factory:
            async with factory.open() as first:
                assert first.machine_id == "m-1"
            async with factory.open() as second:
                assert second is first
            assert api.deletes == []
        await factory.aclose()
        assert first.closed and first.machine_id is None
        assert len(api.creates) == 1
        assert api.deletes == ["m-1"]

    async def test_each_tenant_gets_its_own_machine(self, api: BoxdApi, context: Context) -> None:
        async with BoxdEnvironment(api_key=Variable("key"), base_url=api.url, region="fra") as factory:
            context.variables["key"] = "tenant-a"
            async with factory.open(context) as first:
                assert first.machine_id == "m-1"
            context.variables["key"] = "tenant-b"
            async with factory.open(context) as second:
                assert second.machine_id == "m-2"
                assert second is not first
            context.variables["key"] = "tenant-a"
            async with factory.open(context) as reused:
                assert reused is first

        assert first.machine_id is None and second.machine_id is None
        assert api.credentials == ["Bearer tenant-a", "Bearer tenant-b"]
        assert api.deletes == ["m-1", "m-2"]

    async def test_close_retries_a_machine_it_failed_to_delete(self, api: BoxdApi) -> None:
        # The SDK retries UNAVAILABLE on its own. Use a non-retryable RPC error
        # so the first aclose actually has to retain the undeleted machine.
        api.delete_errors = [grpc.StatusCode.PERMISSION_DENIED]
        async with BoxdEnvironment(api_key="test", base_url=api.url, region="fra") as factory:
            async with factory.open() as sandbox:
                assert sandbox.machine_id == "m-1"
            await factory.aclose()
            assert sandbox.machine_id == "m-1"
            assert api.deletes == ["m-1"]

        assert sandbox.machine_id is None
        assert api.deletes == ["m-1", "m-1"]

    async def test_cancelled_open_leaves_a_machine_another_open_is_creating(self, api: BoxdApi) -> None:
        api.create_gate = Gate()
        api.results = [Output(), Output(b"ok\n")]
        async with BoxdEnvironment(api_key="test", base_url=api.url, region="fra") as factory:
            async with asyncio.TaskGroup() as group:
                creating = group.create_task(run_ls(factory))
                await api.create_gate.wait_until_running()
                waiting = group.create_task(run_ls(factory))
                await asyncio.sleep(0)  # Let the second open contend for the same machine.
                waiting.cancel()
                api.create_gate.release()
            assert waiting.cancelled()
            assert creating.result() == ExecResult(output="ok", exit_code=0)
            assert api.deletes == []

        assert len(api.creates) == 1
        assert api.deletes == ["m-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "output", "command", "expected"),
    [
        (
            ToolCallEvent(name="run_code", arguments='{"code":"print(42)","language":"python"}'),
            Output(b"42\n"),
            "python -c 'print(42)'",
            "42",
        ),
        (
            ToolCallEvent(name="run_shell_command", arguments='{"command":"cat missing"}'),
            Output(stderr=b"not found\n", exit_code=1),
            "sh -c 'cat missing'",
            "not found\n[exit code: 1]",
        ),
    ],
    ids=["python", "shell-failure"],
)
async def test_agent_receives_boxd_tool_result(
    api: BoxdApi, context: Context, call: ToolCallEvent, output: Output, command: str, expected: str
) -> None:
    api.results = [Output(), output]
    config = TrackingConfig(TestConfig(call, "done"))
    async with BoxdEnvironment(api_key=Variable("key"), base_url=api.url, region="fra", workdir="/srv") as factory:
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
    assert api.commands[-1] == {"vm_id": "m-1", "command": in_workdir("/srv", command)}
    assert api.deletes == ["m-1"]
