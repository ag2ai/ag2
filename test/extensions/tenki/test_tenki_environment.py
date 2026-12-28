# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from pathlib import PurePosixPath

import pytest
from tenki import PermissionDeniedError

from ag2 import Agent, Context, Variable
from ag2.events import (
    ModelRequest,
    TextInput,
    ToolCallEvent,
)
from ag2.extensions.tenki import TenkiEnvironment, TenkiResources
from ag2.extensions.tenki.sandbox import TenkiSandbox
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import SandboxCodeTool, SandboxShellTool
from ag2.tools.sandbox import SandboxFactory, WorkdirAware
from test.extensions._helpers import assert_tool_round

from ._helpers import TenkiApi
from ._helpers import api as api


class TestConstruction:
    @pytest.mark.parametrize(("timeout", "duration", "field"), [(0, 60, "timeout"), (30, 0, "max_duration")])
    def test_invalid_durations_rejected(self, api: TenkiApi, timeout: int, duration: int, field: str) -> None:
        with pytest.raises(ValueError, match=field):
            TenkiEnvironment(api_key="tk_test", api_url=api.url, timeout=timeout, max_duration=duration)

    def test_factory_declares_workdir_to_shell_tool(self, api: TenkiApi) -> None:
        factory = TenkiEnvironment(api_key="tk_test", api_url=api.url, workdir="/home/tenki/project")
        assert isinstance(factory, SandboxFactory)
        assert isinstance(factory, WorkdirAware)
        assert factory.workdir == PurePosixPath("/home/tenki/project")
        assert SandboxShellTool(factory).workdir == factory.workdir

    def test_deepcopy_preserves_factory_and_default_workdir(self, api: TenkiApi) -> None:
        factory = TenkiEnvironment(api_key="tk_test", api_url=api.url)
        assert deepcopy(factory) is factory
        tool = deepcopy(SandboxShellTool(factory))
        assert isinstance(tool, SandboxShellTool)
        assert tool.workdir == PurePosixPath("/home/tenki")


@pytest.mark.asyncio
class TestOpen:
    async def test_resolved_creation_options_and_resources(self, api: TenkiApi, context: Context) -> None:
        context.variables.update({
            "key": "tk_tenant",
            "endpoint": api.url,
            "workspace": "workspace-2",
            "name": "worker",
            "image": "team/python:3.12",
            "env": {"MODE": "analysis"},
        })
        async with (
            TenkiEnvironment(
                api_key=Variable("key"),
                api_url=Variable("endpoint"),
                workspace_id=Variable("workspace"),
                name=Variable("name"),
                image=Variable("image"),
                env_vars=Variable("env"),
                resources=TenkiResources(cpu_cores=2, memory_mb=4096, disk_size_gb=5),
                max_duration=600,
            ) as factory,
            factory.open(context) as sandbox,
        ):
            assert isinstance(sandbox, TenkiSandbox)
            assert sandbox.workdir == factory.workdir == PurePosixPath("/home/tenki")

        assert api.identities == []
        assert api.credentials == ["Bearer tk_tenant"]
        assert api.creates == [
            {
                "owner_type": "SERVICE",
                "owner_id": "self",
                "workspace_id": "workspace-2",
                "name": "worker",
                "registry_ref": "team/python:3.12",
                "env": {"MODE": "analysis"},
                "cpu_cores": 2,
                "memory_mb": 4096,
                "disk_size_gb": 5,
                "allow_inbound": False,
                "allow_outbound": True,
                "max_duration": "600s",
                "tags": ["ag2"],
            }
        ]
        assert api.terminations == ["sb-1"]

    async def test_defaults_select_the_only_visible_workspace(self, api: TenkiApi) -> None:
        async with TenkiEnvironment(api_key="tk_test", api_url=api.url) as factory, factory.open():
            pass
        assert api.identities == [{}]
        assert api.creates == [
            {
                "owner_type": "SERVICE",
                "owner_id": "self",
                "workspace_id": "workspace-1",
                "name": "ag2",
                "allow_inbound": False,
                "allow_outbound": True,
                "max_duration": "900s",
                "tags": ["ag2"],
            }
        ]
        assert api.terminations == ["sb-1"]

    async def test_missing_variable(self, api: TenkiApi, context: Context) -> None:
        async with TenkiEnvironment(api_key="tk_test", api_url=api.url, image=Variable("tenant_image")) as factory:
            with pytest.raises(KeyError, match="tenant_image"):
                async with factory.open(context):
                    pass
        assert api.identities == api.creates == []

    async def test_unresolved_credentials_never_reach_the_client(self, api: TenkiApi, context: Context) -> None:
        context.variables["key"] = Variable("unresolved")
        async with TenkiEnvironment(api_key=Variable("key"), api_url=api.url) as factory:
            with pytest.raises(RuntimeError, match="Variable"):
                async with factory.open(context):
                    pytest.fail("opened with unresolved credentials")
        assert api.identities == api.creates == []

    async def test_missing_context(self, api: TenkiApi) -> None:
        async with TenkiEnvironment(api_key=Variable("key"), api_url=api.url) as factory:
            with pytest.raises(RuntimeError, match="Variable but no Context"):
                async with factory.open():
                    pass
        assert api.identities == api.creates == []

    @pytest.mark.parametrize(
        ("workspaces", "error"), [((), "no visible workspace"), (("one", "two"), "multiple workspaces.*workspace_id")]
    )
    async def test_workspace_selection_requires_one_match(
        self, api: TenkiApi, workspaces: tuple[str, ...], error: str
    ) -> None:
        api.workspaces = workspaces
        async with TenkiEnvironment(api_key="tk_test", api_url=api.url) as factory:
            with pytest.raises(RuntimeError, match=error):
                async with factory.open():
                    pass
            assert api.creates == []
            api.workspaces = ("workspace-1",)
            async with factory.open() as sandbox:
                assert not sandbox.closed
        assert api.identities == [{}, {}]
        assert api.terminations == ["sb-1"]

    async def test_creation_error_does_not_terminate_an_unknown_session(self, api: TenkiApi) -> None:
        async with TenkiEnvironment(api_key="tk_denied", api_url=api.url, workspace_id="workspace-1") as factory:
            with pytest.raises(PermissionDeniedError, match="workspace access denied"):
                async with factory.open():
                    pass
        assert api.credentials == ["Bearer tk_denied"]
        assert api.terminations == []


@pytest.mark.asyncio
class TestReuse:
    async def test_cache_uses_resolved_parameters_not_env_order(self, api: TenkiApi, context: Context) -> None:
        context.variables.update({"key": "tk_first", "env": {"A": "1", "B": "2"}})
        async with TenkiEnvironment(
            api_key=Variable("key"), api_url=api.url, workspace_id="workspace-1", env_vars=Variable("env")
        ) as factory:
            async with factory.open(context) as first:
                await first.put_file(PurePosixPath("note.txt"), b"ok")
            context.variables["key"] = "tk_second"
            async with factory.open(context) as second:
                assert second is not first
            context.variables.update({"key": "tk_first", "env": {"B": "2", "A": "1"}})
            async with factory.open(context) as reused:
                assert reused is first
                await reused.remove_file(PurePosixPath("note.txt"))
            assert api.terminations == []
        await factory.aclose()
        assert first.closed and second.closed
        assert api.credentials == ["Bearer tk_first", "Bearer tk_second"]
        assert api.writes == [{"session_id": "sb-1", "path": "/home/tenki/note.txt", "content": "b2s="}]
        assert api.removes == [{"session_id": "sb-1", "path": "/home/tenki/note.txt"}]
        assert api.terminations == ["sb-1", "sb-2"]

    async def test_closed_session_is_replaced(self, api: TenkiApi) -> None:
        async with TenkiEnvironment(api_key="tk_test", api_url=api.url) as factory:
            async with factory.open() as first:
                await first.aclose()
            async with factory.open() as replacement:
                assert replacement is not first and not replacement.closed
                assert api.terminations == ["sb-1"]
        assert api.terminations == ["sb-1", "sb-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "argv", "stdout", "stderr", "status", "expected"),
    [
        (
            ToolCallEvent(name="run_code", arguments='{"code":"print(42)","language":"python"}'),
            ["python3", "-c", "print(42)"],
            b"42\n",
            b"",
            0,
            "42",
        ),
        (
            ToolCallEvent(name="run_shell_command", arguments='{"command":"cat missing"}'),
            ["sh", "-c", "cat missing"],
            b"",
            b"not found\n",
            1,
            "not found\n[exit code: 1]",
        ),
    ],
    ids=["python3", "shell-failure"],
)
async def test_agent_receives_tenki_result(
    api: TenkiApi,
    context: Context,
    call: ToolCallEvent,
    argv: list[str],
    stdout: bytes,
    stderr: bytes,
    status: int,
    expected: str,
) -> None:
    api.stdout, api.stderr, api.exit = stdout, stderr, {"exit_code": status}
    config = TrackingConfig(TestConfig(call, "done"))
    async with TenkiEnvironment(api_key=Variable("key"), api_url=api.url, workdir="/srv") as factory:
        code, shell = SandboxCodeTool(factory.code_environment()), SandboxShellTool(factory)
        schemas = (*await code.schemas(context), *await shell.schemas(context))
        agent = Agent("tester", config=config, tools=[code, shell])
        reply = await agent.ask("Run it", variables={"key": "tk_agent"})

    assert reply.body == "done"
    first, follow_up = config.calls
    assert first.tools == follow_up.tools == schemas
    assert first.messages == (ModelRequest([TextInput("Run it")]),)
    assert_tool_round(first, follow_up, call, expected)
    assert api.credentials == ["Bearer tk_agent"]
    assert api.commands == [
        {"session_id": "sb-1", "cwd": "/srv", "cmd": argv, "stream_stdin": True, "timeout_ms": 60000}
    ]
    assert api.terminations == ["sb-1"]
