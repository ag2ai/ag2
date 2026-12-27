# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

pytest.importorskip("aiohttp")

from e2b import InvalidArgumentException, SandboxException

from ag2 import Agent, Context, Variable
from ag2.events import (
    ModelRequest,
    TextInput,
    ToolCallEvent,
)
from ag2.extensions.e2b import E2BEnvironment
from ag2.extensions.e2b.sandbox import E2BSandbox
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import SandboxCodeTool, SandboxShellTool
from ag2.tools.sandbox import ExecResult
from test.extensions._helpers import assert_tool_round

from ._helpers import E2BApi, command_output, error, process
from ._helpers import api as api


@pytest.mark.asyncio
class TestOpen:
    async def test_open_reuses_sandbox_until_environment_close(self, api: E2BApi) -> None:
        async with E2BEnvironment(
            api_key="dummy",
            template="custom",
            env_vars={"A": "1"},
            sandbox_timeout=600,
            create_options={**api.options, "allow_internet_access": False},
        ) as factory:
            async with factory.open() as first:
                assert isinstance(first, E2BSandbox)
            async with factory.open() as second:
                assert second is first
                assert second.sandbox_id == "sbx-1"
            assert api.deletes == []
        await factory.aclose()
        assert first.closed and first.sandbox_id is None
        assert api.creates == [
            (
                "dummy",
                {
                    "templateID": "custom",
                    "timeout": 600,
                    "metadata": {},
                    "envVars": {"A": "1"},
                    "allow_internet_access": False,
                },
            )
        ]
        assert api.deletes == [("dummy", "sbx-1")]

    async def test_cache_uses_resolved_parameters_and_replaces_closed_sandbox(
        self, api: E2BApi, context: Context
    ) -> None:
        context.variables.update(key="tenant-a", template="tenant-tpl", env={"A": "1", "B": "2"})
        async with E2BEnvironment(
            api_key=Variable("key"), template=Variable("template"), env_vars=Variable("env"), create_options=api.options
        ) as factory:
            async with factory.open(context) as first:
                assert first.sandbox_id == "sbx-1"
            context.variables["env"] = {"B": "2", "A": "1"}
            async with factory.open(context) as reused:
                assert reused is first
            context.variables["key"] = "tenant-b"
            async with factory.open(context) as second:
                assert second.sandbox_id == "sbx-2"
                await second.aclose()
            async with factory.open(context) as replacement:
                assert replacement.sandbox_id == "sbx-3"
        body = {"templateID": "tenant-tpl", "timeout": 300, "envVars": {"A": "1", "B": "2"}, "metadata": {}}
        assert api.creates == [("tenant-a", body), ("tenant-b", body), ("tenant-b", body)]
        assert api.deletes == [("tenant-b", "sbx-2"), ("tenant-a", "sbx-1"), ("tenant-b", "sbx-3")]

    async def test_missing_variable(self, api: E2BApi, context: Context) -> None:
        async with E2BEnvironment(
            api_key="dummy", template=Variable("tenant_template"), create_options=api.options
        ) as factory:
            with pytest.raises(KeyError, match="tenant_template"):
                async with factory.open(context):
                    pytest.fail("opened without the tenant template")
        assert api.creates == []

    async def test_unresolved_template_is_rejected_before_creation(self, api: E2BApi, context: Context) -> None:
        context.variables["template"] = Variable("unresolved")
        async with E2BEnvironment(
            api_key="dummy", template=Variable("template"), create_options=api.options
        ) as factory:
            with pytest.raises(RuntimeError, match="Variable"):
                async with factory.open(context):
                    pytest.fail("opened with an unresolved template")
        assert api.creates == []

    async def test_variable_without_context(self, api: E2BApi) -> None:
        async with E2BEnvironment(api_key=Variable("key"), create_options=api.options) as factory:
            with pytest.raises(RuntimeError, match="Variable but no Context"):
                async with factory.open():
                    pytest.fail("opened without a context")
        assert api.creates == []

    async def test_failed_creation_is_retried(self, api: E2BApi) -> None:
        api.replies["/v2/sandboxes"] = [error(403, "quota exceeded")]
        async with E2BEnvironment(api_key="dummy", create_options=api.options) as factory:
            with pytest.raises(SandboxException, match="quota exceeded"):
                async with factory.open():
                    pytest.fail("unexpected success")
            assert api.directories == []
            assert api.deletes == []
            async with factory.open() as sandbox:
                assert sandbox.sandbox_id == "sbx-2"
        assert len(api.creates) == 2
        assert api.deletes == [("dummy", "sbx-2")]


async def run_ls(factory: E2BEnvironment) -> ExecResult:
    async with factory.open() as sandbox:
        return await sandbox.exec(["ls"])


@pytest.mark.asyncio
class TestLifecycle:
    @pytest.mark.parametrize("setup_fails", [False, True])
    async def test_close_retries_failed_kill(self, api: E2BApi, setup_fails: bool) -> None:
        api.replies["/sandboxes/sbx-1"] = [error(500, "unavailable")]
        async with E2BEnvironment(api_key="dummy", create_options=api.options) as factory:
            if setup_fails:
                api.replies["/filesystem.Filesystem/MakeDir"] = [error(400, "read-only", code="invalid_argument")]
                with pytest.raises(InvalidArgumentException, match="read-only"):
                    await run_ls(factory)
            else:
                assert await run_ls(factory) == ExecResult("ok", 0)
                await factory.aclose()
            assert api.deletes == [("dummy", "sbx-1")]
        await factory.aclose()
        assert api.deletes == [("dummy", "sbx-1")] * 2

    async def test_no_replacement_while_failed_setup_is_alive(self, api: E2BApi) -> None:
        api.replies["/filesystem.Filesystem/MakeDir"] = [error(400, "read-only", code="invalid_argument")]
        api.replies["/sandboxes/sbx-1"] = [error(500, "unavailable"), error(500, "unavailable")]
        async with E2BEnvironment(api_key="dummy", create_options=api.options) as factory:
            with pytest.raises(InvalidArgumentException, match="read-only"):
                await run_ls(factory)
            with pytest.raises(RuntimeError, match="could not be killed"):
                await run_ls(factory)
            assert len(api.creates) == 1
            assert api.commands == []
            async with factory.open() as fresh:
                assert fresh.sandbox_id == "sbx-2"
        assert api.deletes == [("dummy", "sbx-1")] * 3 + [("dummy", "sbx-2")]

    async def test_cancelling_a_waiter_leaves_the_creator_running(self, api: E2BApi) -> None:
        gate = api.pause_next("/v2/sandboxes")
        async with E2BEnvironment(api_key="dummy", create_options=api.options) as factory:
            creating = asyncio.create_task(run_ls(factory))
            await gate.wait_until_running()
            waiting = asyncio.create_task(run_ls(factory))
            await asyncio.sleep(0)  # Let the waiter enter open() while creation is blocked.
            waiting.cancel()
            gate.release()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert await creating == ExecResult("ok", 0)
            assert api.deletes == []
        assert len(api.creates) == 1
        assert api.commands == [process("ls")]
        assert api.deletes == [("dummy", "sbx-1")]

    async def test_cancelled_close_retries_interrupted_and_remaining_sandboxes(
        self, api: E2BApi, context: Context
    ) -> None:
        gate = api.pause_next("/sandboxes/sbx-1")
        async with E2BEnvironment(api_key=Variable("key"), create_options=api.options) as factory:
            for key in ("tenant-a", "tenant-b"):
                context.variables["key"] = key
                async with factory.open(context):
                    pass
            closing = asyncio.create_task(factory.aclose())
            await gate.wait_until_running()
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
            gate.release()
            assert api.deletes == [("tenant-a", "sbx-1")]
        assert api.deletes == [("tenant-a", "sbx-1"), ("tenant-a", "sbx-1"), ("tenant-b", "sbx-2")]


@pytest.mark.asyncio
async def test_agent_code_and_shell_share_a_sandbox(api: E2BApi, context: Context) -> None:
    api.replies["/process.Process/Start"] = [command_output(b"ok\n"), command_output(b"", b"missing\n", 2)]
    python = ToolCallEvent("run_code", arguments='{"code":"print(\'ok\')","language":"python"}')
    listing = ToolCallEvent("run_shell_command", arguments='{"command":"ls missing"}')
    config = TrackingConfig(TestConfig(python, listing, "done"))
    async with E2BEnvironment(api_key=Variable("key"), create_options=api.options) as factory:
        code, shell = SandboxCodeTool(factory), SandboxShellTool(factory)
        schemas = (*await code.schemas(context), *await shell.schemas(context))
        agent = Agent("tester", config=config, tools=[code, shell])
        reply = await agent.ask("Run both", variables={"key": "agent-key"})

    assert reply.body == "done"
    first, second, last = config.calls
    assert first.tools == second.tools == last.tools == schemas
    assert first.messages == (ModelRequest([TextInput("Run both")]),)
    for before, after, call, output in (
        (first, second, python, "ok"),
        (second, last, listing, "missing\n[exit code: 2]"),
    ):
        assert_tool_round(before, after, call, output)
    assert api.commands == [process("python -c 'print('\"'\"'ok'\"'\"')'"), process("sh -c 'ls missing'")]
    assert len(api.creates) == 1
    assert api.deletes == [("agent-key", "sbx-1")]
