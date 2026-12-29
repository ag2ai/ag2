# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, Context, Variable
from ag2.events import (
    ModelRequest,
    TextInput,
    ToolCallEvent,
)
from ag2.extensions.docker import DockerEnvironment
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import SandboxShellTool
from ag2.tools.sandbox.adapter import ShellAdapter
from ag2.tools.types import FunctionToolSchema
from test.extensions._helpers import assert_tool_round
from test.extensions.docker._engine import Engine


@pytest.mark.asyncio
class TestShellAdapterOverDocker:
    @pytest.mark.parametrize(
        ("allowed", "blocked", "command"),
        [(["echo"], None, "touch file.txt"), (None, ["rm -rf"], "rm -rf /workspace")],
    )
    async def test_policy_denies_before_open(
        self, engine: Engine, allowed: list[str] | None, blocked: list[str] | None, command: str
    ) -> None:
        async with DockerEnvironment() as factory:
            shell = ShellAdapter(factory, allowed=allowed, blocked=blocked)
            assert await shell.run(command) == f"Command not allowed: {command!r}"
        assert engine.creates == []
        assert engine.commands == []

    async def test_uses_context_and_formats_nonzero_exit(self, engine: Engine, context: Context) -> None:
        async with DockerEnvironment(image=Variable("tenant_image")) as factory:
            shell = ShellAdapter(factory)
            with pytest.raises(KeyError, match="tenant_image"):
                await shell.run("echo hi", context=context)
            context.variables["tenant_image"] = "python:3.11-slim"
            engine.stdout = b"hello\n"
            assert await shell.run("echo hello", context=context) == "hello"
            engine.stdout, engine.stderr, engine.exit_code = b"", b"nope\n", 7
            assert await shell.run("exit 7", context=context) == "nope\n[exit code: 7]"
        assert engine.creates == [IsPartialDict({"Image": "python:3.11-slim"})]
        assert engine.commands == [
            IsPartialDict({"Cmd": ["sh", "-c", "echo hello"]}),
            IsPartialDict({"Cmd": ["sh", "-c", "exit 7"]}),
        ]
        assert engine.stops == [("c1", "1")]


@pytest.mark.asyncio
async def test_agent_runs_restricted_shell_with_tenant_image(engine: Engine, context: Context) -> None:
    engine.stdout = b"hello world\n"
    call = ToolCallEvent("run_shell_command", arguments=json.dumps({"command": 'echo "hello world"'}))
    config = TrackingConfig(TestConfig(call, "done"))
    async with DockerEnvironment(image=Variable("tenant_image")) as factory:
        tool = SandboxShellTool(factory, allowed=["echo"])
        [schema] = await tool.schemas(context)
        assert isinstance(schema, FunctionToolSchema)
        assert schema.function.name == call.name
        assert schema.function.parameters == IsPartialDict({
            "type": "object",
            "properties": {"command": IsPartialDict({"type": "string"})},
            "required": ["command"],
        })
        agent = Agent("tester", config=config, tools=[tool])
        reply = await agent.ask("Run it", variables={"tenant_image": "alpine:3"})

    assert reply.body == "done"
    first, follow_up = config.calls
    assert first.tools == follow_up.tools == (schema,)
    assert first.messages == (ModelRequest([TextInput("Run it")]),)
    assert_tool_round(first, follow_up, call, "hello world")
    assert engine.creates == [IsPartialDict({"Image": "alpine:3"})]
    assert engine.commands == [IsPartialDict({"Cmd": ["echo", "hello world"]})]
    assert engine.stops == [("c1", "1")]
