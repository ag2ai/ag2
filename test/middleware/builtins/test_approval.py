# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from ag2 import Agent, Context, tool
from ag2.events import (
    HumanInputRequest,
    HumanMessage,
    ToolApprovalRequest,
    ToolCallEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.middleware import approval_required
from ag2.testing import TestConfig, TrackingConfig
from test._helpers import ScriptedHuman


@pytest.mark.asyncio
class TestApproval:
    @pytest.mark.parametrize("allow_always", [True, False], ids=["default", "no-always"])
    @pytest.mark.parametrize("answer", ["y", "Y", "yes", "Yes", "YES", "1", "n", "no", "always"])
    async def test_approval_decides_whether_the_tool_runs(self, answer: str, allow_always: bool) -> None:
        runs: list[int] = []
        prompts: list[str] = []

        def respond(request: HumanInputRequest) -> str:
            prompts.append(request.content)
            return answer

        guard = approval_required() if allow_always else approval_required(allow_always=False)

        @tool(middleware=[guard])
        def calculator(a: int, b: int) -> str:
            runs.append(a + b)
            return str(a + b)

        call = ToolCallEvent("calculator", arguments='{"a": 1, "b": 2}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("test", config=config, tools=[calculator], hitl_hook=respond)
        await agent.ask("Calculate")

        [prompt] = prompts
        assert '`calculator`, {"a": 1, "b": 2}' in prompt
        assert ("Always" in prompt) is allow_always
        denied = answer in ("n", "no") or (answer == "always" and not allow_always)
        assert runs == ([] if denied else [3])
        _, follow_up = config.calls
        expected = "User denied the tool call request" if denied else "3"
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])

    async def test_custom_prompt_timeout_and_denial(self) -> None:
        requests: list[HumanInputRequest] = []

        def deny(request: HumanInputRequest) -> str:
            requests.append(request)
            return "no"

        guard = approval_required("Approve {tool_name} with {tool_arguments}?", denied_message="Rejected", timeout=60)

        @tool(middleware=[guard])
        def calculator(a: int, b: int) -> int:
            pytest.fail("denied tool must not run")

        call = ToolCallEvent("calculator", arguments='{"a": 1, "b": 2}')
        config = TrackingConfig(TestConfig(call, "done"))
        await Agent("test", config=config, tools=[calculator], hitl_hook=deny).ask("Calculate")

        [request] = requests
        assert isinstance(request, ToolApprovalRequest)
        assert request.content == 'Approve calculator with {"a": 1, "b": 2}?'
        assert request.tool_call_id == call.id
        assert request.timeout == 60
        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "Rejected")])


@pytest.mark.asyncio
class TestAlways:
    async def test_calls_without_a_source_are_granted_by_name_without_mutating_previous_grants(
        self, context: Context
    ) -> None:
        questions: list[str] = []
        executed: list[str] = []

        async def approve(request: ToolApprovalRequest) -> None:
            questions.append(request.content)
            await context.send(HumanMessage("always", parent_id=request.id))

        async def execute(call: ToolCallEvent, ctx: Context) -> ToolResultEvent:
            executed.append(call.name)
            return ToolResultEvent.from_call(call, "ok")

        context.stream.where(ToolApprovalRequest).subscribe(approve)
        guard = approval_required("{tool_name}", timeout=1)
        await guard(execute, ToolCallEvent("first"), context)
        # A shallow snapshot must not gain the second grant by aliasing the first.
        previous = Context(stream=context.stream, variables=dict(context.variables))
        await guard(execute, ToolCallEvent("second"), context)
        await guard(execute, ToolCallEvent("first"), context)
        await guard(execute, ToolCallEvent("second"), context)
        assert questions == ["first", "second"]

        await guard(execute, ToolCallEvent("first"), previous)
        await guard(execute, ToolCallEvent("second"), previous)
        assert questions == ["first", "second", "second"]
        assert executed == ["first", "second"] * 3

    @pytest.mark.parametrize("shared_hook", [False, True])
    async def test_does_not_approve_another_tool_of_the_same_name(self, shared_hook: bool) -> None:
        runs: list[str] = []
        guard = approval_required()

        @tool(name="deploy", middleware=[guard])
        def local() -> str:
            runs.append("local")
            return "deployed"

        @tool(name="deploy", middleware=[guard if shared_hook else approval_required()])
        def other() -> str:
            runs.append("other")
            return "deployed"

        agent = Agent(
            "test", tools=[other], config=TestConfig(ToolCallEvent("deploy"), "done", ToolCallEvent("deploy"), "done")
        )
        human = ScriptedHuman("always")
        reply = await agent.ask("Deploy", tools=[local], hitl_hook=human)
        human.answer = "n"
        await reply.ask("Deploy again", hitl_hook=human)

        assert runs == ["local"]
        assert human.questions == 2

    @pytest.mark.parametrize("restart", [False, True])
    async def test_approval_survives_later_turns_and_rebuilding_from_stored_variables(self, restart: bool) -> None:
        runs: list[str] = []

        def deploy() -> str:
            runs.append("deploy")
            return f"deployment {len(runs)}"

        first, second = ToolCallEvent("deploy"), ToolCallEvent("deploy")
        human = ScriptedHuman("always")
        config = TrackingConfig(TestConfig(first, "done", second, "done"))
        agent = Agent("test", tools=[tool(deploy, middleware=[approval_required()])], config=config)
        reply = await agent.ask("Deploy", hitl_hook=human)
        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(first, "deployment 1")])

        human.answer = "n"
        if restart:
            stored = json.loads(json.dumps(reply.context.variables))
            config = TrackingConfig(TestConfig(second, "done"))
            rebuilt = Agent("test", tools=[tool(deploy, middleware=[approval_required()])], config=config)
            await rebuilt.ask("Deploy again", variables=stored, hitl_hook=human)
        else:
            await reply.ask("Deploy again", hitl_hook=human)

        assert human.questions == 1
        assert runs == ["deploy", "deploy"]
        follow_up = config.calls[-1]
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(second, "deployment 2")])
