# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import pytest

from ag2 import Agent, Context
from ag2.events import BaseEvent, Condition, HumanInputRequest, HumanMessage, ModelRequest, ModelResponse, ToolCallEvent
from ag2.middleware import (
    AgentTurn,
    BaseMiddleware,
    ConditionalMiddleware,
    HumanInputHook,
    LLMCall,
    Middleware,
    ToolExecution,
    ToolResultType,
)
from ag2.testing import TestConfig
from test._helpers import ScriptedHuman


class RecordHooks(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, calls: list[str]) -> None:
        super().__init__(event, context)
        self.calls = calls

    async def on_turn(self, call_next: AgentTurn, event: BaseEvent, context: Context) -> ModelResponse:
        self.calls.append("turn")
        return await call_next(event, context)

    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        self.calls.append(event.name)
        return await call_next(event, context)

    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        self.calls.append("llm")
        return await call_next(events, context)

    async def on_human_input(
        self, call_next: HumanInputHook, event: HumanInputRequest, context: Context
    ) -> HumanMessage:
        self.calls.append(event.content)
        return await call_next(event, context)


async def deploy(context: Context) -> str:
    return await context.input("Approve?", timeout=1)


@pytest.mark.asyncio
class TestConditionalMiddleware:
    @pytest.mark.parametrize(
        ("condition", "expected"),
        [
            (ToolCallEvent.name == "deploy", ["deploy"]),
            (ToolCallEvent.name == "other", []),
            (ToolCallEvent, ["deploy"]),
            (HumanInputRequest, ["Approve?"]),
            (BaseEvent, ["turn", "llm", "deploy", "Approve?", "llm"]),
            (ModelRequest, ["turn", "llm", "llm"]),
            (~(ToolCallEvent.name == "deploy"), ["turn", "llm", "Approve?", "llm"]),
        ],
    )
    async def test_filters_each_hook_without_stopping_the_turn(
        self, condition: Condition | type[BaseEvent], expected: list[str]
    ) -> None:
        calls: list[str] = []
        human = ScriptedHuman("yes")
        agent = Agent(
            "test",
            config=TestConfig(ToolCallEvent("deploy"), "done"),
            tools=[deploy],
            hitl_hook=human,
            middleware=[ConditionalMiddleware(Middleware(RecordHooks, calls=calls), condition)],
        )

        reply = await agent.ask("Go")

        assert reply.body == "done"
        assert human.questions == 1
        assert calls == expected

    async def test_composed_condition_filters_parallel_calls_individually(self) -> None:
        calls: list[str] = []
        condition = (ToolCallEvent.name == "a") | (ToolCallEvent.name == "b")
        agent = Agent(
            "test",
            config=TestConfig([ToolCallEvent(name) for name in "abc"], "done"),
            middleware=[ConditionalMiddleware(Middleware(RecordHooks, calls=calls), condition)],
        )
        for name in "abc":
            agent.tool(name=name)(lambda: "ok")

        await agent.ask("Go")

        assert sorted(calls) == ["a", "b"]
