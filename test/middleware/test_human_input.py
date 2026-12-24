# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, Context
from ag2.events import BaseEvent, HumanInputRequest, HumanMessage, ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.hitl import HumanHook
from ag2.middleware import BaseMiddleware, HumanInputHook, Middleware
from ag2.testing import TestConfig, TrackingConfig
from test._helpers import ScriptedHuman


async def ask_user(context: Context) -> str:
    return await context.input("Question", timeout=1)


class TagInput(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, tag: str) -> None:
        super().__init__(event, context)
        self.tag = tag

    async def on_human_input(
        self, call_next: HumanInputHook, event: HumanInputRequest, context: Context
    ) -> HumanMessage:
        request = HumanInputRequest(event.content + self.tag, id=event.id)
        reply = await call_next(request, context)
        return HumanMessage(reply.content + self.tag, parent_id=reply.parent_id)


class InterceptInput(BaseMiddleware):
    async def on_human_input(
        self, call_next: HumanInputHook, event: HumanInputRequest, context: Context
    ) -> HumanMessage:
        return HumanMessage(f"Intercepted: {event.content}", parent_id=event.id)


async def async_answer(request: HumanInputRequest) -> str:
    return "async answer"


@pytest.fixture
def call() -> ToolCallEvent:
    return ToolCallEvent("ask_user")


@pytest.fixture
def config(call: ToolCallEvent) -> TrackingConfig:
    return TrackingConfig(TestConfig(call, "done"))


@pytest.mark.asyncio
class TestHumanInputMiddleware:
    @pytest.mark.parametrize("tags", ["a", "abc"])
    async def test_hooks_transform_the_question_then_unwind_around_the_answer(
        self, call: ToolCallEvent, config: TrackingConfig, tags: str
    ) -> None:
        questions: list[str] = []

        def answer(request: HumanInputRequest) -> HumanMessage:
            questions.append(request.content)
            return HumanMessage("answer")

        agent = Agent(
            "test",
            config=config,
            tools=[ask_user],
            hitl_hook=answer,
            middleware=[Middleware(TagInput, tag=tag) for tag in tags],
        )
        await agent.ask("Go")

        assert questions == ["Question" + tags]
        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "answer" + tags[::-1])])

    async def test_short_circuit_skips_human(self, call: ToolCallEvent, config: TrackingConfig) -> None:
        human = ScriptedHuman("answer")
        agent = Agent("test", config=config, tools=[ask_user], hitl_hook=human, middleware=[InterceptInput])
        await agent.ask("Go")

        assert human.questions == 0
        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "Intercepted: Question")])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_hook", "ask_hook", "expected"),
    [
        (lambda event: "raw answer", None, "raw answer"),
        (async_answer, None, "async answer"),
        (None, lambda event: "ask-level", "ask-level"),
        (lambda event: "agent-level", lambda event: "ask-level", "ask-level"),
    ],
)
async def test_raw_answers_and_per_ask_precedence(
    call: ToolCallEvent, config: TrackingConfig, agent_hook: HumanHook | None, ask_hook: HumanHook | None, expected: str
) -> None:
    agent = Agent("test", config=config, tools=[ask_user], hitl_hook=agent_hook)
    await agent.ask("Go", hitl_hook=ask_hook)

    _, follow_up = config.calls
    assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])
