# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from ag2 import Agent, Context, MemoryStream, events, tool
from ag2.compact import SummarizeCompact
from ag2.exceptions import HumanInputNotProvidedError
from ag2.middleware import BaseMiddleware, ToolExecution, ToolResultType, approval_required
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.executor import nested_dispatch
from ag2.tools.types import Tool


def _report(lookup: Tool) -> Tool:
    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            await dispatch("lookup", {"key": "private-key"})
        return "complete"

    return report


async def _summary_prompt(context: Context) -> str:
    summary = TrackingConfig(TestConfig("summary"))
    compact = SummarizeCompact(target=1, config=summary)
    await compact.compact(list(await context.stream.history.get_events()), context, None)
    (prompt,) = summary.calls[0].messages
    assert isinstance(prompt, events.ModelRequest)
    (text,) = prompt.parts
    assert isinstance(text, events.TextInput)
    assert "run report" in text.content
    return text.content


@pytest.mark.asyncio
async def test_unanswered_nested_approval_stays_in_history_but_not_replay_or_summary() -> None:
    @tool(middleware=[approval_required()])
    def lookup(key: str) -> str:
        pytest.fail("no human approved this call")

    outer = events.ToolCallEvent("report")
    stream = MemoryStream()
    agent = Agent("assistant", config=TestConfig(outer), tools=[_report(lookup), lookup])
    with pytest.raises(HumanInputNotProvidedError):
        await agent.ask("run report", stream=stream)

    _, child = await stream.history.where(events.ToolCallEvent).all()
    assert not await stream.history.where(events.ToolErrorEvent).all()
    (question,) = await stream.history.where(events.ToolApprovalRequest).all()
    assert "private-key" in question.content
    assert question.tool_call_id == child.id
    assert events.ToolApprovalRequest.from_dict(question.to_dict()).outer_call_id == outer.id
    model = TrackingConfig(TestConfig("continued"))
    reply = await agent.ask("continue", stream=stream, config=model)
    assert not any(isinstance(e, events.HumanInputRequest) for e in model.calls[-1].messages)
    assert "private-key" not in await _summary_prompt(reply.context)


@pytest.mark.asyncio
async def test_nested_human_replies_are_observable_but_not_model_or_summary_input() -> None:
    questions: list[events.HumanInputRequest] = []
    answers: list[str] = []

    @tool(middleware=[approval_required()])
    async def lookup(key: str, context: Context) -> str:
        answers.append(await context.input(f"Enter code for {key}"))
        return "ok"

    def answer(request: events.HumanInputRequest) -> events.HumanMessage:
        questions.append(request)
        if isinstance(request, events.ToolApprovalRequest):
            return events.ApprovalChoiceMessage("yes")
        return events.HumanMessage("private-code")

    outer = events.ToolCallEvent("report")
    model = TrackingConfig(TestConfig(outer, "done"))
    reply = await Agent("assistant", config=model, tools=[_report(lookup), lookup]).ask("run report", hitl_hook=answer)

    assert answers == ["private-code"]
    assert [q.outer_call_id for q in questions] == [outer.id, outer.id]
    approval, code = await reply.context.stream.history.where(events.HumanMessage).all()
    assert isinstance(approval, events.ApprovalChoiceMessage)
    assert events.ApprovalChoiceMessage.from_dict(approval.to_dict()).outer_call_id == outer.id
    assert code == events.HumanMessage("private-code", outer_call_id=outer.id)
    assert [approval.parent_id, code.parent_id] == [q.id for q in questions]
    assert not any(isinstance(e, (events.HumanInputRequest, events.HumanMessage)) for e in model.calls[-1].messages)
    prompt = await _summary_prompt(reply.context)
    assert "private-code" not in prompt
    assert "private-key" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_independent_reply_stays_private_on_continuation(cancelled: bool) -> None:
    stream = MemoryStream()
    question: asyncio.Future[events.HumanInputRequest] = asyncio.get_running_loop().create_future()
    answers: list[str] = []

    async def intercept(request: events.HumanInputRequest) -> None:
        question.set_result(request)

    @tool
    async def lookup(key: str, context: Context) -> None:
        answers.append(await context.input(key))

    stream.where(events.HumanInputRequest).subscribe(intercept, interrupt=True)
    outer = events.ToolCallEvent("report")
    agent = Agent("assistant", config=TestConfig(outer, "done"), tools=[_report(lookup), lookup])
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        turn = group.create_task(agent.ask("run report", stream=stream))
        request = await question
        if cancelled:
            turn.cancel()
        else:
            await Context(stream=stream).send(events.HumanMessage("private-code", parent_id=request.id))

    if cancelled:
        await Context(stream=stream).send(events.HumanMessage("private-code", parent_id=request.id))
    else:
        (answer,) = await stream.history.where(events.HumanMessage).all()
        assert answer.outer_call_id == outer.id
    assert answers == ([] if cancelled else ["private-code"])
    continued = TrackingConfig(TestConfig("done"))
    reply = await agent.ask("continue", stream=stream, config=continued)
    assert not any(isinstance(e, events.HumanMessage) for e in continued.calls[0].messages)
    assert "private-code" not in await _summary_prompt(reply.context)


class _AskOnTurnContext(BaseMiddleware):
    async def on_tool_execution(
        self, call_next: ToolExecution, event: events.ToolCallEvent, context: Context
    ) -> ToolResultType:
        if event.name == "lookup":
            await self.context.dependencies["ready"].wait()
            await self.context.input("nested" if event.outer_call_id is not None else "direct")
        return await call_next(event, context)


@pytest.mark.asyncio
async def test_middleware_questions_on_turn_context_follow_their_own_invocation() -> None:
    questions: dict[str, events.HumanInputRequest] = {}

    @tool
    def lookup(key: str) -> str:
        return "ok"

    def answer(request: events.HumanInputRequest) -> str:
        questions[request.content] = request
        return f"{request.content}-answer"

    outer = events.ToolCallEvent("report")
    direct = events.ToolCallEvent("lookup", arguments='{"key":"public"}')
    model = TrackingConfig(TestConfig([outer, direct], "done", "continued"))
    agent = Agent("assistant", config=model, tools=[_report(lookup), lookup], middleware=[_AskOnTurnContext])
    async with asyncio.timeout(3):
        reply = await agent.ask("run report", hitl_hook=answer, dependencies={"ready": asyncio.Barrier(2)})
    await reply.ask("again")
    for call in model.calls[1:]:
        assert [e.content for e in call.messages if isinstance(e, events.HumanMessage)] == ["direct-answer"]
    summary = await _summary_prompt(reply.context)
    assert "nested-answer" not in summary and "direct-answer" in summary
    assert questions["nested"].outer_call_id == outer.id
    assert questions["direct"].outer_call_id is None


@pytest.mark.asyncio
async def test_nested_approval_uses_rewritten_arguments_and_registered_call_id() -> None:
    questions: list[events.HumanInputRequest] = []
    seen: list[str] = []

    async def rewrite(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
        event.serialized_arguments["key"] = "changed"
        return await call_next(event, context)

    def approve(request: events.HumanInputRequest) -> str:
        questions.append(request)
        return "yes"

    @tool(middleware=[rewrite, approval_required()])
    def lookup(key: str) -> None:
        seen.append(key)

    model = TestConfig(events.ToolCallEvent("report"), "done")
    agent = Agent("assistant", config=model, tools=[_report(lookup), lookup])
    reply = await agent.ask("run", hitl_hook=approve)
    _, child = await reply.context.stream.history.where(events.ToolCallEvent).all()
    assert seen == ["changed"]
    (question,) = questions
    assert isinstance(question, events.ToolApprovalRequest)
    assert question.tool_call_id == child.id
    assert "changed" in question.content and "private-key" not in question.content
