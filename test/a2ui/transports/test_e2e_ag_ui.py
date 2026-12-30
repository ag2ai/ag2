# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end A2UI-over-AG-UI turns through ``A2UIServer(transport=AgUiTransport())``.

The agent's validated A2UI messages must reach the wire as a single AG-UI
``ActivitySnapshotEvent`` with ``activity_type="a2ui-surface"`` and the
operations under ``content["a2ui_operations"]`` — the exact contract
CopilotKit's ``@copilotkit/a2ui-renderer`` consumes.
"""

import json
from typing import Annotated

import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("ag_ui")
pytest.importorskip("starlette")
from ag_ui.core import AssistantMessage, FunctionCall, RunAgentInput, ToolCall, ToolMessage, UserMessage
from ag_ui.core import Context as AGUIContext

from ag2 import Agent, Context, Depends, ToolResult
from ag2.a2ui import A2UIAction, A2UIServer, a2ui_action
from ag2.a2ui._types import JsonObject, JsonValue, UpdateDataModelMessage
from ag2.a2ui.transports import AgUiTransport
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultsEvent,
    Usage,
)
from ag2.middleware import AgentTurn, BaseMiddleware
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.executor import nested_dispatch
from test.ag_ui.harness import every, only, types_of
from test.ag_ui.serving import post_run

from .._helpers import A2UI_RESPONSE, CATALOG, rest_client

pytestmark = pytest.mark.asyncio


def _run_input(
    content: str | None = None, *, forwarded_props: JsonObject | None = None, context: list[AGUIContext] | None = None
) -> JsonObject:
    """An AG-UI run with a user message or a forwarded renderer event."""
    return RunAgentInput.model_validate({
        "thread_id": "t1",
        "run_id": "r1" if content is not None else "r2",
        "state": {},
        "messages": [{"id": "m1", "role": "user", "content": content}] if content is not None else [],
        "tools": [],
        "context": context or [],
        "forwarded_props": forwarded_props or {},
    }).model_dump(by_alias=True)


def _click_input(name: str, context: JsonObject) -> JsonObject:
    """A CopilotKit button click in ``forwardedProps.a2uiAction``."""
    return _run_input(
        forwarded_props={
            "a2uiAction": {
                "userAction": {"name": name, "surfaceId": "s1", "sourceComponentId": "btn", "context": context},
            },
        }
    )


async def test_single_turn_emits_text_then_activity_snapshot() -> None:
    server = A2UIServer(Agent(name="ui", config=TestConfig(A2UI_RESPONSE)), transport=AgUiTransport())

    events = await post_run(server, _run_input("show ui"))

    types = types_of(events)
    assert types[0] == "RUN_STARTED"
    assert types[-1] == "RUN_FINISHED"
    assert "RUN_ERROR" not in types

    # Prose comes from the final message, with no raw A2UI tags leaking into the text.
    text = only(events, "TEXT_MESSAGE_CHUNK")
    assert text["delta"] == "Here is your UI."
    assert "<a2ui-json>" not in text["delta"]
    assert only(events, "ACTIVITY_SNAPSHOT") == IsPartialDict({
        "activityType": "a2ui-surface",
        "content": {"a2ui_operations": [IsPartialDict({"createSurface": {"surfaceId": "s1", "catalogId": CATALOG}})]},
    })


async def test_plain_text_emits_no_activity_snapshot() -> None:
    server = A2UIServer(
        Agent(name="ui", config=TestConfig("Just text.")),
        transport=AgUiTransport(),
        validate_responses=False,
    )

    events = await post_run(server, _run_input("hi"))

    assert every(events, "ACTIVITY_SNAPSHOT") == []
    assert only(events, "TEXT_MESSAGE_CHUNK") == IsPartialDict({"delta": "Just text."})


async def test_only_outer_tool_reaches_the_wire_and_client_replay() -> None:
    outer = ToolCallEvent(name="report")
    tracking = TrackingConfig(TestConfig(outer, "Done.", "Next turn.", persistent=True))
    agent = Agent(name="ui", config=tracking)

    @agent.tool
    def lookup(key: str) -> str:
        if key == "private-missing":
            raise ValueError("private error")
        return "private result"

    @agent.tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            row = await dispatch("lookup", {"key": "private-key"})
            missing = await dispatch("lookup", {"key": "private-missing"})
        assert row.result == ToolResult("private result")
        assert isinstance(missing, ToolErrorEvent)
        return "public"

    server = A2UIServer(agent, transport=AgUiTransport(), validate_responses=False)
    incoming = _run_input("Report")
    events = await post_run(server, incoming)

    assert events[-1] == IsPartialDict({"type": "RUN_FINISHED"})
    assert "private" not in json.dumps(events)
    tools = [e for e in events if e["type"].startswith("TOOL_CALL_")]
    assert tools == [
        IsPartialDict({"type": "TOOL_CALL_START", "toolCallId": outer.id, "toolCallName": "report"}),
        IsPartialDict({"type": "TOOL_CALL_ARGS", "toolCallId": outer.id, "delta": "{}"}),
        IsPartialDict({"type": "TOOL_CALL_END", "toolCallId": outer.id}),
        IsPartialDict({"type": "TOOL_CALL_RESULT", "toolCallId": outer.id, "content": "public"}),
    ]

    # The client replays the wire events as ordinary messages, without any nested-call provenance.
    start, args, _, result = tools
    text = only(events, "TEXT_MESSAGE_CHUNK")
    function = FunctionCall(name=start["toolCallName"], arguments=args["delta"])
    replay = RunAgentInput.model_validate(incoming)
    replay.run_id = "r2"
    replay.messages.extend([
        AssistantMessage(id="m2", tool_calls=[ToolCall(id=start["toolCallId"], function=function)]),
        ToolMessage(id=result["messageId"], tool_call_id=result["toolCallId"], content=result["content"]),
        AssistantMessage(id=text["messageId"], content=text["delta"]),
        UserMessage(id="m3", content="Continue"),
    ])
    follow_up = await post_run(server, replay.model_dump(by_alias=True))

    assert follow_up[-1] == IsPartialDict({"type": "RUN_FINISHED"})
    [batch] = [e for e in tracking.calls[-1].messages if isinstance(e, ToolResultsEvent)]
    assert [(r.parent_id, r.name, r.result) for r in batch.results] == [(outer.id, "report", ToolResult("public"))]


async def test_server_serves_turn_over_http() -> None:
    server = A2UIServer(Agent(name="ui", config=TestConfig(A2UI_RESPONSE)), transport=AgUiTransport())

    async with rest_client(server) as client:
        resp = await client.post("/", json=_run_input("show ui"))

    assert resp.status_code == 200
    # The stream must advertise the encoder's content type, not Starlette's text/plain default.
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert '"activityType":"a2ui-surface"' in body
    assert '"a2ui_operations"' in body
    assert '"type":"RUN_FINISHED"' in body


async def test_button_click_in_forwarded_props_executes_server_action() -> None:
    clicked: list[str] = []

    @a2ui_action(description="Add the item to the cart")
    def add_to_basket(good_id: str) -> UpdateDataModelMessage:
        clicked.append(good_id)
        return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}}

    tracking = TrackingConfig(TestConfig("AGENT SHOULD NOT RUN"))
    agent = Agent(name="ui", config=tracking)
    server = A2UIServer(agent, actions=[add_to_basket], transport=AgUiTransport(), validate_responses=False)

    events = await post_run(server, _click_input("add_to_basket", {"good_id": "G1"}))

    assert clicked == ["G1"]
    assert tracking.calls == []
    assert every(events, "TEXT_MESSAGE_CHUNK") == []
    assert only(events, "ACTIVITY_SNAPSHOT") == IsPartialDict({
        "activityType": "a2ui-surface",
        "content": {
            "a2ui_operations": [
                IsPartialDict({"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}})
            ],
        },
    })


_CALL_AGENT_FUNCTION: JsonObject = {
    "version": "1.0",
    "callAgentFunction": {
        "surfaceId": "s1",
        "functionCallId": "fc-1",
        "callFunction": {"@call": "verify_provider", "args": {"provider_id": "PRV-102"}},
    },
}


@pytest.fixture
def provider_action() -> tuple[A2UIAction, list[str]]:
    called: list[str] = []

    @a2ui_action(description="Check a provider")
    def verify_provider(provider_id: str) -> dict[str, bool]:
        called.append(provider_id)
        return {"valid": True}

    return verify_provider, called


@pytest.mark.parametrize("carrier", ["a2uiAction", "a2ui"])
async def test_call_agent_function_in_forwarded_props_is_answered_by_the_server(
    carrier: str, provider_action: tuple[A2UIAction, list[str]]
) -> None:
    verify_provider, called = provider_action
    tracking = TrackingConfig(TestConfig("AGENT SHOULD NOT RUN"))
    server = A2UIServer(
        Agent(name="ui", config=tracking),
        actions=[verify_provider],
        transport=AgUiTransport(),
        protocol_version="v1.0",
        validate_responses=False,
    )
    envelope: JsonValue = _CALL_AGENT_FUNCTION if carrier == "a2uiAction" else [_CALL_AGENT_FUNCTION]

    events = await post_run(server, _run_input(forwarded_props={carrier: envelope}))

    assert called == ["PRV-102"]
    assert tracking.calls == []
    assert every(events, "TEXT_MESSAGE_CHUNK") == []
    activity = only(events, "ACTIVITY_SNAPSHOT")
    assert activity["content"] == {
        "a2ui_operations": [
            IsPartialDict({
                "agentFunctionResponse": IsPartialDict({"functionCallId": "fc-1", "value": {"valid": True}})
            }),
        ],
    }


@pytest.mark.parametrize(
    "forwarded_props",
    [
        {"a2ui": "junk"},
        {"a2ui": [1, "x", None, []]},
        {"a2uiAction": None},
        {"a2uiAction": {"unrelated": 1}},
        {"a2uiAction": {"callAgentFunction": None}},
    ],
)
async def test_unusable_forwarded_envelopes_are_ignored(
    forwarded_props: JsonObject, provider_action: tuple[A2UIAction, list[str]]
) -> None:
    verify_provider, called = provider_action
    server = A2UIServer(
        Agent(name="ui", config=TestConfig("Hello.")),
        actions=[verify_provider],
        transport=AgUiTransport(),
        protocol_version="v1.0",
        validate_responses=False,
    )

    events = await post_run(server, _run_input(forwarded_props=forwarded_props))

    assert called == []
    assert types_of(events) == ["RUN_STARTED", "TEXT_MESSAGE_CHUNK", "RUN_FINISHED"]


async def test_call_agent_function_is_unanswered_before_v1_0(provider_action: tuple[A2UIAction, list[str]]) -> None:
    verify_provider, called = provider_action
    server = A2UIServer(
        Agent(name="ui", config=TestConfig("Hello.")),
        actions=[verify_provider],
        transport=AgUiTransport(),
        validate_responses=False,
    )

    events = await post_run(
        server, _run_input(forwarded_props={"a2uiAction": {**_CALL_AGENT_FUNCTION, "version": "v0.9"}})
    )

    assert called == []
    assert "agentFunctionResponse" not in json.dumps(events)


async def test_renderer_function_response_in_forwarded_props_reaches_the_agent() -> None:
    tracking = TrackingConfig(TestConfig("Got it."))
    server = A2UIServer(
        Agent(name="ui", config=tracking),
        transport=AgUiTransport(),
        protocol_version="v1.0",
        validate_responses=False,
    )
    response: JsonObject = {"version": "1.0", "rendererFunctionResponse": {"functionCallId": "fc-7", "value": "Berlin"}}

    events = await post_run(server, _run_input(forwarded_props={"a2uiAction": response}))

    assert "RUN_ERROR" not in types_of(events)
    [call] = tracking.calls
    [sent] = call.messages
    assert isinstance(sent, ModelRequest)
    assert "Berlin" in " ".join(call.input_texts)


async def test_button_click_resolves_injected_dependency() -> None:
    # The server action resolves Depends(...) against the agent's dependency provider.
    class CartStore:
        def __init__(self) -> None:
            self.items: list[str] = []

    def get_store() -> CartStore:
        raise RuntimeError("the real store is unavailable under test")

    stub = CartStore()

    @a2ui_action(description="Add the item to the cart")
    def add_to_basket(good_id: str, store: Annotated[CartStore, Depends(get_store)]) -> UpdateDataModelMessage:
        store.items.append(good_id)
        return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": len(store.items)}}

    tracking = TrackingConfig(TestConfig("AGENT SHOULD NOT RUN"))
    agent = Agent(name="ui", config=tracking)
    agent.dependency_provider.override(get_store, lambda: stub)
    server = A2UIServer(agent, actions=[add_to_basket], transport=AgUiTransport(), validate_responses=False)

    events = await post_run(server, _click_input("add_to_basket", {"good_id": "G7"}))

    assert stub.items == ["G7"]
    assert tracking.calls == []
    activity = only(events, "ACTIVITY_SNAPSHOT")
    assert activity["content"] == {
        "a2ui_operations": [IsPartialDict({"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}})],
    }


async def test_unregistered_click_is_rewritten_into_the_llm_turn() -> None:
    # With messages empty, the current turn can only have come from forwardedProps.
    tracking = TrackingConfig(TestConfig("ok"))
    server = A2UIServer(
        Agent(name="ui", config=tracking),
        transport=AgUiTransport(),
        validate_responses=False,
    )

    await post_run(server, _click_input("schedule_posts", {"time": "2:00 PM"}))

    [call] = tracking.calls
    [sent] = call.messages
    assert isinstance(sent, ModelRequest)
    turn_text = " ".join(call.input_texts)
    assert "schedule_posts" in turn_text
    assert "2:00 PM" in turn_text


async def test_invalid_body_returns_400() -> None:
    server = A2UIServer(Agent(name="ui", config=TestConfig(A2UI_RESPONSE)), transport=AgUiTransport())

    async with rest_client(server) as client:
        resp = await client.post("/", content=b"{not json")

    assert resp.status_code == 400
    assert "error" in resp.json()


class _ExplodeAfterTheTurn(BaseMiddleware):
    """Simulate a host-side failure after the model call has been billed."""

    async def on_turn(self, call_next: AgentTurn, event: BaseEvent, context: Context) -> ModelResponse:
        await call_next(event, context)
        raise RuntimeError("usage persistence backend is down")


class TestTokenUsage:
    """What this transport reports a turn cost, on both terminating events."""

    @pytest.mark.parametrize("terminal", ["RUN_FINISHED", "RUN_ERROR"])
    async def test_terminal_event_reports_what_the_turn_cost(self, terminal: str) -> None:
        response = ModelResponse(
            ModelMessage("Just text."),
            usage=Usage(prompt_tokens=120, completion_tokens=30, total_tokens=150),
            model="gpt-5",
            provider="openai",
        )
        agent = Agent(
            name="ui",
            config=TestConfig(response),
            middleware=[_ExplodeAfterTheTurn] if terminal == "RUN_ERROR" else [],
        )
        server = A2UIServer(agent, transport=AgUiTransport(), validate_responses=False)

        events = await post_run(server, _run_input("hi"))

        assert types_of(events)[-1] == terminal
        assert only(events, terminal) == IsPartialDict({
            "usage": [
                {
                    "provider": "openai",
                    "model": "gpt-5",
                    "inputTokens": 120,
                    "outputTokens": 30,
                    "totalTokens": 150,
                }
            ]
        })

    async def test_a_turn_that_spent_nothing_omits_usage(self) -> None:
        """No measurement is different from an empty measurement."""
        server = A2UIServer(
            Agent(name="ui", config=TestConfig("Just text.")),
            transport=AgUiTransport(),
            validate_responses=False,
        )

        events = await post_run(server, _run_input("hi"))

        assert "usage" not in only(events, "RUN_FINISHED")


async def test_client_context_reaches_the_prompt() -> None:
    seen: list[tuple[str, ...]] = []
    tracking = TrackingConfig(TestConfig(ToolCallEvent(name="peek"), "done"))
    agent = Agent("ui", prompt="Be helpful.", config=tracking)

    @agent.tool
    def peek(context: Context) -> str:
        """Look at the prompt."""
        seen.append(tuple(context.prompt))
        return "seen"

    server = A2UIServer(agent, transport=AgUiTransport(), validate_responses=False)
    incoming = _run_input("hi", context=[AGUIContext(description="The user's locale", value="en-GB")])

    await post_run(server, incoming)

    [prompt] = seen
    assert prompt[0] == "Be helpful."
    assert prompt[-1] == "## Context from the application\n\n- The user's locale: en-GB"
    assert [call.prompt for call in tracking.calls] == [prompt, prompt]
