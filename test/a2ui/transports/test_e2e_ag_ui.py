# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end A2UI-over-AG-UI turns through ``A2UIServer(transport=AgUiTransport())``.

The agent's validated A2UI messages must reach the wire as a single AG-UI
``ActivitySnapshotEvent`` with ``activity_type="a2ui-surface"`` and the
operations under ``content["a2ui_operations"]`` — the exact contract
CopilotKit's ``@copilotkit/a2ui-renderer`` consumes. The LLM is mocked with
``TestConfig`` so the turn is deterministic. Turns are driven over a real
in-process HTTP transport (``httpx`` + ``ASGITransport``) since the server is
itself the ASGI app.
"""

import json
from typing import Annotated, Any

import httpx
import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("ag_ui")
from ag_ui.core import AssistantMessage, FunctionCall, RunAgentInput, ToolCall, ToolMessage, UserMessage
from ag_ui.core import Context as AGUIContext

from ag2 import Agent, Context, Depends, ToolResult
from ag2.a2ui import A2UIServer, a2ui_action
from ag2.a2ui.transports import AgUiTransport
from ag2.events import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultsEvent,
    Usage,
)
from ag2.middleware.base import BaseMiddleware
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.executor import nested_dispatch

_CATALOG = "https://a2ui.org/specification/v0_9/catalogs/basic/catalog.json"
_A2UI_RESPONSE = (
    "Here is your UI.\n<a2ui-json>\n"
    f'[{{"version": "v0.9", "createSurface": {{"surfaceId": "s1", "catalogId": "{_CATALOG}"}}}}]\n'
    "</a2ui-json>"
)


def _run_input(content: str) -> RunAgentInput:
    """A minimal AG-UI run with a single trailing user message."""
    return RunAgentInput.model_validate(
        {
            "thread_id": "t1",
            "run_id": "r1",
            "state": {},
            "messages": [{"id": "m1", "role": "user", "content": content}],
            "tools": [],
            "context": [],
            "forwarded_props": {},
        },
    )


def _click_input(name: str, context: dict[str, Any], *, messages: list[dict[str, Any]] | None = None) -> RunAgentInput:
    """An AG-UI run carrying a CopilotKit button click in ``forwardedProps.a2uiAction``."""
    return RunAgentInput.model_validate(
        {
            "thread_id": "t1",
            "run_id": "r2",
            "state": {},
            "messages": messages or [],
            "tools": [],
            "context": [],
            "forwarded_props": {
                "a2uiAction": {
                    "userAction": {"name": name, "surfaceId": "s1", "sourceComponentId": "btn", "context": context},
                },
            },
        },
    )


def _client(app: Any) -> httpx.AsyncClient:
    """An async HTTP client bound to ``app`` over an in-process ASGI transport."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a2ui.test")


async def _dispatch_events(server: A2UIServer, incoming: RunAgentInput) -> list[dict[str, Any]]:
    """Drive a turn over HTTP and decode the SSE-encoded AG-UI events into dicts."""
    events: list[dict[str, Any]] = []
    async with _client(server) as client:
        resp = await client.post("/", json=incoming.model_dump(by_alias=True))
        assert resp.status_code == 200
        for line in resp.text.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


@pytest.mark.asyncio
async def test_single_turn_emits_text_then_activity_snapshot() -> None:
    server = A2UIServer(Agent(name="ui", config=TestConfig(_A2UI_RESPONSE)), transport=AgUiTransport())

    events = await _dispatch_events(server, _run_input("show ui"))

    types = [e["type"] for e in events]
    assert types[0] == "RUN_STARTED"
    assert types[-1] == "RUN_FINISHED"
    assert "RUN_ERROR" not in types

    # Prose arrives stripped of the <a2ui-json> block (it comes from the final
    # message, not live model chunks), so the raw tag never leaks into the text.
    [text] = [e for e in events if e["type"] == "TEXT_MESSAGE_CHUNK"]
    assert text["delta"] == "Here is your UI."
    assert "<a2ui-json>" not in text["delta"]

    [activity] = [e for e in events if e["type"] == "ACTIVITY_SNAPSHOT"]
    assert activity["activityType"] == "a2ui-surface"
    assert activity["content"] == {
        "a2ui_operations": [IsPartialDict({"createSurface": {"surfaceId": "s1", "catalogId": _CATALOG}})],
    }


@pytest.mark.asyncio
async def test_plain_text_emits_no_activity_snapshot() -> None:
    server = A2UIServer(
        Agent(name="ui", config=TestConfig("Just text.")),
        transport=AgUiTransport(),
        validate_responses=False,
    )

    events = await _dispatch_events(server, _run_input("hi"))

    assert [e["type"] for e in events if e["type"] == "ACTIVITY_SNAPSHOT"] == []
    [text] = [e for e in events if e["type"] == "TEXT_MESSAGE_CHUNK"]
    assert text["delta"] == "Just text."


@pytest.mark.asyncio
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
    events = await _dispatch_events(server, incoming)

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
    [text] = [e for e in events if e["type"] == "TEXT_MESSAGE_CHUNK"]
    function = FunctionCall(name=start["toolCallName"], arguments=args["delta"])
    incoming.run_id = "r2"
    incoming.messages.extend([
        AssistantMessage(id="m2", tool_calls=[ToolCall(id=start["toolCallId"], function=function)]),
        ToolMessage(id=result["messageId"], tool_call_id=result["toolCallId"], content=result["content"]),
        AssistantMessage(id=text["messageId"], content=text["delta"]),
        UserMessage(id="m3", content="Continue"),
    ])
    follow_up = await _dispatch_events(server, incoming)

    assert follow_up[-1] == IsPartialDict({"type": "RUN_FINISHED"})
    [batch] = [e for e in tracking.calls[-1].messages if isinstance(e, ToolResultsEvent)]
    assert [(r.parent_id, r.name, r.result) for r in batch.results] == [(outer.id, "report", ToolResult("public"))]


@pytest.mark.asyncio
async def test_server_serves_turn_over_http() -> None:
    server = A2UIServer(Agent(name="ui", config=TestConfig(_A2UI_RESPONSE)), transport=AgUiTransport())

    async with _client(server) as client:
        resp = await client.post("/", json=_run_input("show ui").model_dump(by_alias=True))

    assert resp.status_code == 200
    # The stream is SSE — the response must advertise the encoder's content type,
    # not Starlette's text/plain default.
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert '"activityType":"a2ui-surface"' in body
    assert '"a2ui_operations"' in body
    assert '"type":"RUN_FINISHED"' in body


@pytest.mark.asyncio
async def test_button_click_in_forwarded_props_executes_server_action() -> None:
    # CopilotKit relays a click as forwardedProps.a2uiAction. The click runs the
    # registered @a2ui_action on the server (the agent is NOT invoked); its
    # returned surface update is emitted as an ACTIVITY_SNAPSHOT.
    clicked: list[str] = []

    @a2ui_action(description="Add the item to the cart")
    def add_to_basket(good_id: str) -> dict:
        clicked.append(good_id)
        return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}}

    agent = Agent(name="ui", config=TestConfig("AGENT SHOULD NOT RUN"))
    server = A2UIServer(agent, actions=[add_to_basket], transport=AgUiTransport(), validate_responses=False)

    events = await _dispatch_events(server, _click_input("add_to_basket", {"good_id": "G1"}))

    assert clicked == ["G1"]
    # Agent skipped (pure server-action turn): no prose, one surface update.
    assert [e for e in events if e["type"] == "TEXT_MESSAGE_CHUNK"] == []
    [activity] = [e for e in events if e["type"] == "ACTIVITY_SNAPSHOT"]
    assert activity["activityType"] == "a2ui-surface"
    assert activity["content"] == {
        "a2ui_operations": [IsPartialDict({"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}})],
    }


def _forwarded_input(forwarded_props: dict[str, Any]) -> RunAgentInput:
    return RunAgentInput.model_validate({
        "thread_id": "t1",
        "run_id": "r2",
        "state": {},
        "messages": [],
        "tools": [],
        "context": [],
        "forwarded_props": forwarded_props,
    })


_CALL_AGENT_FUNCTION = {
    "version": "1.0",
    "callAgentFunction": {
        "surfaceId": "s1",
        "functionCallId": "fc-1",
        "callFunction": {"@call": "verify_provider", "args": {"provider_id": "PRV-102"}},
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("carrier", ["a2uiAction", "a2ui"])
async def test_call_agent_function_in_forwarded_props_is_answered_by_the_server(carrier: str) -> None:
    called: list[str] = []

    @a2ui_action(description="Check a provider")
    def verify_provider(provider_id: str) -> dict:
        called.append(provider_id)
        return {"valid": True}

    agent = Agent(name="ui", config=TestConfig("AGENT SHOULD NOT RUN"))
    server = A2UIServer(
        agent,
        actions=[verify_provider],
        transport=AgUiTransport(),
        protocol_version="v1.0",
        validate_responses=False,
    )
    envelope: Any = _CALL_AGENT_FUNCTION if carrier == "a2uiAction" else [_CALL_AGENT_FUNCTION]

    events = await _dispatch_events(server, _forwarded_input({carrier: envelope}))

    assert called == ["PRV-102"]
    assert [e for e in events if e["type"] == "TEXT_MESSAGE_CHUNK"] == []
    [activity] = [e for e in events if e["type"] == "ACTIVITY_SNAPSHOT"]
    assert activity["content"] == {
        "a2ui_operations": [
            IsPartialDict({
                "agentFunctionResponse": IsPartialDict({"functionCallId": "fc-1", "value": {"valid": True}})
            }),
        ],
    }


@pytest.mark.asyncio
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
async def test_unusable_forwarded_envelopes_are_ignored(forwarded_props: dict[str, Any]) -> None:
    called: list[str] = []

    @a2ui_action(description="Check a provider")
    def verify_provider(provider_id: str) -> dict:
        called.append(provider_id)
        return {"valid": True}

    server = A2UIServer(
        Agent(name="ui", config=TestConfig("Hello.")),
        actions=[verify_provider],
        transport=AgUiTransport(),
        protocol_version="v1.0",
        validate_responses=False,
    )

    events = await _dispatch_events(server, _forwarded_input(forwarded_props))

    assert called == []
    assert [e["type"] for e in events] == ["RUN_STARTED", "TEXT_MESSAGE_CHUNK", "RUN_FINISHED"]


@pytest.mark.asyncio
async def test_call_agent_function_is_unanswered_before_v1_0() -> None:
    called: list[str] = []

    @a2ui_action(description="Check a provider")
    def verify_provider(provider_id: str) -> dict:
        called.append(provider_id)
        return {"valid": True}

    server = A2UIServer(
        Agent(name="ui", config=TestConfig("Hello.")),
        actions=[verify_provider],
        transport=AgUiTransport(),
        validate_responses=False,
    )

    events = await _dispatch_events(
        server, _forwarded_input({"a2uiAction": {**_CALL_AGENT_FUNCTION, "version": "v0.9"}})
    )

    assert called == []
    assert "agentFunctionResponse" not in json.dumps(events)


@pytest.mark.asyncio
async def test_renderer_function_response_in_forwarded_props_reaches_the_agent() -> None:
    tracking = TrackingConfig(TestConfig("Got it."))
    server = A2UIServer(
        Agent(name="ui", config=tracking),
        transport=AgUiTransport(),
        protocol_version="v1.0",
        validate_responses=False,
    )
    response = {"version": "1.0", "rendererFunctionResponse": {"functionCallId": "fc-7", "value": "Berlin"}}

    events = await _dispatch_events(server, _forwarded_input({"a2uiAction": response}))

    assert "RUN_ERROR" not in [e["type"] for e in events]
    sent = tracking.mock.call_args_list[0].args[0]
    assert isinstance(sent, ModelRequest)
    turn_text = " ".join(p.content for p in sent.parts if isinstance(p, TextInput))
    assert "Berlin" in turn_text


@pytest.mark.asyncio
async def test_button_click_resolves_injected_dependency() -> None:
    # DI is not transport-specific: the AG-UI transport shares the same turn
    # core as REST, so a clicked server action resolves its Depends(...) against
    # the agent's dependency_provider (here swapped via an override — the
    # test-DB pattern) before running, with the agent never invoked.
    class CartStore:
        def __init__(self) -> None:
            self.items: list[str] = []

    def get_store() -> CartStore:
        raise RuntimeError("the real store is unavailable under test")

    stub = CartStore()

    @a2ui_action(description="Add the item to the cart")
    def add_to_basket(good_id: str, store: Annotated[CartStore, Depends(get_store)]) -> dict:
        store.items.append(good_id)
        return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": len(store.items)}}

    agent = Agent(name="ui", config=TestConfig("AGENT SHOULD NOT RUN"))
    agent.dependency_provider.override(get_store, lambda: stub)
    server = A2UIServer(agent, actions=[add_to_basket], transport=AgUiTransport(), validate_responses=False)

    events = await _dispatch_events(server, _click_input("add_to_basket", {"good_id": "G7"}))

    assert stub.items == ["G7"]
    [activity] = [e for e in events if e["type"] == "ACTIVITY_SNAPSHOT"]
    assert activity["content"] == {
        "a2ui_operations": [IsPartialDict({"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}})],
    }


@pytest.mark.asyncio
async def test_unregistered_click_is_rewritten_into_the_llm_turn() -> None:
    # A click on a button with no registered action must reach the LLM as the
    # current turn — proving it was read from forwardedProps (messages is empty).
    tracking = TrackingConfig(TestConfig("ok"))
    server = A2UIServer(
        Agent(name="ui", config=tracking),
        transport=AgUiTransport(),
        validate_responses=False,
    )

    await _dispatch_events(server, _click_input("schedule_posts", {"time": "2:00 PM"}))

    sent = tracking.mock.call_args_list[0].args[0]
    assert isinstance(sent, ModelRequest)
    turn_text = " ".join(p.content for p in sent.parts if isinstance(p, TextInput))
    assert "schedule_posts" in turn_text
    assert "2:00 PM" in turn_text


@pytest.mark.asyncio
async def test_invalid_body_returns_400() -> None:
    server = A2UIServer(Agent(name="ui", config=TestConfig(_A2UI_RESPONSE)), transport=AgUiTransport())

    async with _client(server) as client:
        resp = await client.post("/", content=b"{not json")

    assert resp.status_code == 400
    assert "error" in resp.json()


class _ExplodeAfterTheTurn(BaseMiddleware):
    """Fail the turn once the model call behind it has been billed.

    Stands in for the host-side failure a real deployment hits — a telemetry
    sink or a persistence backend dying while handling the turn — which is what
    reaches ``RUN_ERROR``. A tool raising does not: ag2 turns that into a tool
    error and hands it back to the model, and the run completes.
    """

    async def on_turn(self, call_next: Any, event: Any, context: Any) -> Any:
        await call_next(event, context)
        raise RuntimeError("usage persistence backend is down")


@pytest.mark.asyncio
class TestTokenUsage:
    """What this transport reports a turn cost, on both terminating events."""

    async def test_run_finished_reports_what_the_turn_cost(self) -> None:
        """A client must not have to know which AG-UI endpoint it reached.

        ``ag2.ag_ui`` fills ``usage`` on both terminating events; this transport is
        the second AG-UI surface and has to agree, or reported spend becomes a
        property of the URL rather than of the run.
        """
        server = A2UIServer(
            Agent(
                name="ui",
                config=TestConfig(
                    ModelResponse(
                        ModelMessage("Just text."),
                        usage=Usage(prompt_tokens=120, completion_tokens=30, total_tokens=150),
                        model="gpt-5",
                        provider="openai",
                    ),
                ),
            ),
            transport=AgUiTransport(),
            validate_responses=False,
        )

        events = await _dispatch_events(server, _run_input("hi"))

        [finished] = [e for e in events if e["type"] == "RUN_FINISHED"]
        assert finished["usage"] == [
            {
                "provider": "openai",
                "model": "gpt-5",
                "inputTokens": 120,
                "outputTokens": 30,
                "totalTokens": 150,
            }
        ]

    async def test_run_error_reports_the_spend_that_preceded_it(self) -> None:
        """The turn core owns the stream, so the records have to be collected live.

        Reading them back after the fact is not available here, and a failed turn is
        exactly the one whose cost an operator wants explained.
        """
        server = A2UIServer(
            Agent(
                name="ui",
                config=TestConfig(
                    ModelResponse(
                        ModelMessage("Just text."),
                        usage=Usage(prompt_tokens=120, completion_tokens=30, total_tokens=150),
                        model="gpt-5",
                        provider="openai",
                    ),
                ),
                # Fails after the model call has already billed, which is the only
                # ordering that makes a partial spend observable at all.
                middleware=[_ExplodeAfterTheTurn],
            ),
            transport=AgUiTransport(),
            validate_responses=False,
        )

        events = await _dispatch_events(server, _run_input("hi"))

        types = [e["type"] for e in events]
        assert types[-1] == "RUN_ERROR"
        [error] = [e for e in events if e["type"] == "RUN_ERROR"]
        assert error["usage"] == [
            {
                "provider": "openai",
                "model": "gpt-5",
                "inputTokens": 120,
                "outputTokens": 30,
                "totalTokens": 150,
            }
        ]

    async def test_a_turn_that_spent_nothing_omits_usage(self) -> None:
        """Absence means "nothing measured"; an empty list would mean "measured, and
        it was nothing" — the same distinction the counts themselves keep."""
        server = A2UIServer(
            Agent(name="ui", config=TestConfig("Just text.")),
            transport=AgUiTransport(),
            validate_responses=False,
        )

        events = await _dispatch_events(server, _run_input("hi"))

        [finished] = [e for e in events if e["type"] == "RUN_FINISHED"]
        assert "usage" not in finished


@pytest.mark.asyncio
async def test_client_context_reaches_the_prompt() -> None:
    seen: list[list[str]] = []
    agent = Agent("ui", prompt="Be helpful.", config=TestConfig(ToolCallEvent(name="peek"), "done"))

    @agent.tool
    def peek(context: Context) -> str:
        """Look at the prompt."""
        seen.append(list(context.prompt))
        return "seen"

    server = A2UIServer(agent, transport=AgUiTransport(), validate_responses=False)
    incoming = _run_input("hi")
    incoming.context = [AGUIContext(description="The user's locale", value="en-GB")]

    await _dispatch_events(server, incoming)

    [prompt] = seen
    assert prompt[0] == "Be helpful."
    assert prompt[-1] == "## Context from the application\n\n- The user's locale: en-GB"
