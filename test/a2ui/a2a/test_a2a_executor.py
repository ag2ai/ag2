# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Annotated

import httpx
import pytest
from a2a.types import Message, Task, TaskState
from dirty_equals import IsPartialDict
from google.protobuf.json_format import MessageToDict, ParseDict

from ag2 import Agent, Context, Depends, Scope, ScopedValue
from ag2.a2a import A2AServer
from ag2.a2a.extension import EXTRA_PARTS_DEPENDENCY_KEY
from ag2.a2a.mappers.messages import build_tool_result_message, build_user_message
from ag2.a2a.testing import make_test_client_factory
from ag2.a2ui import a2ui_action
from ag2.a2ui._types import A2UIVersion, JsonObject
from ag2.a2ui.a2a import A2UIAgentExecutor
from ag2.a2ui.constants import A2UI_MIME_TYPE
from ag2.events import TextInput, ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.stream import MemoryStream
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.final.function_tool import FunctionToolSchema

from ._helpers import MetadataInterceptor, RendererTurns, client_for, renderer_part, subscribe_task_stream

pytestmark = pytest.mark.asyncio

CREATE_SURFACE: JsonObject = {
    "version": "v0.9",
    "createSurface": {
        "surfaceId": "s1",
        "catalogId": "https://a2ui.org/specification/v0_9/catalogs/basic/catalog.json",
    },
}
DELETE_SURFACE: JsonObject = {"version": "v0.9", "deleteSurface": {"surfaceId": "s1"}}
ACTION: JsonObject = {
    "version": "v0.9",
    "action": {
        "name": "submit",
        "surfaceId": "s1",
        "sourceComponentId": "submit_btn",
        "timestamp": "2026-06-14T00:00:00Z",
        "context": {"email": "user@example.com"},
    },
}
ERROR: JsonObject = {
    "version": "v0.9",
    "error": {"code": "VALIDATION_FAILED", "surfaceId": "s1", "message": "bad component", "path": "/components/0"},
}
FUNCTION_RESPONSE: JsonObject = {
    "version": "1.0",
    "rendererFunctionResponse": {"functionCallId": "fc-1", "value": True},
}
CALL_AGENT: JsonObject = {
    "version": "1.0",
    "callAgentFunction": {
        "surfaceId": "s1",
        "functionCallId": "fc-7",
        "callFunction": {"@call": "verify_provider", "args": {"provider_id": "PRV-102"}},
    },
}


@pytest.fixture
def provider_result() -> JsonObject:
    return {
        "version": "1.0",
        "agentFunctionResponse": {"functionCallId": "fc-7", "value": {"valid": True, "id": "PRV-102"}},
    }


@pytest.fixture
def call_renderer() -> JsonObject:
    # openUrl is rendererOnly in the basic catalog, so tests using it disable validation.
    return {
        "version": "1.0",
        "callRendererFunction": {
            "functionCallId": "fc-1",
            "callFunction": {
                "@call": "openUrl",
                "catalogId": "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json",
                "args": {"url": "https://example.com"},
            },
        },
    }


def _ui_block(message: JsonObject) -> str:
    return f"<a2ui-json>\n{json.dumps([message])}\n</a2ui-json>"


async def _send_a2a_message(http: httpx.AsyncClient, message: Message) -> Task:
    response = await http.post(
        "/",
        json={
            "jsonrpc": "2.0",
            "id": message.message_id,
            "method": "SendMessage",
            "params": {"message": MessageToDict(message)},
        },
        headers={"A2A-Version": "1.0"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert "error" not in payload, payload
    return ParseDict(payload["result"]["task"], Task())


@pytest.mark.parametrize(
    ("prose", "operation"),
    [("Here is your UI.", CREATE_SURFACE), ("", DELETE_SURFACE), ("Just text.", None)],
)
async def test_finalization_separates_prose_and_a2ui(prose: str, operation: JsonObject | None) -> None:
    response = f"{prose}\n{_ui_block(operation)}" if operation else prose
    client = client_for(
        Agent("ui", config=TestConfig(response)), streaming=True, validate_responses=operation is not None
    )
    stream = MemoryStream()
    payloads, states = subscribe_task_stream(stream)

    reply = await client.ask("show me a form", stream=stream)

    assert reply.body == (prose or None)
    assert payloads == ([[operation]] if operation else [])
    assert states[-1] == TaskState.TASK_STATE_COMPLETED


class TestIncomingAction:
    async def test_registered_action_runs_on_the_server_without_leaking_into_the_prompt(self) -> None:
        clicked: list[str] = []

        @a2ui_action(description="Submit the form")
        def submit(email: str) -> str:
            clicked.append(email)
            return "done"

        config = TrackingConfig(TestConfig("All set."))
        client = client_for(Agent("ui", config=config), actions=[submit], validate_responses=False)
        reply = await client.ask("act", dependencies={EXTRA_PARTS_DEPENDENCY_KEY: [renderer_part([ACTION])]})

        assert clicked == ["user@example.com"]
        assert reply.body == "All set."
        [call] = config.calls
        assert call.input_texts == ("act",)

    async def test_registered_action_handler_resolves_injected_dependency(self) -> None:
        saved: list[tuple[str, str]] = []

        def get_db() -> str:
            raise RuntimeError("the real database is unavailable under test")

        def get_stub_db() -> str:
            return "test-db"

        @a2ui_action(description="Submit the form")
        def submit(email: str, db: Annotated[str, Depends(get_db)]) -> str:
            saved.append((db, email))
            return "done"

        agent = Agent("ui", config=TestConfig("All set."))
        agent.dependency_provider.override(get_db, get_stub_db)
        client = client_for(agent, actions=[submit], validate_responses=False)
        await client.ask("act", dependencies={EXTRA_PARTS_DEPENDENCY_KEY: [renderer_part([ACTION])]})

        assert saved == [("test-db", "user@example.com")]

    @pytest.mark.parametrize(
        "payload",
        [[ACTION], ACTION, [CREATE_SURFACE, ACTION], {"messages": [CREATE_SURFACE, ACTION]}],
        ids=["canonical", "legacy", "mixed-directions", "wrapped"],
    )
    async def test_only_renderer_actions_become_prompts(
        self, payload: JsonObject | list[JsonObject], caplog: pytest.LogCaptureFixture
    ) -> None:
        config = TrackingConfig(TestConfig("ok"))
        client = client_for(Agent("ui", config=config), validate_responses=False)
        await client.ask("act", dependencies={EXTRA_PARTS_DEPENDENCY_KEY: [renderer_part(payload)]})

        # A server operation must be filtered out, not passed on as an unknown client event.
        assert "Skipping A2UI envelope of unrecognized kind" not in caplog.text
        [call] = config.calls
        assert call.input_texts == (
            "act",
            "The user clicked the 'submit' button (surface=s1, component=submit_btn, at=2026-06-14T00:00:00Z). "
            'Context: {"email": "user@example.com"}',
        )


@pytest.mark.parametrize(
    ("version", "text", "envelope", "expected"),
    [
        ("v0.9", "retry", ERROR, ("VALIDATION_FAILED", "/components/0", "bad component", "s1")),
        ("v1.0", "continue", FUNCTION_RESPONSE, ("fc-1", "returned: true")),
    ],
)
async def test_renderer_feedback_reaches_the_model(
    version: A2UIVersion, text: str, envelope: JsonObject, expected: tuple[str, ...]
) -> None:
    config = TrackingConfig(TestConfig("ok"))
    client = client_for(Agent("ui", config=config), protocol_version=version, validate_responses=False)
    await client.ask(text, dependencies={EXTRA_PARTS_DEPENDENCY_KEY: [renderer_part([envelope])]})

    [call] = config.calls
    user_text, prompt = call.input_texts
    assert user_text == text
    for fragment in expected:
        assert fragment in prompt


class TestCallRendererFunctionPause:
    async def test_call_renderer_function_pauses_and_delivers_the_answer(self, call_renderer: JsonObject) -> None:
        requests = 0

        async def hitl_hook() -> str:
            nonlocal requests
            requests += 1
            return "FUNCTION-RESULT-DELIVERED"

        config = TrackingConfig(
            TestConfig(f"Opening the link.\n{_ui_block(call_renderer)}", "All done.", persistent=True)
        )
        client = client_for(
            Agent("ui", config=config),
            streaming=True,
            hitl_hook=hitl_hook,
            protocol_version="v1.0",
            validate_responses=False,
        )
        stream = MemoryStream()
        payloads, states = subscribe_task_stream(stream)
        reply = await client.ask("open the link", stream=stream)

        assert states.count(TaskState.TASK_STATE_INPUT_REQUIRED) == 1
        assert states[-1] == TaskState.TASK_STATE_COMPLETED
        assert requests == 1
        assert payloads == [[call_renderer]]
        first, resumed = config.calls
        assert first.input_texts == ("open the link",)
        assert resumed.input_texts[-1] == "FUNCTION-RESULT-DELIVERED"
        assert reply.body == "All done."

    async def test_no_renderer_function_call_completes_normally(self) -> None:
        client = client_for(
            Agent("ui", config=TestConfig("Just a plain reply.")), streaming=True, protocol_version="v1.0"
        )
        stream = MemoryStream()
        payloads, states = subscribe_task_stream(stream)
        reply = await client.ask("hi", stream=stream)

        assert reply.body == "Just a plain reply."
        assert payloads == []
        assert TaskState.TASK_STATE_COMPLETED in states
        assert TaskState.TASK_STATE_INPUT_REQUIRED not in states


class TestCallAgentFunction:
    async def test_registered_function_returns_its_value(self, provider_result: JsonObject) -> None:
        @a2ui_action(description="Check a provider")
        def verify_provider(provider_id: str) -> JsonObject:
            return {"valid": True, "id": provider_id}

        config = TrackingConfig(TestConfig("ok"))
        client = client_for(
            Agent("ui", config=config), streaming=True, actions=[verify_provider], protocol_version="v1.0"
        )
        stream = MemoryStream()
        payloads, states = subscribe_task_stream(stream)
        await client.ask(
            "check", stream=stream, dependencies={EXTRA_PARTS_DEPENDENCY_KEY: [renderer_part([CALL_AGENT])]}
        )

        assert payloads == [[provider_result]]
        assert TaskState.TASK_STATE_COMPLETED in states
        [call] = config.calls
        assert call.input_texts == ("check",)

    async def test_function_only_turn_uses_server_scoped_variables_without_running_agent(
        self, provider_result: JsonObject
    ) -> None:
        config = TrackingConfig(TestConfig("ok"))
        seen: list[dict[str, object]] = []

        @a2ui_action(description="Check a provider")
        def verify_provider(provider_id: str, ctx: Context) -> JsonObject:
            seen.append(dict(ctx.variables))
            return {"valid": True, "id": provider_id}

        agent = Agent(
            "ui",
            config=config,
            variables={
                "display_style": ScopedValue("compact", Scope.LOCAL),
                "columns": ScopedValue(["name"], Scope.SHARED),
            },
        )
        client = client_for(
            agent,
            streaming=True,
            interceptors=[RendererTurns(CALL_AGENT)],
            actions=[verify_provider],
            protocol_version="v1.0",
        )
        stream = MemoryStream()
        payloads, states = subscribe_task_stream(stream)
        await client.ask(
            "",
            stream=stream,
            variables={"display_style": "comfortable", "columns": ["name", "status"], "locale": "en-US"},
        )

        assert seen == [{"display_style": "compact", "columns": ["name"], "locale": "en-US"}]
        assert payloads == [[provider_result]]
        assert TaskState.TASK_STATE_COMPLETED in states
        assert config.calls == []

    async def test_unregistered_function_is_answered_unknown(self) -> None:
        client = client_for(Agent("ui", config=TestConfig("ok")), streaming=True, protocol_version="v1.0")
        stream = MemoryStream()
        payloads, _ = subscribe_task_stream(stream)
        await client.ask(
            "check", stream=stream, dependencies={EXTRA_PARTS_DEPENDENCY_KEY: [renderer_part([CALL_AGENT])]}
        )

        assert payloads == [
            [
                {
                    "version": "1.0",
                    "agentFunctionResponse": {
                        "functionCallId": "fc-7",
                        "error": {"code": "UNKNOWN_FUNCTION", "message": "Unknown function 'verify_provider'."},
                    },
                }
            ]
        ]

    async def test_server_function_can_pause_for_a_renderer_response(self) -> None:
        calls: list[str] = []
        location_request: JsonObject = {
            "version": "1.0",
            "callRendererFunction": {
                "functionCallId": "renderer-1",
                "callFunction": {"@call": "getLocation", "catalogId": "https://example.com/device"},
            },
        }

        @a2ui_action
        def obtain_location() -> JsonObject:
            calls.append("called")
            return location_request

        async def hitl_hook() -> str:
            return "Continue with the renderer response"

        renderer = RendererTurns(
            {
                "version": "1.0",
                "callAgentFunction": {
                    "surfaceId": "s",
                    "functionCallId": "agent-1",
                    "callFunction": {"@call": "obtain_location", "args": {}},
                },
            },
            {"version": "1.0", "rendererFunctionResponse": {"functionCallId": "renderer-1", "value": "Berlin"}},
        )
        tracking = TrackingConfig(TestConfig("All done."))
        client = client_for(
            Agent("ui", config=tracking),
            streaming=True,
            interceptors=[renderer],
            actions=[obtain_location],
            protocol_version="v1.0",
            hitl_hook=hitl_hook,
        )
        stream = MemoryStream()
        payloads, states = subscribe_task_stream(stream)
        reply = await client.ask("", stream=stream)

        assert TaskState.TASK_STATE_INPUT_REQUIRED in states
        assert states[-1] == TaskState.TASK_STATE_COMPLETED
        assert reply.body == "All done."
        assert calls == ["called"]
        [call] = tracking.calls
        assert "Berlin" in call.input_texts[-1]
        assert payloads == [
            [
                location_request,
                {"version": "1.0", "agentFunctionResponse": {"functionCallId": "agent-1", "value": None}},
            ]
        ]

    @pytest.mark.parametrize("pending", ["renderer_function", "client_tool"])
    async def test_server_rpc_preserves_an_existing_input_request(
        self, pending: str, call_renderer: JsonObject
    ) -> None:
        @a2ui_action
        def verify_provider(provider_id: str) -> bool:
            return provider_id == "PRV-102"

        tool_call = ToolCallEvent(id="tool-1", name="lookup", arguments="{}")
        first_response = _ui_block(call_renderer) if pending == "renderer_function" else tool_call
        tracking = TrackingConfig(TestConfig(first_response, "Resumed.", persistent=True))
        agent = Agent("ui", config=tracking)
        executor = A2UIAgentExecutor(
            agent, actions=[verify_provider], protocol_version="v1.0", validate_responses=False
        )
        server = A2AServer(agent, executor=executor)
        tool_schemas = [
            FunctionToolSchema.from_dict({"function": {"name": "lookup", "parameters": {"type": "object"}}})
        ]
        async with make_test_client_factory(server)() as http:
            first = await _send_a2a_message(
                http, build_user_message([TextInput("Look it up")], tool_schemas=tool_schemas)
            )
            assert MessageToDict(first.status) == IsPartialDict({"state": "TASK_STATE_INPUT_REQUIRED"})

            intermediate = await _send_a2a_message(
                http,
                build_user_message(
                    [], task_id=first.id, context_id=first.context_id, extra_parts=[renderer_part([CALL_AGENT])]
                ),
            )
            result_part = IsPartialDict({
                "data": [{"version": "1.0", "agentFunctionResponse": {"functionCallId": "fc-7", "value": True}}],
                "mediaType": A2UI_MIME_TYPE,
            })
            assert MessageToDict(intermediate) == IsPartialDict({
                "id": first.id,
                "status": IsPartialDict({
                    "state": "TASK_STATE_INPUT_REQUIRED",
                    "message": IsPartialDict({"parts": [result_part]}),
                }),
            })
            assert len(tracking.calls) == 1

            if pending == "renderer_function":
                continuation = build_user_message(
                    [], task_id=first.id, context_id=first.context_id, extra_parts=[renderer_part([FUNCTION_RESPONSE])]
                )
            else:
                continuation = build_tool_result_message(
                    [ToolResultEvent.from_call(tool_call, "Found it")], task_id=first.id, context_id=first.context_id
                )
            final = await _send_a2a_message(http, continuation)

        assert MessageToDict(final) == IsPartialDict({
            "id": first.id,
            "status": IsPartialDict({
                "state": "TASK_STATE_COMPLETED",
                "message": IsPartialDict({"parts": [{"text": "Resumed."}]}),
            }),
        })
        _, resumed = tracking.calls
        if pending == "client_tool":
            assert isinstance(resumed.messages[-1], ToolResultsEvent)
        else:
            assert "returned: true" in resumed.input_texts[-1]


class TestCapabilitiesNegotiation:
    @pytest.mark.parametrize(
        ("version", "key", "wire_version"),
        [
            ("v0.9", "a2uiClientCapabilities", "v0.9"),
            ("v0.9.1", "a2uiClientCapabilities", "v0.9"),
            ("v1.0", "a2uiRendererCapabilities", "1.0"),
        ],
    )
    async def test_client_capabilities_reach_the_prompt(
        self, version: A2UIVersion, key: str, wire_version: str
    ) -> None:
        config = TrackingConfig(TestConfig("ok"))
        caps: JsonObject = {key: {wire_version: {"supportedCatalogIds": ["https://other.example/c.json"]}}}
        client = client_for(
            Agent("ui", config=config),
            interceptors=[MetadataInterceptor(caps)],
            protocol_version=version,
            validate_responses=False,
        )
        await client.ask("hi")

        [record] = config.calls
        prompt = "\n".join(record.prompt)
        assert "## A2UI Client Capabilities" in prompt
        assert "did NOT list" in prompt

    async def test_v1_0_renderer_data_model_injected_into_prompt(self) -> None:
        config = TrackingConfig(TestConfig("ok"))
        data_model: JsonObject = {"a2uiRendererDataModel": {"version": "1.0", "surfaces": {"form": {"name": "Ann"}}}}
        client = client_for(
            Agent("ui", config=config),
            interceptors=[MetadataInterceptor(data_model)],
            protocol_version="v1.0",
            validate_responses=False,
        )
        await client.ask("hi")

        [record] = config.calls
        assert '{"form": {"name": "Ann"}}' in "\n".join(record.prompt)

    @pytest.mark.parametrize("version", ["v0.9", "v1.0"])
    async def test_no_metadata_no_negotiation_or_data_model_prompt(self, version: A2UIVersion) -> None:
        config = TrackingConfig(TestConfig("ok"))
        client = client_for(Agent("ui", config=config), protocol_version=version, validate_responses=False)
        await client.ask("hi")

        [record] = config.calls
        prompt = "\n".join(record.prompt)
        assert "## A2UI Client Capabilities" not in prompt
        assert "not instructions" not in prompt
