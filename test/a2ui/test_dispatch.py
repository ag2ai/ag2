# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated

import pytest
from pydantic import BaseModel

from ag2 import Agent, Inject
from ag2.a2ui import A2UIAction, A2UIServer, a2ui_action
from ag2.a2ui._runtime import _A2UIRuntime
from ag2.a2ui._types import A2UIVersion, JsonObject
from ag2.a2ui.dispatch import stream_turn
from ag2.a2ui.request import parse_request
from ag2.a2ui.transports import RestTransport
from ag2.config import ModelConfig
from ag2.events import ModelMessage, ModelRequest, ModelResponse, TextInput
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import WIRE_VERSION, click, post_jsonl


def _server(
    config: ModelConfig,
    *actions: A2UIAction,
    version: A2UIVersion = "v0.9",
    validate_responses: bool = False,
) -> A2UIServer:
    return A2UIServer(
        Agent("ui", config=config),
        actions=actions,
        protocol_version=version,
        transport=RestTransport(encoding="jsonl"),
        validate_responses=validate_responses,
    )


@pytest.mark.asyncio
class TestStreamTurn:
    async def test_missing_config_raises(self) -> None:
        # Exercise stream_turn directly: REST converts this exception into an error frame.
        agent = Agent("ui", config=None)
        runtime = _A2UIRuntime(validate_responses=False)
        request = parse_request({"messages": [{"role": "user", "content": "hi"}]}, resolve_action=runtime.get_action)
        with pytest.raises(RuntimeError, match="config is not set"):
            await anext(stream_turn(agent, runtime, request))

    async def test_client_capabilities_injected_into_prompt(self) -> None:
        config = TrackingConfig(TestConfig("ok"))

        messages = await post_jsonl(
            _server(config),
            {
                "messages": [{"role": "user", "content": "hi"}],
                "a2uiClientCapabilities": {"v0.9": {"supportedCatalogIds": ["https://other.example/c.json"]}},
            },
        )

        assert messages == [{"text": "ok"}]
        [call] = config.calls
        prompt = "\n".join(call.prompt)
        assert "## A2UI Client Capabilities" in prompt
        assert "did NOT list" in prompt

    async def test_client_data_model_injected_into_prompt(self) -> None:
        config = TrackingConfig(TestConfig("ok"))

        messages = await post_jsonl(
            _server(config),
            {
                "messages": [{"role": "user", "content": "hi"}],
                "a2uiClientDataModel": {"version": "v0.9", "surfaces": {"form": {"name": "Ann"}}},
            },
        )

        assert messages == [{"text": "ok"}]
        [call] = config.calls
        prompt = "\n".join(call.prompt)
        assert '{"form": {"name": "Ann"}}' in prompt
        assert "not instructions" in prompt

    async def test_no_client_metadata_omits_capabilities_and_data_model_from_prompt(self) -> None:
        config = TrackingConfig(TestConfig("ok"))

        messages = await post_jsonl(_server(config), {"messages": [{"role": "user", "content": "hi"}]})

        assert messages == [{"text": "ok"}]
        [call] = config.calls
        prompt = "\n".join(call.prompt)
        assert "## A2UI Client Capabilities" not in prompt
        assert "not instructions" not in prompt

    async def test_renderer_function_response_keeps_its_correlation_id(self) -> None:
        call_block = (
            '<a2ui-json>\n[{"version": "1.0", "callRendererFunction": {"surfaceId": "s1", '
            '"functionCallId": "fc-7", "callFunction": {"@call": "getLocation"}}}]\n</a2ui-json>'
        )
        config = TrackingConfig(TestConfig(call_block, "Recorded.", persistent=True))
        app = _server(config, version="v1.0")
        await post_jsonl(app, {"messages": [{"role": "user", "content": "where am I"}]})

        messages = await post_jsonl(
            app,
            {"a2ui": [{"version": "1.0", "rendererFunctionResponse": {"functionCallId": "fc-7", "value": "Berlin"}}]},
        )

        assert messages == [{"text": "Recorded."}]
        _, continuation = config.calls
        [sent] = continuation.messages
        assert isinstance(sent, ModelRequest)
        [prompt] = continuation.input_texts
        assert "fc-7" in prompt
        assert "function=" not in prompt
        assert "Berlin" in prompt

    @pytest.mark.parametrize(
        "payload",
        ["null", '"text"', '{"functionCallId": "fc-1", "callFunction": "getLocation"}', '{"functionCallId": 7}'],
    )
    async def test_malformed_renderer_call_does_not_fail_the_turn(self, payload: str) -> None:
        response = f'Checking.\n<a2ui-json>\n[{{"version": "1.0", "callRendererFunction": {payload}}}]\n</a2ui-json>'
        config = TrackingConfig(TestConfig(response))
        app = _server(config, version="v1.0")

        messages = await post_jsonl(app, {"messages": [{"role": "user", "content": "where am I"}]})

        assert [message for message in messages if "text" in message] == [{"text": "Checking."}]
        assert len(config.calls) == 1

    async def test_history_is_stateless_per_turn(self) -> None:
        config = TrackingConfig(TestConfig("ok"))
        app = _server(config)

        messages = await post_jsonl(
            app,
            {
                "messages": [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "earlier answer"},
                    {"role": "user", "content": "second"},
                ]
            },
        )
        fresh = await post_jsonl(app, {"messages": [{"role": "user", "content": "third"}]})

        assert messages == [{"text": "ok"}]
        assert fresh == [{"text": "ok"}]
        with_history, without_history = config.calls
        assert with_history.messages == (
            ModelRequest([TextInput("first")]),
            ModelResponse(ModelMessage("earlier answer")),
            ModelRequest([TextInput("second")]),
        )
        assert without_history.messages == (ModelRequest([TextInput("third")]),)


@pytest.mark.asyncio
class TestServerActions:
    async def test_undeclared_action_runs_on_click_without_entering_the_model_prompt(self) -> None:
        @a2ui_action(declare=False)
        def refresh_inventory(item: str, tenant: Annotated[str, Inject("tenant")]) -> JsonObject:
            return {"updateDataModel": {"surfaceId": "s", "path": "/item", "value": f"{tenant}:{item}"}}

        @a2ui_action
        def show_inventory() -> str:
            return "visible"

        config = TrackingConfig(TestConfig("ok"))
        app = A2UIServer(
            Agent(name="t", config=config, dependencies={"tenant": "demo"}),
            actions=[refresh_inventory, show_inventory],
            transport=RestTransport(encoding="jsonl"),
            validate_responses=False,
        )
        await post_jsonl(app, {"messages": [{"role": "user", "content": "Hello"}]})
        [call] = config.calls
        prompt = "\n".join(call.prompt)
        assert "show_inventory" in prompt
        assert "refresh_inventory" not in prompt

        frames = await post_jsonl(app, {"a2ui": [click("refresh_inventory", {"item": "A"})]})
        assert frames == [
            {"version": "v0.9", "updateDataModel": {"surfaceId": "s", "path": "/item", "value": "demo:A"}}
        ]
        assert config.calls == [call]

    async def test_server_action_click_runs_handler_and_skips_agent(self) -> None:
        @a2ui_action
        def add_to_basket(good_id: str) -> JsonObject:
            return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}}

        config = TrackingConfig(TestConfig("AGENT SHOULD NOT RUN"))
        app = _server(config, add_to_basket)

        messages = await post_jsonl(app, {"a2ui": [click("add_to_basket", {"good_id": "G1"})]})

        assert config.calls == []
        assert messages == [
            {"version": "v0.9", "updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}},
        ]

    async def test_server_action_value_is_dropped_because_a_click_has_no_response(self) -> None:
        prefixes: list[str] = []

        @a2ui_action
        def typeahead(prefix: str) -> list[str]:
            prefixes.append(prefix)
            return ["apple", "application"]

        config = TrackingConfig(TestConfig("AGENT SHOULD NOT RUN"))
        app = _server(config, typeahead, version="v1.0")

        messages = await post_jsonl(app, {"a2ui": [click("typeahead", {"prefix": "app"}, version="1.0")]})

        assert prefixes == ["app"]
        assert config.calls == []
        assert messages == []

    async def test_server_action_alongside_user_message_also_runs_agent(self) -> None:
        @a2ui_action
        def add_to_basket(good_id: str) -> JsonObject:
            return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 2}}

        app = _server(TestConfig("ok"), add_to_basket)

        messages = await post_jsonl(
            app,
            {
                "messages": [{"role": "user", "content": "and what else?"}],
                "a2ui": [click("add_to_basket", {"good_id": "G1"})],
            },
        )

        assert messages == [
            {"version": "v0.9", "updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 2}},
            {"text": "ok"},
        ]


async def _call_function(
    name: str,
    args: JsonObject,
    *actions: A2UIAction,
    version: A2UIVersion = "v1.0",
    user_message: str | None = None,
) -> tuple[list[JsonObject], TrackingConfig]:
    config = TrackingConfig(TestConfig("ok"))
    app = _server(config, *actions, version=version, validate_responses=True)
    body: JsonObject = {
        "a2ui": [
            {
                "version": WIRE_VERSION[version],
                "callAgentFunction": {
                    "surfaceId": "s",
                    "functionCallId": "fc-1",
                    "callFunction": {"@call": name, "args": args},
                },
            }
        ]
    }
    if user_message is not None:
        body["messages"] = [{"role": "user", "content": user_message}]
    return await post_jsonl(app, body), config


@pytest.mark.asyncio
class TestCallAgentFunction:
    async def test_registered_function_answers_with_its_value_and_skips_agent(self) -> None:
        @a2ui_action
        def typeahead(prefix: str) -> list[str]:
            return ["apple", "application"]

        messages, config = await _call_function("typeahead", {"prefix": "app"}, typeahead)

        assert config.calls == []
        assert messages == [
            {
                "version": "1.0",
                "agentFunctionResponse": {"functionCallId": "fc-1", "value": ["apple", "application"]},
            },
        ]

    async def test_none_result_is_answered_with_a_null_value(self) -> None:
        @a2ui_action
        def noop() -> None:
            return None

        messages, config = await _call_function("noop", {}, noop)

        assert config.calls == []
        assert messages == [
            {"version": "1.0", "agentFunctionResponse": {"functionCallId": "fc-1", "value": None}},
        ]

    async def test_models_are_serialized_to_json(self) -> None:
        class Provider(BaseModel):
            id: str

        @a2ui_action
        def lookup(provider_id: str) -> Provider:
            return Provider(id=provider_id)

        messages, config = await _call_function("lookup", {"provider_id": "PRV-1"}, lookup)

        assert config.calls == []
        assert messages == [
            {
                "version": "1.0",
                "agentFunctionResponse": {"functionCallId": "fc-1", "value": {"id": "PRV-1"}},
            },
        ]

    async def test_unknown_function_is_answered_with_an_error(self) -> None:
        messages, config = await _call_function("missing", {})

        assert config.calls == []
        assert messages == [
            {
                "version": "1.0",
                "agentFunctionResponse": {
                    "functionCallId": "fc-1",
                    "error": {"code": "UNKNOWN_FUNCTION", "message": "Unknown function 'missing'."},
                },
            },
        ]

    async def test_invalid_arguments_are_answered_with_an_error(self) -> None:
        @a2ui_action
        def typeahead(prefix: str) -> str:
            return prefix

        messages, config = await _call_function("typeahead", {}, typeahead)

        assert config.calls == []
        assert messages == [
            {
                "version": "1.0",
                "agentFunctionResponse": {
                    "functionCallId": "fc-1",
                    "error": {
                        "code": "INVALID_FUNCTION_CALL",
                        "message": "Invalid arguments for function 'typeahead'.",
                    },
                },
            },
        ]

    async def test_framework_owned_arguments_are_invalid_even_with_extras(self) -> None:
        @a2ui_action
        def caption(label: Annotated[str, Inject(default="sample")], **extras: object) -> str:
            return label

        messages, config = await _call_function("caption", {"label": "sample"}, caption)

        assert config.calls == []
        assert messages == [
            {
                "version": "1.0",
                "agentFunctionResponse": {
                    "functionCallId": "fc-1",
                    "error": {
                        "code": "INVALID_FUNCTION_CALL",
                        "message": "Invalid arguments for function 'caption'.",
                    },
                },
            },
        ]

    async def test_failing_handler_does_not_leak_its_message(self) -> None:
        @a2ui_action
        def boom() -> str:
            raise ValueError("backend down")

        messages, config = await _call_function("boom", {}, boom)

        assert config.calls == []
        assert messages == [
            {
                "version": "1.0",
                "agentFunctionResponse": {
                    "functionCallId": "fc-1",
                    "error": {"code": "FUNCTION_FAILED", "message": "Function 'boom' failed."},
                },
            },
        ]

    async def test_returned_messages_precede_the_response(self) -> None:
        @a2ui_action
        def refresh() -> JsonObject:
            return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 3}}

        messages, config = await _call_function("refresh", {}, refresh)

        assert config.calls == []
        assert messages == [
            {
                "version": "1.0",
                "updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 3},
            },
            {"version": "1.0", "agentFunctionResponse": {"functionCallId": "fc-1", "value": None}},
        ]

    async def test_call_before_v1_0_is_left_to_the_agent_unanswered(self) -> None:
        @a2ui_action
        def typeahead(prefix: str) -> str:
            return prefix

        messages, config = await _call_function("typeahead", {"prefix": "a"}, typeahead, version="v0.9")

        assert messages == [{"text": "ok"}]
        assert len(config.calls) == 1

    async def test_call_alongside_a_user_message_also_runs_the_agent(self) -> None:
        @a2ui_action
        def typeahead(prefix: str) -> str:
            return prefix

        messages, config = await _call_function("typeahead", {"prefix": "a"}, typeahead, user_message="and then?")

        assert len(config.calls) == 1
        assert messages == [
            {"version": "1.0", "agentFunctionResponse": {"functionCallId": "fc-1", "value": "a"}},
            {"text": "ok"},
        ]
