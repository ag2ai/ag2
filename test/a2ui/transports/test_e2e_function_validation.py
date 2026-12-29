# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from ag2 import Agent
from ag2.a2ui import a2ui_action
from ag2.a2ui._types import FunctionResponseContent, JsonObject, JsonSchema, JsonValue
from ag2.events import ModelRequest
from ag2.testing import TestConfig, TrackingConfig

from .._helpers import post_jsonl
from ._helpers import call_agent_function, function_server

pytestmark = pytest.mark.asyncio

_CUSTOM_ID = "https://example.com/catalog.json"
_BASIC_ID = "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json"


def _catalog(*names: str, allowed_callers: str = "agentOnly") -> JsonSchema:
    functions: JsonObject = {
        name: {
            "type": "object",
            "returnType": "string",
            "allowedCallers": allowed_callers,
            "properties": {"@call": {"const": name}},
            "required": ["@call"],
        }
        for name in names
    }
    return {"$id": _CUSTOM_ID, "functions": functions}


async def test_empty_function_name_receives_an_unknown_function_reply() -> None:
    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    app = function_server(Agent("ui", config=tracking))

    messages = await call_agent_function(app, {"@call": "", "args": {}})

    assert messages == [
        {
            "version": "1.0",
            "agentFunctionResponse": {
                "functionCallId": "fc-1",
                "error": {"code": "UNKNOWN_FUNCTION", "message": "Unknown function ''."},
            },
        }
    ]
    assert tracking.calls == []


async def test_empty_function_call_id_is_preserved_in_the_rpc_reply() -> None:
    @a2ui_action
    def lookup() -> str:
        return "found"

    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    app = function_server(Agent("ui", config=tracking), lookup)

    messages = await call_agent_function(app, {"@call": "lookup", "args": {}}, call_id="")

    assert messages == [{"version": "1.0", "agentFunctionResponse": {"functionCallId": "", "value": "found"}}]
    assert tracking.calls == []


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"value": "Berlin"}, "Berlin"),
        ({"error": {"code": "FAILED", "message": "Location unavailable"}}, "Location unavailable"),
    ],
)
async def test_renderer_result_with_empty_call_id_reaches_the_model(result: JsonObject, expected: str) -> None:
    tracking = TrackingConfig(TestConfig("Recorded."))
    app = function_server(Agent("ui", config=tracking))

    messages = await post_jsonl(
        app, {"a2ui": [{"version": "1.0", "rendererFunctionResponse": {"functionCallId": "", **result}}]}
    )

    assert messages == [{"text": "Recorded."}]
    [call] = tracking.calls
    [sent] = call.messages
    assert isinstance(sent, ModelRequest)
    prompt = " ".join(call.input_texts)
    assert "id=)" in prompt
    assert expected in prompt


@pytest.mark.parametrize("args", [None, ["cancel"], "cancel", 7, True])
async def test_non_object_function_arguments_do_not_execute_handler(args: JsonValue) -> None:
    calls: list[str] = []

    @a2ui_action
    def submit(choice: str = "default") -> str:
        calls.append(choice)
        return choice

    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    app = function_server(Agent("ui", config=tracking), submit)

    messages = await call_agent_function(app, {"@call": "submit", "args": args})

    assert calls == []
    assert tracking.calls == []
    assert messages == [
        {
            "version": "1.0",
            "agentFunctionResponse": {
                "functionCallId": "fc-1",
                "error": {"code": "INVALID_FUNCTION_CALL", "message": "Invalid arguments for function 'submit'."},
            },
        }
    ]


async def test_unknown_function_argument_does_not_execute_handler_defaults() -> None:
    calls: list[int] = []

    @a2ui_action
    def buy(count: int = 1) -> int:
        calls.append(count)
        return count

    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    app = function_server(Agent("ui", config=tracking), buy)

    messages = await call_agent_function(app, {"@call": "buy", "args": {"coutn": 5}})

    assert calls == []
    assert tracking.calls == []
    assert messages == [
        {
            "version": "1.0",
            "agentFunctionResponse": {
                "functionCallId": "fc-1",
                "error": {"code": "INVALID_FUNCTION_CALL", "message": "Invalid arguments for function 'buy'."},
            },
        }
    ]


async def test_function_accepting_extra_keywords_receives_them() -> None:
    @a2ui_action
    def collect(**values: object) -> str:
        value = values["value"]
        assert isinstance(value, str)
        return value

    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    app = function_server(Agent("ui", config=tracking), collect)

    messages = await call_agent_function(app, {"@call": "collect", "args": {"value": "ok"}})

    assert messages == [{"version": "1.0", "agentFunctionResponse": {"functionCallId": "fc-1", "value": "ok"}}]
    assert tracking.calls == []


@pytest.mark.parametrize("call", [{"@call": "submit"}, {"@call": "submit", "args": {}}], ids=["omitted", "empty"])
async def test_omitted_or_empty_function_arguments_use_handler_defaults(call: JsonObject) -> None:
    @a2ui_action
    def submit(choice: str = "default") -> str:
        return choice

    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    app = function_server(Agent("ui", config=tracking), submit)

    messages = await call_agent_function(app, call)

    assert messages == [{"version": "1.0", "agentFunctionResponse": {"functionCallId": "fc-1", "value": "default"}}]
    assert tracking.calls == []


@pytest.mark.parametrize("catalog_id", [None, _CUSTOM_ID, "https://unrelated.example/catalog.json"])
async def test_function_calls_resolve_only_in_the_active_catalog(catalog_id: str | None) -> None:
    calls: list[str] = []

    @a2ui_action
    def lookup(choice: str = "default") -> str:
        calls.append(choice)
        return choice

    call: JsonObject = {"@call": "lookup", "args": {}}
    if catalog_id is not None:
        call["catalogId"] = catalog_id
    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    app = function_server(
        Agent("ui", config=tracking), lookup, catalog=_catalog("lookup", allowed_callers="rendererOrAgent")
    )

    messages = await call_agent_function(app, call)

    if catalog_id in (None, _CUSTOM_ID):
        assert calls == ["default"]
        expected: FunctionResponseContent = {"functionCallId": "fc-1", "value": "default"}
    else:
        assert calls == []
        expected = {
            "functionCallId": "fc-1",
            "error": {"code": "UNKNOWN_FUNCTION", "message": "Unknown function 'lookup'."},
        }
    assert messages == [{"version": "1.0", "agentFunctionResponse": expected}]
    assert tracking.calls == []


@pytest.mark.parametrize("catalog_id", [None, 42, True, [], ["https://foreign.example/catalog.json"], {}])
async def test_invalid_catalog_override_does_not_execute_handler(catalog_id: JsonValue) -> None:
    calls: list[str] = []

    @a2ui_action
    def lookup() -> str:
        calls.append("called")
        return "ok"

    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    app = function_server(Agent("ui", config=tracking), lookup)

    messages = await call_agent_function(app, {"@call": "lookup", "args": {}, "catalogId": catalog_id})

    assert calls == []
    assert tracking.calls == []
    assert messages == [
        {
            "version": "1.0",
            "agentFunctionResponse": {
                "functionCallId": "fc-1",
                "error": {"code": "INVALID_FUNCTION_CALL", "message": "Invalid catalogId for function 'lookup'."},
            },
        }
    ]


@pytest.mark.parametrize("message_key", ["createSurface", "updateComponents"])
@pytest.mark.parametrize("binding", ["property", "action", "nested"])
async def test_agent_only_bindings_trigger_a_corrective_retry(message_key: str, binding: str) -> None:
    call: JsonObject = {"@call": "lookup"}
    components: list[JsonObject]
    if binding == "action":
        components = [
            {"id": "root", "component": "Button", "child": "label", "action": {"functionCall": call}},
            {"id": "label", "component": "Text", "text": "Lookup"},
        ]
    else:
        value: JsonObject = {"@call": "formatString", "args": {"value": call}} if binding == "nested" else call
        components = [{"id": "root", "component": "Text", "text": value}]
    operation = {"version": "1.0", message_key: {"surfaceId": "s", "components": components}}
    tracking = TrackingConfig(TestConfig(f"<a2ui-json>{json.dumps(operation)}</a2ui-json>", "Corrected."))
    app = function_server(Agent("ui", config=tracking), catalog=_catalog("lookup"))

    messages = await post_jsonl(app, {"messages": [{"role": "user", "content": "Show lookup"}]})

    assert messages == [{"text": "Corrected."}]
    assert len(tracking.calls) == 2


@pytest.mark.parametrize("allowed_callers", ["rendererOnly", "rendererOrAgent"])
async def test_renderer_callable_bindings_are_emitted(allowed_callers: str) -> None:
    operation = {
        "version": "1.0",
        "createSurface": {
            "surfaceId": "s",
            "components": [{"id": "root", "component": "Text", "text": {"@call": "lookup"}}],
        },
    }
    tracking = TrackingConfig(TestConfig(f"<a2ui-json>{json.dumps(operation)}</a2ui-json>"))
    app = function_server(Agent("ui", config=tracking), catalog=_catalog("lookup", allowed_callers=allowed_callers))

    messages = await post_jsonl(app, {"messages": [{"role": "user", "content": "Show lookup"}]})

    assert messages == [operation]
    assert len(tracking.calls) == 1


async def test_agent_only_rpc_and_literal_call_objects_are_emitted() -> None:
    operations = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "s",
                "dataModel": {"literal": {"@call": "lookup"}},
                "metadata": {"extensions": {"literal": {"@call": "lookup"}}},
                "components": [
                    {
                        "id": "root",
                        "component": "Text",
                        "text": "Lookup",
                        "metadata": {"extensions": {"literal": {"@call": "lookup"}}},
                    }
                ],
            },
        },
        {
            "version": "1.0",
            "callRendererFunction": {
                "functionCallId": "fc-1",
                "callFunction": {"@call": "lookup", "catalogId": _CUSTOM_ID},
            },
        },
    ]
    tracking = TrackingConfig(TestConfig(f"<a2ui-json>{json.dumps(operations)}</a2ui-json>"))
    app = function_server(Agent("ui", config=tracking), catalog=_catalog("lookup"))

    messages = await post_jsonl(app, {"messages": [{"role": "user", "content": "Look up"}]})

    assert messages == operations
    assert len(tracking.calls) == 1


@pytest.mark.parametrize(
    ("catalog_id", "binding", "retry"),
    [
        pytest.param(_BASIC_ID, False, True, id="basic_rpc"),
        pytest.param(_BASIC_ID, True, False, id="basic_binding"),
        pytest.param(_CUSTOM_ID, False, False, id="custom_rpc"),
        pytest.param(_CUSTOM_ID, True, True, id="custom_binding"),
        pytest.param("https://unknown.example/catalog.json", False, True, id="unknown_rpc"),
    ],
)
async def test_function_schema_and_callers_follow_the_explicit_catalog(
    catalog_id: str, binding: bool, retry: bool
) -> None:
    catalog: JsonSchema = {
        "$id": _CUSTOM_ID,
        "functions": {
            "openUrl": {
                "type": "object",
                "returnType": "void",
                "allowedCallers": "agentOnly",
                "properties": {
                    "@call": {"const": "openUrl"},
                    "args": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
                },
                "required": ["@call", "args"],
            }
        },
    }
    call = {"@call": "openUrl", "catalogId": catalog_id, "args": {"url": "https://example.com"}}
    if binding:
        operation = {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "s",
                "catalogId": _CUSTOM_ID,
                "components": [
                    {"id": "root", "component": "Button", "child": "label", "action": {"functionCall": call}},
                    {"id": "label", "component": "Text", "text": "Open"},
                ],
            },
        }
    else:
        operation = {"version": "1.0", "callRendererFunction": {"functionCallId": "fc-1", "callFunction": call}}
    tracking = TrackingConfig(TestConfig(f"<a2ui-json>{json.dumps(operation)}</a2ui-json>", "Corrected."))
    app = function_server(Agent("ui", config=tracking), catalog=catalog)

    messages = await post_jsonl(app, {"messages": [{"role": "user", "content": "Open the page"}]})

    if retry:
        assert messages == [{"text": "Corrected."}]
        assert len(tracking.calls) == 2
    else:
        assert messages == [operation]
        assert len(tracking.calls) == 1


async def test_identical_renderer_call_ids_do_not_mix_function_names_between_clients() -> None:
    operations = [
        {
            "version": "1.0",
            "callRendererFunction": {
                "functionCallId": "fc-1",
                "callFunction": {"@call": name, "catalogId": _CUSTOM_ID},
            },
        }
        for name in ("lookup", "otherLookup")
    ]
    replies = [f"<a2ui-json>{json.dumps(operation)}</a2ui-json>" for operation in operations]
    tracking = TrackingConfig(TestConfig(*replies, "Recorded.", persistent=True))
    app = function_server(Agent("ui", config=tracking), catalog=_catalog("lookup", "otherLookup"))
    for operation in operations:
        messages = await post_jsonl(app, {"messages": [{"role": "user", "content": "Look up"}]})
        assert messages == [operation]

    await post_jsonl(
        app, {"a2ui": [{"version": "1.0", "rendererFunctionResponse": {"functionCallId": "fc-1", "value": 23}}]}
    )

    [_, _, call] = tracking.calls
    [sent] = call.messages
    assert isinstance(sent, ModelRequest)
    text = " ".join(call.input_texts)
    assert "fc-1" in text
    assert "23" in text
    assert "function=otherLookup" not in text
