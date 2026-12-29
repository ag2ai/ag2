# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Awaitable, Callable
from typing import Annotated

import pytest
from pydantic import BaseModel, ValidationError

from ag2 import Agent, Depends, Inject
from ag2.a2ui import A2UIServer, a2ui_action
from ag2.a2ui._types import JsonObject
from ag2.events import ToolCallEvent
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import call_agent_function, function_server

pytestmark = pytest.mark.asyncio


class BackendRecord(BaseModel):
    quantity: int


def _backend_record(quantity: int, state: Annotated[dict[str, int], Inject("state")]) -> BackendRecord:
    state["calls"] += 1
    return BackendRecord.model_validate({"quantity": "invalid backend value"})


def _read_backend(quantity: int, state: Annotated[dict[str, int], Inject("state")]) -> JsonObject:
    return _backend_record(quantity, state).model_dump()


async def _read_backend_async(quantity: int, state: Annotated[dict[str, int], Inject("state")]) -> JsonObject:
    return _read_backend(quantity, state)


def _read_backend_dependency(record: Annotated[BackendRecord, Depends(_backend_record)]) -> JsonObject:
    return record.model_dump()


async def _read_backend_dependency_async(record: Annotated[BackendRecord, Depends(_backend_record)]) -> JsonObject:
    return record.model_dump()


def _replacement_backend_record(quantity: int) -> BackendRecord:
    return BackendRecord(quantity=quantity * 2)


async def _post_function(app: A2UIServer, quantity: int | str) -> list[JsonObject]:
    return await call_agent_function(
        app, {"@call": "read_backend", "args": {"quantity": quantity}}, call_id="backend-1"
    )


@pytest.mark.parametrize(
    ("handler", "sync_to_thread"),
    [
        pytest.param(_read_backend_async, True, id="async"),
        pytest.param(_read_backend, True, id="threaded"),
        pytest.param(_read_backend, False, id="inline"),
        pytest.param(_read_backend_dependency_async, True, id="async_dependency"),
        pytest.param(_read_backend_dependency, True, id="threaded_dependency"),
        pytest.param(_read_backend_dependency, False, id="inline_dependency"),
    ],
)
@pytest.mark.parametrize(
    ("quantity", "expected_calls", "error"),
    [
        pytest.param(
            1,
            1,
            {"code": "FUNCTION_FAILED", "message": "Function 'read_backend' failed."},
            id="backend_validation_error",
        ),
        pytest.param(
            "invalid input",
            0,
            {"code": "INVALID_FUNCTION_CALL", "message": "Invalid arguments for function 'read_backend'."},
            id="invalid_input_rejected_before_handler_runs",
        ),
    ],
)
async def test_function_validation_errors(
    handler: Callable[..., JsonObject | Awaitable[JsonObject]],
    sync_to_thread: bool,
    quantity: int | str,
    expected_calls: int,
    error: JsonObject,
) -> None:
    action = a2ui_action(handler, name="read_backend", sync_to_thread=sync_to_thread)
    state = {"calls": 0}
    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    app = function_server(Agent("ui", config=tracking, dependencies={"state": state}), action)

    messages = await _post_function(app, quantity)

    assert messages == [{"version": "1.0", "agentFunctionResponse": {"functionCallId": "backend-1", "error": error}}]
    assert state == {"calls": expected_calls}
    assert tracking.calls == []


@pytest.mark.parametrize("action_first", [True, False])
async def test_action_and_tool_keep_their_validation_errors_when_sharing_a_dependency(action_first: bool) -> None:
    state = {"calls": 0}
    action = a2ui_action(_read_backend_dependency, name="read_backend") if action_first else None
    agent = Agent(
        "ui",
        config=TestConfig(
            ToolCallEvent(name="_read_backend_dependency", arguments=json.dumps({"quantity": "invalid input"})),
            "unused",
        ),
        dependencies={"state": state},
        tools=[_read_backend_dependency],
    )
    if action is None:
        action = a2ui_action(_read_backend_dependency, name="read_backend")
    app = function_server(agent, action)

    messages = await _post_function(app, "invalid input")

    assert messages == [
        {
            "version": "1.0",
            "agentFunctionResponse": {
                "functionCallId": "backend-1",
                "error": {"code": "INVALID_FUNCTION_CALL", "message": "Invalid arguments for function 'read_backend'."},
            },
        }
    ]
    with pytest.raises(ValidationError):
        await agent.ask("Run the tool")
    assert state == {"calls": 0}


async def test_action_uses_agent_dependency_overrides_with_its_own_dependency_models() -> None:
    action = a2ui_action(_read_backend_dependency, name="read_backend")
    tracking = TrackingConfig(TestConfig("UNEXPECTED MODEL CALL"))
    agent = Agent("ui", config=tracking)
    agent.dependency_provider.override(_backend_record, _replacement_backend_record)
    app = function_server(agent, action)

    messages = await _post_function(app, 2)

    assert messages == [
        {
            "version": "1.0",
            "agentFunctionResponse": {"functionCallId": "backend-1", "value": {"quantity": 4}},
        }
    ]
    assert tracking.calls == []
