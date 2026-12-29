# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Annotated

from dirty_equals import IsPartialDataclass

from ag2 import Agent, Inject
from ag2.events import ModelRequest, TextInput, ToolCallEvent, ToolErrorEvent, ToolResultEvent, ToolResultsEvent
from ag2.extensions.tealtiger import GovernanceMode, GovernancePolicy, TealTigerMiddleware
from ag2.testing import ModelCall, TestConfig, TrackingConfig
from ag2.tools import tool


def call(name: str, **arguments: object) -> ToolCallEvent:
    return ToolCallEvent(name, arguments=json.dumps(arguments))


def results_sent_to_model(turn: ModelCall) -> list[ToolResultEvent]:
    batch = turn.messages[-1]
    assert isinstance(batch, ToolResultsEvent)
    assert all(not event.result.final for event in batch.results)
    return batch.results


def assert_denied(result: ToolResultEvent, request: ToolCallEvent, reason: str, decision_id: str) -> None:
    message = f"[GOVERNANCE DENIED] Tool '{request.name}' blocked. Reason: {reason}. Decision ID: {decision_id}"
    expected = ToolErrorEvent.from_call(request, error=Exception(message))
    assert type(result) is ToolErrorEvent
    assert result == expected
    # ToolErrorEvent equality compares the exception, not the model-facing parts.
    assert result.result == expected.result


async def record(executions: Annotated[list[tuple[object, str]], Inject()], query: object = "", label: str = "") -> str:
    executions.append((query, label))
    return "found"


async def check_call(
    policies: list[GovernancePolicy],
    request: ToolCallEvent,
    *,
    denial: str | None = None,
    risk: int = 0,
    mode: GovernanceMode = GovernanceMode.ENFORCE,
) -> None:
    """Check one pre-execution decision against the tool body, model input and receipt."""
    governance = TealTigerMiddleware(policies, mode=mode)
    config = TrackingConfig(TestConfig(request, "Done", raise_tool_errors=False))
    agent = Agent("assistant", config=config, tools=[tool(record, name=request.name)], middleware=[governance])
    executions: list[tuple[object, str]] = []

    reply = await agent.ask("Look it up", dependencies={"executions": executions})

    assert reply.body == "Done"
    first, follow_up = config.calls
    assert first.messages == (ModelRequest([TextInput("Look it up")]),)
    [result] = results_sent_to_model(follow_up)
    [decision] = governance.decisions
    blocked = denial is not None and mode == GovernanceMode.ENFORCE
    action = "DENY" if denial else "ALLOW"
    reason = denial or ("OBSERVE_PASSTHROUGH" if mode == GovernanceMode.OBSERVE else "POLICY_ALLOW")
    assert decision == IsPartialDataclass(
        action=action,
        mode=mode.value,
        agent_name="assistant",
        tool_name=request.name,
        reason_codes=[reason],
        risk_score=risk,
    )
    assert governance.deny_count == int(denial is not None)
    assert governance.receipts == [
        IsPartialDataclass(
            decision_id=decision.decision_id,
            action=action,
            agent_name="assistant",
            tool_name=request.name,
            reason_codes=[reason],
            risk_score=risk,
            execution_outcome="blocked" if blocked else "executed",
        )
    ]
    if blocked:
        assert executions == []
        assert_denied(result, request, reason, decision.decision_id)
        assert governance.total_cost == 0
    else:
        arguments = request.serialized_arguments
        assert executions == [(arguments.get("query", ""), arguments.get("label", ""))]
        assert type(result) is ToolResultEvent
        assert result == ToolResultEvent.from_call(request, "found")
        assert governance.total_cost == governance.cost_per_call
