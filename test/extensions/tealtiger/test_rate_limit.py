# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from time import monotonic
from typing import Annotated

import pytest
from dirty_equals import IsPartialDataclass, IsStr
from freezegun import freeze_time

from ag2 import Agent, Inject
from ag2.events import TextInput, ToolCallEvent, ToolErrorEvent, ToolResultEvent, render_for_prompt
from ag2.extensions.tealtiger import GovernanceDecision, GovernanceMode, GovernancePolicy, TealTigerMiddleware
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools import tool
from test.extensions._helpers import lazy_modules

from ._helpers import assert_denied, results_sent_to_model


async def search() -> str:
    return "results"


async def gated_search(gate: Annotated[Gate, Inject()]) -> str:
    await gate.pause()
    return "results"


async def check_limits(governance: TealTigerMiddleware, names: list[str], actions: list[str]) -> None:
    requests = [ToolCallEvent(name) for name in names]
    config = TrackingConfig(TestConfig(*requests, "Done", raise_tool_errors=False))
    tools = [tool(search, name=name) for name in dict.fromkeys(names)]
    agent = Agent("assistant", config=config, tools=tools, middleware=[governance])

    async with asyncio.timeout(5):
        reply = await agent.ask("Run the queries")

    assert reply.body == "Done"
    assert [decision.action for decision in governance.decisions] == actions
    assert config.calls[0].input_texts == ("Run the queries",)
    executed = 0
    for request, turn, decision, receipt in zip(
        requests, config.calls[1:], governance.decisions, governance.receipts, strict=True
    ):
        [result] = results_sent_to_model(turn)
        assert decision.tool_name == request.name
        assert decision.mode == governance.mode.value
        if decision.action == "DENY":
            assert decision == IsPartialDataclass(reason_codes=["RATE_LIMIT_EXCEEDED"], risk_score=70)
        elif governance.mode == GovernanceMode.OBSERVE:
            assert decision.reason_codes == ["OBSERVE_PASSTHROUGH"]
        else:
            assert decision.reason_codes == ["POLICY_ALLOW"]
        if decision.action == "DENY" and governance.mode == GovernanceMode.ENFORCE:
            assert_denied(result, request, "RATE_LIMIT_EXCEEDED", decision.decision_id)
            assert receipt.execution_outcome == "blocked"
        else:
            assert type(result) is ToolResultEvent
            assert result == ToolResultEvent.from_call(request, "results")
            assert receipt.execution_outcome == "executed"
            executed += 1
    assert governance.total_cost == pytest.approx(executed * governance.cost_per_call)


class TestRateLimitPolicy:
    @pytest.mark.parametrize("count", [0, -1, True])
    def test_invalid_max_calls(self, count: int) -> None:
        with pytest.raises(ValueError, match="`max_calls` must be a positive integer"):
            GovernancePolicy.rate_limit(count, 60)

    @pytest.mark.parametrize("seconds", [0, -1.0, False])
    def test_invalid_window_or_maximum_wait(self, seconds: float) -> None:
        with pytest.raises(ValueError, match="`window_seconds` must be a positive number"):
            GovernancePolicy.rate_limit(5, seconds)
        with pytest.raises(ValueError, match="`max_wait_seconds` must be a positive number"):
            GovernancePolicy.rate_limit(5, 60, max_wait_seconds=seconds)

    def test_empty_scope(self) -> None:
        with pytest.raises(ValueError, match="`tool` must not be empty"):
            GovernancePolicy.rate_limit(5, 60, tool="")

    def test_unknown_action(self) -> None:
        with pytest.raises(ValueError, match="'wait' or 'deny'"):
            GovernancePolicy.rate_limit(5, 60, on_exceeded="throttle")


@pytest.mark.asyncio
class TestRateLimitScopes:
    @pytest.mark.parametrize(
        ("policies", "names", "actions"),
        [
            ([GovernancePolicy.rate_limit(2, 60, on_exceeded="deny")], ["search"] * 3, ["ALLOW", "ALLOW", "DENY"]),
            (
                [GovernancePolicy.rate_limit(1, 60, tool="search", on_exceeded="deny")],
                ["search", "search", "read_file", "read_file"],
                ["ALLOW", "DENY", "ALLOW", "ALLOW"],
            ),
            (
                [GovernancePolicy.rate_limit(2, 60, tool="db_*", on_exceeded="deny")],
                ["db_read", "db_write", "db_read"],
                ["ALLOW", "ALLOW", "DENY"],
            ),
            (
                [
                    GovernancePolicy.rate_limit(2, 60, on_exceeded="deny"),
                    GovernancePolicy.rate_limit(1, 60, tool="send_email", on_exceeded="deny"),
                ],
                ["send_email", "send_email", "search", "search"],
                ["ALLOW", "DENY", "ALLOW", "DENY"],
            ),
            ([GovernancePolicy.rate_limit(1, 3600, max_wait_seconds=0.05)], ["search"] * 2, ["ALLOW", "DENY"]),
        ],
        ids=["global", "exact", "glob", "blocked-call-does-not-use-global-slot", "wait-exceeds-cap"],
    )
    async def test_only_over_limit_calls_return_errors(
        self, policies: list[GovernancePolicy], names: list[str], actions: list[str]
    ) -> None:
        await check_limits(TealTigerMiddleware(policies), names, actions)

    @pytest.mark.parametrize(("scope", "limit"), [(None, 4), ("db_*", 3)])
    async def test_same_scope_policies_count_each_call_once(self, scope: str | None, limit: int) -> None:
        governance = TealTigerMiddleware([
            GovernancePolicy.rate_limit(limit, 60, tool=scope, on_exceeded="deny"),
            GovernancePolicy.rate_limit(100, 3600, tool=scope, on_exceeded="deny"),
        ])

        await check_limits(governance, ["db_read"] * (limit + 1), ["ALLOW"] * limit + ["DENY"])

    @pytest.mark.parametrize("short_first", [True, False])
    async def test_expired_short_window_does_not_prune_the_long_window(self, short_first: bool) -> None:
        short = GovernancePolicy.rate_limit(1, 0.5, on_exceeded="deny")
        long = GovernancePolicy.rate_limit(3, 86_400, on_exceeded="deny")
        governance = TealTigerMiddleware([short, long] if short_first else [long, short])

        # Advance beyond the short window on every clock read, independent of OS clock resolution.
        with freeze_time(real_asyncio=True, auto_tick_seconds=1, ignore=lazy_modules()):
            await check_limits(governance, ["search"] * 4, ["ALLOW", "ALLOW", "ALLOW", "DENY"])

    async def test_monitor_counts_a_would_be_denial_towards_the_global_limit(self) -> None:
        # The second search exceeds its scope but still executes. Only if it counts
        # towards the global limit will the otherwise unrestricted read trip it.
        governance = TealTigerMiddleware(
            [GovernancePolicy.rate_limit(1, 60, tool="search"), GovernancePolicy.rate_limit(2, 60)],
            mode=GovernanceMode.MONITOR,
        )

        await check_limits(governance, ["search", "search", "read_file"], ["ALLOW", "DENY", "DENY"])

    async def test_rate_limit_denial_leaves_budget_for_another_tool(self) -> None:
        governance = TealTigerMiddleware(
            [GovernancePolicy.rate_limit(1, 60, tool="search", on_exceeded="deny")],
            budget_limit=2.0,
            cost_per_call=1.0,
        )

        await check_limits(governance, ["search", "search", "read_file"], ["ALLOW", "DENY", "ALLOW"])

    async def test_observe_skips_limits(self) -> None:
        decisions: list[GovernanceDecision] = []
        governance = TealTigerMiddleware(
            [GovernancePolicy.rate_limit(1, 60, on_exceeded="deny")],
            mode=GovernanceMode.OBSERVE,
            on_decision=decisions.append,
        )

        await check_limits(governance, ["search", "search"], ["ALLOW", "ALLOW"])
        assert decisions == governance.decisions

    async def test_denial_is_abbreviated_in_diagnostics_but_not_in_the_model_prompt(self) -> None:
        governance = TealTigerMiddleware([GovernancePolicy.rate_limit(1, 60, on_exceeded="deny")])
        denied = ToolCallEvent("search")
        config = TrackingConfig(TestConfig(ToolCallEvent("search"), denied, "done", raise_tool_errors=False))
        agent = Agent("assistant", config=config, tools=[search], middleware=[governance])

        await agent.ask("Search twice")

        _, _, follow_up = config.calls
        [result] = results_sent_to_model(follow_up)
        _, decision = governance.decisions
        assert_denied(result, denied, "RATE_LIMIT_EXCEEDED", decision.decision_id)
        [part] = result.result.parts
        assert isinstance(part, TextInput)
        batch = follow_up.messages[-1]
        diagnostic = repr(batch)
        assert "GOVERNANCE DENIED" in diagnostic
        assert f"(len={len(part.content)})" in diagnostic
        assert decision.decision_id not in diagnostic
        assert part.content in render_for_prompt(batch)

    async def test_provider_can_propagate_the_denial_to_the_caller(self) -> None:
        governance = TealTigerMiddleware([GovernancePolicy.rate_limit(1, 60, on_exceeded="deny")])
        first, second = ToolCallEvent("search"), ToolCallEvent("search")
        config = TrackingConfig(TestConfig(first, second, "Done"))
        agent = Agent("assistant", config=config, tools=[search], middleware=[governance])

        with pytest.raises(Exception, match=r"\[GOVERNANCE DENIED\].*RATE_LIMIT_EXCEEDED"):
            await agent.ask("Search twice")

        assert governance.deny_count == 1
        [result] = results_sent_to_model(config.calls[-1])
        assert_denied(result, second, "RATE_LIMIT_EXCEEDED", governance.decisions[-1].decision_id)


@pytest.mark.asyncio
class TestParallelCalls:
    async def test_default_throttle_waits_for_a_slot_without_a_model_retry(self) -> None:
        gate = Gate()
        requests = [ToolCallEvent("gated_search") for _ in range(2)]
        governance = TealTigerMiddleware([GovernancePolicy.rate_limit(1, 0.1)])
        config = TrackingConfig(TestConfig(requests, "Done", raise_tool_errors=False))
        agent = Agent("assistant", config=config, tools=[gated_search], middleware=[governance])

        async with asyncio.TaskGroup() as group:
            started = monotonic()
            task = group.create_task(agent.ask("Search twice", dependencies={"gate": gate}))
            await gate.wait_until_running(2)
            admitted = monotonic()
            gate.release()

        assert admitted - started >= 0.09
        assert task.result().body == "Done"
        _, follow_up = config.calls
        results = results_sent_to_model(follow_up)
        assert all(type(result) is ToolResultEvent for result in results)
        assert results == [ToolResultEvent.from_call(request, "results") for request in requests]
        first, delayed = governance.decisions
        assert first == IsPartialDataclass(action="ALLOW", reason_codes=["POLICY_ALLOW"])
        assert delayed.action == "ALLOW"
        allowed, *waits = delayed.reason_codes
        assert allowed == "POLICY_ALLOW"
        assert waits and all(wait == IsStr(regex=r"RATE_LIMIT_WAIT:\d+\.\d+s") for wait in waits)
        assert governance.total_cost == pytest.approx(2 * governance.cost_per_call)

    @pytest.mark.parametrize(
        ("policies", "budget"),
        [
            pytest.param([GovernancePolicy.cost_limit(2.0)], float("inf"), id="cost_limit"),
            pytest.param([], 2.0, id="budget_limit"),
        ],
    )
    async def test_waiting_calls_reserve_budget(self, policies: list[GovernancePolicy], budget: float) -> None:
        governance = TealTigerMiddleware(
            [*policies, GovernancePolicy.rate_limit(1, 0.1)], budget_limit=budget, cost_per_call=1.0
        )
        requests = [ToolCallEvent("search") for _ in range(4)]
        config = TrackingConfig(TestConfig(requests, "Done", raise_tool_errors=False))
        agent = Agent("assistant", config=config, tools=[search], middleware=[governance])

        await agent.ask("Search four times")

        assert governance.total_cost == 2.0
        decisions = governance.decisions
        assert any(code.startswith("RATE_LIMIT_WAIT:") for decision in decisions for code in decision.reason_codes)
        denied = [decision.reason_codes for decision in decisions if decision.action == "DENY"]
        assert denied == [["BUDGET_EXCEEDED"], ["BUDGET_EXCEEDED"]]
        _, follow_up = config.calls
        results = results_sent_to_model(follow_up)
        assert sum(type(result) is ToolResultEvent for result in results) == 2
        assert sum(type(result) is ToolErrorEvent for result in results) == 2

    async def test_cancellation_refunds_only_the_waiting_call(self) -> None:
        gate = Gate()
        governance = TealTigerMiddleware([GovernancePolicy.rate_limit(1, 60)], cost_per_call=1.0)
        requests = [ToolCallEvent("gated_search") for _ in range(2)]
        agent = Agent("assistant", config=TestConfig(requests, "Done"), tools=[gated_search], middleware=[governance])

        async with asyncio.TaskGroup() as group:
            task = group.create_task(agent.ask("Search twice", dependencies={"gate": gate}))
            await gate.wait_until_running()
            # Both calls have reserved budget, but only one has entered the tool.
            assert governance.total_cost == 2.0
            task.cancel()

        assert task.cancelled()
        assert gate.cancelled
        assert gate.peak == 1
        assert governance.total_cost == 1.0

    async def test_in_flight_calls_reserve_slots_before_the_tool_finishes(self) -> None:
        gate = Gate()
        requests = [ToolCallEvent("gated_search") for _ in range(5)]
        governance = TealTigerMiddleware([GovernancePolicy.rate_limit(2, 60, on_exceeded="deny")])
        config = TrackingConfig(TestConfig(requests, "Done", raise_tool_errors=False))
        agent = Agent("assistant", config=config, tools=[gated_search], middleware=[governance])

        async with asyncio.TaskGroup() as group:
            task = group.create_task(agent.ask("Search five times", dependencies={"gate": gate}))
            await gate.wait_until_running(2)
            gate.release()

        assert task.result().body == "Done"
        assert gate.peak == 2
        assert governance.deny_count == 3
        assert governance.total_cost == pytest.approx(2 * governance.cost_per_call)
        _, follow_up = config.calls
        results = results_sent_to_model(follow_up)
        assert {result.parent_id for result in results} == {request.id for request in requests}
        assert sum(type(result) is ToolErrorEvent for result in results) == 3
        assert sum(type(result) is ToolResultEvent for result in results) == 2
        assert (
            sorted(receipt.execution_outcome for receipt in governance.receipts) == ["blocked"] * 3 + ["executed"] * 2
        )
