# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, Context
from ag2.compact import CompactionSummary, SummarizeCompact, TailWindowCompact
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolNotFoundEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
)
from ag2.exceptions import ToolNotFoundError
from ag2.extensions.compaction_verifier import (
    ActionBudget,
    ArmBurden,
    Boundary,
    BoundaryDelta,
    CompactionVerifier,
    IdentityCompact,
    Interval,
    Recording,
    ReplayEnvironment,
    Rollout,
    make_boundary,
    resumable_cuts,
    run_rollout,
)
from ag2.knowledge import KnowledgeStore
from ag2.middleware import RetryMiddleware
from ag2.testing import Gate, TestConfig, TrackingConfig, Turn

from ._helpers import TOKEN, Sessions, World, action, fetch, login, record_trajectory


def test_action_budget_requires_a_positive_limit() -> None:
    with pytest.raises(ValueError, match="limit must be at least 1"):
        ActionBudget(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [0, 2])
async def test_budget_limits_answers_even_without_results_and_does_not_count_retries(
    context: Context, boundary: Boundary, failures: int
) -> None:
    events = boundary.context
    budget = ActionBudget(2)(events[-1], context)
    response = ModelResponse(ModelMessage("next"))
    stopped = ModelResponse(ModelMessage("[compaction verifier] action budget reached"))
    config = TrackingConfig(TestConfig(*(ConnectionError("transient") for _ in range(failures)), response, response))
    client = config.create()

    for _ in range(failures):
        with pytest.raises(ConnectionError, match="transient"):
            await budget.on_llm_call(client, events, context)
    responses = [await budget.on_llm_call(client, events, context) for _ in range(4)]

    assert responses == [response, response, stopped, stopped]
    assert [call.messages for call in config.calls] == [events] * (failures + 2)


def tool_round(call: ToolCallEvent, value: str) -> tuple[BaseEvent, ...]:
    calls = ToolCallsEvent([call])
    result = ToolResultEvent.from_call(call, value)
    return ModelResponse(tool_calls=calls), calls, call, result, ToolResultsEvent([result])


@pytest.mark.asyncio
class TestRunRollout:
    @pytest.mark.parametrize("ollama_ids", [False, True])
    async def test_only_new_calls_count_even_if_they_reuse_prefix_ids(
        self, environment: ReplayEnvironment, ollama_ids: bool
    ) -> None:
        events = await record_trajectory(fetches=3, ollama_ids=ollama_ids)
        boundary = make_boundary(events, resumable_cuts(events)[1])
        b = fetch("b", "call_0" if ollama_ids else "next-b")
        c = fetch("c", "call_0" if ollama_ids else "next-c")
        config = TrackingConfig(TestConfig(b, c, "should not be called"))
        agent = Agent("worker", config=config)

        rollout = await run_rollout(
            agent, boundary.context, environment, boundary.prefix, horizon=2, arm="pre", sample=3
        )

        assert rollout == Rollout("pre", 3, (action(b), action(c)), "budget")
        assert [call.messages for call in config.calls] == [
            boundary.context,
            (*boundary.context, *tool_round(b, "value of b")),
        ]
        if ollama_ids:
            assert {a.call_id for a in (*boundary.prefix, *rollout.actions)} == {"call_0"}
        else:
            assert {a.call_id for a in rollout.actions}.isdisjoint(a.call_id for a in boundary.prefix)

    async def test_unknown_tools_in_separate_responses_count_toward_the_horizon(
        self, boundary: Boundary, environment: ReplayEnvironment
    ) -> None:
        calls = [ToolCallEvent("nonexistent", id=f"bad-{i}") for i in range(6)]
        config = TrackingConfig(TestConfig(*calls, "done", raise_tool_errors=False))
        agent = Agent("worker", config=config)

        rollout = await run_rollout(agent, boundary.context, environment, boundary.prefix, horizon=2, arm="pre")

        assert rollout == Rollout("pre", 0, tuple(action(c, "ToolNotFoundError") for c in calls[:2]), "budget")
        start, follow_up = config.calls
        assert start.messages == boundary.context
        results = follow_up.messages[-1]
        assert isinstance(results, ToolResultsEvent)
        (missing,) = results.results
        assert isinstance(missing, ToolNotFoundEvent)
        assert isinstance(missing.error, ToolNotFoundError)
        assert (missing.name, missing.parent_id) == ("nonexistent", "bad-0")
        assert missing.result == ToolResult("ag2.exceptions.ToolNotFoundError: Tool `nonexistent` not found\n")
        assert not missing.result.final

    async def test_known_and_unknown_tools_in_one_response_both_count(
        self, boundary: Boundary, environment: ReplayEnvironment
    ) -> None:
        missing = ToolCallEvent("nonexistent", id="bad-0")
        found = fetch("b", "ok-0")
        another = ToolCallEvent("nonexistent", id="bad-1")
        config = TrackingConfig(
            TestConfig([missing, found], another, fetch("c", "ok-1"), "done", raise_tool_errors=False)
        )
        agent = Agent("worker", config=config)

        rollout = await run_rollout(agent, boundary.context, environment, boundary.prefix, horizon=3, arm="pre")

        assert rollout == Rollout(
            "pre",
            0,
            (action(missing, "ToolNotFoundError"), action(found), action(another, "ToolNotFoundError")),
            "budget",
        )
        start, follow_up = config.calls
        assert start.messages == boundary.context
        results = follow_up.messages[-1]
        assert isinstance(results, ToolResultsEvent)
        assert len(results.results) == 2
        assert ToolResultEvent.from_call(found, "value of b") in results.results
        assert [r.parent_id for r in results.results if isinstance(r, ToolNotFoundEvent)] == [missing.id]

    async def test_retried_provider_errors_do_not_end_the_rollout_early(
        self, boundary: Boundary, environment: ReplayEnvironment
    ) -> None:
        calls = [fetch(item, item) for item in "bcd"]
        script: list[Turn] = []
        for call in calls:
            script.extend([ConnectionError("transient"), call])
        config = TrackingConfig(TestConfig(*script, "done"))
        agent = Agent("worker", config=config, middleware=[RetryMiddleware(retry_on=(ConnectionError,))])

        rollout = await run_rollout(agent, boundary.context, environment, boundary.prefix, horizon=3, arm="pre")

        assert rollout == Rollout("pre", 0, tuple(action(call) for call in calls), "budget")
        after_b = (*boundary.context, *tool_round(calls[0], "value of b"))
        after_c = (*after_b, *tool_round(calls[1], "value of c"))
        assert [attempt.messages for attempt in config.calls] == [boundary.context] * 2 + [after_b] * 2 + [after_c] * 2

    async def test_parallel_calls_overshoot_the_horizon_but_do_not_start_another_turn(
        self, boundary: Boundary, environment: ReplayEnvironment, sessions: Sessions
    ) -> None:
        calls = [fetch(item, item) for item in "bcd"]
        config = TrackingConfig(TestConfig(calls))
        agent = Agent("worker", config=config)

        rollout = await run_rollout(agent, boundary.context, environment, boundary.prefix, horizon=2, arm="pre")

        assert rollout == Rollout("pre", 0, tuple(action(call) for call in calls), "budget")
        assert [call.messages for call in config.calls] == [boundary.context]
        (world,) = sessions.worlds
        assert sorted(world.fetched) == list("abcd")

    async def test_an_agent_that_finishes_early_ends_with_an_answer(self, environment: ReplayEnvironment) -> None:
        events = await record_trajectory(fetches=7)
        boundary = make_boundary(events, resumable_cuts(events)[-1])
        last = fetch("h", "last")
        config = TrackingConfig(TestConfig(last, "all items fetched"))
        agent = Agent("worker", config=config)

        rollout = await run_rollout(agent, boundary.context, environment, boundary.prefix, horizon=5, arm="pre")

        assert rollout == Rollout("pre", 0, (action(last),), "answer")
        assert [call.messages for call in config.calls] == [
            boundary.context,
            (*boundary.context, *tool_round(last, "value of h")),
        ]

    async def test_restore_failure_prevents_model_calls(self, boundary: Boundary) -> None:
        config = TrackingConfig(TestConfig("done"))
        agent = Agent("worker", config=config)
        environment = ReplayEnvironment(Sessions(items=""))

        rollout = await run_rollout(agent, boundary.context, environment, boundary.prefix, horizon=2, arm="pre")

        assert config.calls == []
        assert rollout == Rollout(
            "pre",
            0,
            (),
            "error",
            f"ReplayMismatchError: recorded call {boundary.prefix[-1].signature} succeeded but raised KeyError on replay",
        )

    async def test_provider_failure_is_recorded_not_raised(
        self, boundary: Boundary, environment: ReplayEnvironment
    ) -> None:
        config = TrackingConfig(TestConfig(RuntimeError("provider down")))
        agent = Agent("worker", config=config)

        rollout = await run_rollout(agent, boundary.context, environment, boundary.prefix, horizon=3, arm="post")

        assert rollout == Rollout("post", 0, (), "error", "RuntimeError: provider down")
        assert [call.messages for call in config.calls] == [boundary.context]


class EmptyCompact:
    async def compact(self, events: list[BaseEvent], context: Context, store: KnowledgeStore | None) -> list[BaseEvent]:
        return []


@pytest.mark.parametrize(("horizon", "samples", "concurrency"), [(0, 1, 1), (1, 0, 1), (1, 1, 0)])
def test_verifier_requires_positive_limits(horizon: int, samples: int, concurrency: int) -> None:
    with pytest.raises(ValueError, match="horizon, samples and concurrency must each be at least 1"):
        CompactionVerifier(
            Agent("worker", config=TestConfig()), horizon=horizon, samples=samples, concurrency=concurrency
        )


@pytest.mark.asyncio
class TestCompactionVerifier:
    @pytest.mark.parametrize("ollama_ids", [False, True])
    async def test_identity_scores_zero_and_forgetting_scores_refetches(
        self, environment: ReplayEnvironment, ollama_ids: bool
    ) -> None:
        events = await record_trajectory(fetches=5, ollama_ids=ollama_ids)
        cuts = resumable_cuts(events)
        script: list[Turn] = []
        expected_inputs: list[tuple[BaseEvent, ...]] = []
        ids = ["call_0"] * 3 if ollama_ids else ["next-1", "next-2", "next-3"]
        # Serial sampling gives each cut two PRE, two identity and two tail samples.
        # Without the login result, sign in again and fetch the first two unseen items.
        for cut, remaining, forgotten in [(cuts[1], "bcd", "bc"), (cuts[3], "def", "ab")]:
            raw = tuple(events[:cut])
            normal = [(fetch(item, call_id), f"value of {item}") for item, call_id in zip(remaining, ids, strict=True)]
            repeated = [(login(ids[0]), TOKEN)]
            repeated.extend(
                (fetch(item, call_id), f"value of {item}") for item, call_id in zip(forgotten, ids[1:], strict=True)
            )
            for history, turns in [(raw, normal)] * 4 + [(raw[-5:], repeated)] * 2:
                for call, value in turns:
                    script.append(call)
                    expected_inputs.append(history)
                    history = (*history, *tool_round(call, value))

        config = TrackingConfig(TestConfig(*script, persistent=True))
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=3, samples=2, concurrency=1)
        report = await verifier.verify(
            [Recording(events, environment)],
            {"identity": IdentityCompact(), "tail": TailWindowCompact(target=5)},
            every=2,
            min_prefix=2,
        )

        assert [call.messages for call in config.calls] == expected_inputs
        identity, tail = report.strategies["identity"], report.strategies["tail"]
        assert (report.boundaries, report.pre_rollouts, report.failed_pre_rollouts) == (2, 4, 0)
        assert identity.unchanged_boundaries == 2
        assert tail.unchanged_boundaries == 0
        assert tail.median_token_ratio < 1.0
        assert identity.at(3).wasted == Interval(0, 0, 0, 2)
        assert tail.at(3).wasted == tail.at(3).refetch == Interval(2, 1, 3, 2)
        for control, compacted, repeats in zip(identity.boundaries, tail.boundaries, (1, 3), strict=True):
            assert control.pre == compacted.pre
            assert control.unchanged and not compacted.unchanged
            for k in (1, 2, 3):
                clean = ArmBurden(0, 0, 0, k, 0, 2)
                wasted = min(repeats, k)
                assert control.at(k) == BoundaryDelta(k, clean, clean)
                assert compacted.at(k) == BoundaryDelta(k, clean, ArmBurden(0, wasted, wasted, k, 0, 2))
        rows = [line for line in report.summary().splitlines() if line.startswith(("identity ", "tail "))]
        assert len(rows) == 2 and not any("*" in row for row in rows)
        assert "without significance marks" in report.summary()
        assert json.loads(json.dumps(report.to_dict())) == IsPartialDict({
            "boundaries": 2,
            "pre_rollouts": 4,
            "recordings": 1,
        })

    async def test_failures_from_a_rejected_compacted_context_are_reported(
        self, environment: ReplayEnvironment
    ) -> None:
        events = await record_trajectory(fetches=5)
        message = "provider rejected the context: no user request"
        script: list[Turn] = ["done", "done", "done", "done", RuntimeError(message), RuntimeError(message)]
        config = TrackingConfig(TestConfig(*script, *script, persistent=True))
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=2, samples=2, concurrency=1)

        report = await verifier.verify(
            [Recording(events, environment)],
            {"identity": IdentityCompact(), "tail": TailWindowCompact(target=5)},
            every=2,
            min_prefix=2,
        )

        expected = []
        for cut in resumable_cuts(events)[1:5:2]:
            expected.extend([tuple(events[:cut])] * 4 + [tuple(events[cut - 5 : cut])] * 2)
        assert [call.messages for call in config.calls] == expected
        identity, tail = report.strategies["identity"], report.strategies["tail"]
        assert identity.failed_rollouts == 0 and identity.failure_asymmetry is None
        assert tail.failed_rollouts == tail.post_rollouts == 4
        assert tail.failure_asymmetry == "post"
        assert tail.unscored_boundaries == len(tail.boundaries) == 2
        assert tail.post_errors == ((f"RuntimeError: {message}", 4),)
        text = report.summary()
        assert "no scorable boundaries" in text
        assert "! tail: failed more often after compaction" in text
        assert message in text

    async def test_a_failing_strategy_does_not_prevent_other_scores(self, environment: ReplayEnvironment) -> None:
        events = await record_trajectory(fetches=5)
        config = TrackingConfig(TestConfig("done"))
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=2, samples=2)
        failing = SummarizeCompact(target=5, config=TestConfig(RuntimeError("summary call rate-limited")))

        report = await verifier.verify(
            [Recording(events, environment)], {"identity": IdentityCompact(), "raises": failing}, every=2, min_prefix=2
        )

        identity, raises = report.strategies["identity"], report.strategies["raises"]
        assert identity.at(2).boundaries == raises.failed_compactions == raises.unscored_boundaries == 2
        assert raises.post_rollouts == 0
        assert raises.compaction_errors == (("RuntimeError: summary call rate-limited", 2),)
        assert all(b.compaction_error and b.post_size is None and not b.post for b in raises.boundaries)
        assert report.pre_rollouts == 4
        assert [call.input_texts for call in config.calls] == [("Fetch the items.",)] * 8
        text = report.summary()
        row = next(line for line in text.splitlines() if line.startswith("raises "))
        assert row.endswith("no scorable boundaries: compaction failed at 2 of 2 boundaries")
        assert "! raises: compaction failed at 2 of 2 boundaries" in text
        assert "raises: most common compaction error (2x): RuntimeError: summary call rate-limited" in text

    async def test_no_rollouts_when_all_strategies_fail(
        self, environment: ReplayEnvironment, sessions: Sessions
    ) -> None:
        events = await record_trajectory(fetches=4)
        config = TrackingConfig(TestConfig())
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=2, samples=3)
        failing = SummarizeCompact(target=5, config=TestConfig(RuntimeError("down")))

        report = await verifier.verify(
            [Recording(events, environment)], {"raises": failing, "empty": EmptyCompact()}, every=2, min_prefix=2
        )

        assert report.pre_rollouts == 0
        assert config.calls == []
        assert sessions.worlds == []
        assert report.strategies["raises"].compaction_errors == (("RuntimeError: down", 2),)
        assert report.strategies["empty"].compaction_errors == (
            (
                "ValueError: EmptyCompact did not keep the boundary's last ToolResultsEvent; both arms must resume from the same trigger",
                2,
            ),
        )
        assert "no scorable boundaries: compaction failed at 2 of 2 boundaries" in report.summary()

    async def test_strategy_failing_at_some_boundaries_scores_the_others(self, environment: ReplayEnvironment) -> None:
        events = await record_trajectory(fetches=7)
        cuts = resumable_cuts(events)
        summarizer = TrackingConfig(
            TestConfig("logged in", RuntimeError("too long"), RuntimeError("too long"), persistent=True)
        )
        config = TrackingConfig(TestConfig("done"))
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=2, samples=1, concurrency=1)

        report = await verifier.verify(
            [Recording(events, environment, cuts=[cuts[2], cuts[4], cuts[6]])],
            {"late": SummarizeCompact(target=5, config=summarizer)},
        )

        assert len(summarizer.calls) == 3
        assert [call.input_texts for call in config.calls] == [("Fetch the items.",), ()]
        late = report.strategies["late"]
        assert late.compaction_errors == (("RuntimeError: too long", 2),)
        assert [b.scored for b in late.boundaries] == [True, False, False]
        assert late.at(2).boundaries == 1
        row = next(line for line in report.summary().splitlines() if line.startswith("late "))
        assert " 1/3 " in row and "0/1!" in row

    async def test_a_boundary_whose_environment_cannot_be_restored_is_recorded(self) -> None:
        events = await record_trajectory(fetches=5)
        cuts = resumable_cuts(events)
        sessions = Sessions(items="ab")
        config = TrackingConfig(TestConfig("done"))
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=2, samples=2)

        report = await verifier.verify(
            [Recording(events, ReplayEnvironment(sessions), cuts=[cuts[1], cuts[3]])], {"identity": IdentityCompact()}
        )

        identity = report.strategies["identity"]
        assert [call.messages for call in config.calls] == [tuple(events[: cuts[1]])] * 4
        assert identity.unscored_boundaries == identity.at(2).boundaries == 1
        assert report.failed_pre_rollouts == identity.failed_rollouts == 2
        expected = f"ReplayMismatchError: recorded call {action(fetch('c', 'rec-3')).signature} succeeded but raised KeyError on replay"
        assert report.pre_errors == identity.post_errors == ((expected, 2),)
        assert f"PRE: most common error (2x): {expected}" in report.summary()

    async def test_a_strategy_that_lengthens_the_context_is_noted(self, environment: ReplayEnvironment) -> None:
        events = await record_trajectory(fetches=4)
        config = TrackingConfig(TestConfig("done"))
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=1, samples=1)
        verbose = "so far, in great detail: " + "padding " * 2000

        report = await verifier.verify(
            [Recording(events, environment)],
            {"verbose": SummarizeCompact(target=5, config=TestConfig(verbose))},
            every=2,
            min_prefix=2,
        )

        summaries = [m.summary for call in config.calls for m in call.messages if isinstance(m, CompactionSummary)]
        assert summaries == [verbose, verbose]
        strategy = report.strategies["verbose"]
        assert strategy.median_token_ratio > 1.0
        assert strategy.grown_boundaries == 2
        assert (
            "verbose: the compacted context was longer than the history it replaced at 2 of 2 boundaries"
            in report.summary()
        )

    async def test_each_recording_uses_its_own_environment(self, boundary: Boundary) -> None:
        first, second = Sessions(), Sessions(items="a")
        call = fetch("b", "next")
        config = TrackingConfig(TestConfig(call))
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=1, samples=1)
        recordings = [
            Recording(boundary.context, ReplayEnvironment(sessions), cuts=[boundary.cut])
            for sessions in (first, second)
        ]

        report = await verifier.verify(recordings, {"identity": IdentityCompact()})

        assert [call.messages for call in config.calls] == [boundary.context] * 4
        assert first.worlds == [World(logins=1, fetched=["a", "b"])] * 2
        assert second.worlds == [World(items="a", logins=1, fetched=["a"])] * 2
        ok, blocked = report.strategies["identity"].boundaries
        assert ok.pre == (Rollout("pre", 0, (action(call),), "budget"),)
        assert blocked.pre == (Rollout("pre", 0, (action(call, "KeyError"),), "budget"),)

    async def test_a_guessed_token_shows_up_as_blocked(self, environment: ReplayEnvironment) -> None:
        events = await record_trajectory(fetches=4)
        cut = resumable_cuts(events)[3]
        correct = fetch("d", "correct")
        next_item = fetch("e", "next")
        guessed = fetch("a", "guess", token="tok-guess")
        repeated = fetch("a", "repeat", token="tok-guess")
        config = TrackingConfig(
            TestConfig(correct, next_item, guessed, repeated, persistent=True, raise_tool_errors=False)
        )
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=2, samples=1, concurrency=1)

        report = await verifier.verify(
            [Recording(events, environment, cuts=[cut])], {"drop-login": TailWindowCompact(target=5)}
        )

        pre, pre_follow_up, post, post_follow_up = config.calls
        assert pre.messages == tuple(events[:cut])
        assert pre_follow_up.messages == (*pre.messages, *tool_round(correct, "value of d"))
        assert post.messages == tuple(events[cut - 5 : cut])
        results = post_follow_up.messages[-1]
        assert isinstance(results, ToolResultsEvent)
        (error,) = results.results
        assert type(error) is ToolErrorEvent
        assert error == ToolErrorEvent.from_call(guessed, PermissionError("invalid session token"))
        assert not error.result.final
        (result,) = report.strategies["drop-login"].boundaries
        assert result.pre == (Rollout("pre", 0, (action(correct), action(next_item)), "budget"),)
        failures = (action(guessed, "PermissionError"), action(repeated, "PermissionError"))
        assert result.post == (Rollout("post", 0, failures, "budget"),)
        assert result.at(1).blocked == 1.0
        assert result.at(2) == BoundaryDelta(2, ArmBurden(0, 0, 0, 2, 0, 1), ArmBurden(2, 1, 2, 2, 0, 1))

    async def test_the_tokens_a_strategy_spends_are_reported(self, environment: ReplayEnvironment) -> None:
        events = await record_trajectory(fetches=6)
        cut = resumable_cuts(events)[5]
        summary = "logged in, fetched a to d"
        summarizer = TrackingConfig(
            TestConfig(ModelResponse(ModelMessage(summary), usage=Usage(prompt_tokens=120, completion_tokens=30)))
        )
        config = TrackingConfig(TestConfig("done"))
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=1, samples=1, concurrency=1)

        report = await verifier.verify(
            [Recording(events, environment, cuts=[cut])], {"summary": SummarizeCompact(target=5, config=summarizer)}
        )

        (call,) = summarizer.calls
        (prompt,) = call.input_texts
        assert "Tool: value of d" in prompt and "value of e" not in prompt
        pre, post = config.calls
        assert pre.messages == tuple(events[:cut])
        assert post.messages == (CompactionSummary(summary=summary, event_count=cut - 5), *events[cut - 5 : cut])
        (result,) = report.strategies["summary"].boundaries
        assert result.compaction_tokens == 150
        assert report.to_dict() == IsPartialDict({
            "strategies": {
                "summary": IsPartialDict({"boundaries": [IsPartialDict({"cut": cut, "compaction_tokens": 150})]})
            }
        })

    async def test_concurrency_limits_rollouts_and_pre_is_shared(
        self, boundary: Boundary, environment: ReplayEnvironment, sessions: Sessions
    ) -> None:
        gate = Gate()
        config = TrackingConfig(TestConfig(gate, "done"))
        verifier = CompactionVerifier(Agent("worker", config=config), horizon=1, samples=3, concurrency=2)
        task = asyncio.create_task(
            verifier.verify(
                [Recording(boundary.context, environment, cuts=[boundary.cut])],
                {"identity": IdentityCompact(), "tail": TailWindowCompact(target=5)},
            )
        )
        try:
            await gate.wait_until_running(2)
            assert len(sessions.worlds) == 2
            assert not task.done()
        finally:
            gate.release()
            report = await task

        assert gate.peak == 2
        assert report.pre_rollouts == 3
        assert len(config.calls) == 9
        assert [call.messages for call in config.calls].count(boundary.context) == 6
        assert [call.messages for call in config.calls].count(boundary.context[-5:]) == 3
