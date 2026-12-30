# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0


import pytest

from ag2 import Agent, tool
from ag2.eval import Feedback, Trace, run_agent, scorer
from ag2.events import ModelMessage, ModelResponse, ToolResultEvent
from ag2.extensions.compaction_verifier import (
    CompactionVerifier,
    IdentityCompact,
    Recording,
    ReplayEnvironment,
    actions_from_events,
    resumable_cuts,
)
from ag2.testing import TestConfig, TrackingConfig
from test.extensions._helpers import requires_tracing

from ._helpers import TOKEN, World, fetch, login, record, record_trajectory


@scorer
def successful_login_and_fetch(trace: Trace) -> bool:
    actions = actions_from_events(trace.events)
    return [(action.name, action.blocked) for action in actions] == [("login", False), ("fetch", False)]


@pytest.mark.asyncio
class TestRecording:
    @requires_tracing()
    async def test_eval_trace_is_not_a_resumable_history(self, environment: ReplayEnvironment) -> None:
        world = World()
        first, second = login(), fetch("a", "rec-1")
        script = TestConfig(first, second, "done")
        config = TrackingConfig(script)
        agent = Agent("worker", config=config, tools=[tool(world.login), tool(world.fetch)])

        result = await run_agent("Fetch the items.", agent=agent, scorers=[successful_login_and_fetch])
        (task,) = result.tasks
        assert task.feedback == (Feedback(key="successful_login_and_fetch", score=True),)
        assert result.pass_rate("successful_login_and_fetch") == 1.0
        trace = task.trace
        assert trace.exception is None
        assert trace.events == (
            ModelResponse(),
            first,
            ToolResultEvent.from_call(first, TOKEN),
            ModelResponse(),
            second,
            ToolResultEvent.from_call(second, "value of a"),
            ModelResponse(ModelMessage("done")),
        )
        for event in trace.events_of(ToolResultEvent):
            assert type(event) is ToolResultEvent
            assert not event.result.final
        assert resumable_cuts(trace.events) == []
        history = await record(script)
        assert config.calls[-1].messages == tuple(history[:-1])

        worker = TrackingConfig(TestConfig("done"))
        verifier = CompactionVerifier(Agent("worker", config=worker), horizon=1, samples=1)
        for cuts in (None, [2]):
            with pytest.raises(ValueError, match="recording 0 has tool results but no ToolResultsEvent") as error:
                await verifier.verify(
                    [Recording(trace.events, environment, cuts)], {"identity": IdentityCompact()}, min_prefix=1
                )
            assert "stream.history.get_events()" in str(error.value)
            assert "lower min_prefix" not in str(error.value)
        assert worker.calls == []

        report = await verifier.verify([Recording(history, environment)], {"identity": IdentityCompact()}, min_prefix=1)

        assert report.boundaries == 1
        assert [call.messages for call in worker.calls] == [tuple(history[: resumable_cuts(history)[0]])] * 2

    async def test_short_recordings_explain_why_no_cut_is_possible(self, environment: ReplayEnvironment) -> None:
        short = Recording(await record_trajectory(fetches=1), environment)
        one_round = Recording(await record_trajectory(fetches=4, one_round=True), environment)
        answer = Recording(await record(TestConfig("nothing to fetch")), environment)
        config = TrackingConfig(TestConfig())
        verifier = CompactionVerifier(Agent("worker", config=config))
        strategies = {"identity": IdentityCompact()}

        with pytest.raises(ValueError, match="min_prefix=3") as error:
            await verifier.verify([short], strategies)
        assert str(error.value).startswith("no boundary to verify (recording 0: 2 actions in 2 tool rounds). ")

        with pytest.raises(ValueError, match="calls issued in one model response are one round") as error:
            await verifier.verify([one_round], strategies, every=1, min_prefix=1)
        assert str(error.value).startswith("no boundary to verify (recording 0: 5 actions in 1 tool round). ")

        with pytest.raises(ValueError) as error:
            await verifier.verify([answer, short], strategies)
        assert str(error.value).startswith(
            "no boundary to verify (recording 0: 0 actions in 0 tool rounds; recording 1: 2 actions in 2 tool rounds). "
        )
        with pytest.raises(ValueError) as error:
            await verifier.verify([short] * 6, strategies)
        assert "recording 4: 2 actions in 2 tool rounds; ...). " in str(error.value)
        assert "recording 5" not in str(error.value)
        assert config.calls == []

    async def test_missing_recordings_strategies_or_cuts_are_rejected(self, environment: ReplayEnvironment) -> None:
        config = TrackingConfig(TestConfig())
        verifier = CompactionVerifier(Agent("worker", config=config))
        strategies = {"identity": IdentityCompact()}

        with pytest.raises(ValueError, match="no recordings given"):
            await verifier.verify([], strategies)
        with pytest.raises(ValueError, match="at least one strategy"):
            await verifier.verify([Recording([], environment)], {})
        with pytest.raises(ValueError, match="recording 0: 0 cuts given"):
            await verifier.verify([Recording(await record_trajectory(fetches=1), environment, cuts=[])], strategies)
        with pytest.raises(ValueError, match="ToolResultsEvent"):
            await verifier.verify([Recording([], environment, cuts=[1])], strategies)
        assert config.calls == []
