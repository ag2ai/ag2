# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Rollouts: resuming an agent from a boundary and letting it run.

Protocol for one rollout:

1. restore a **fresh** environment to the state at the cut
   (:meth:`Environment.restore`), with no model in the loop;
2. show the agent exactly one context — the raw history (PRE) or the compacted
   one (POST) — through :meth:`ag2.Agent.resume`;
3. let it run free until ``horizon`` tool calls have completed (failed calls
   and calls to unknown tools included) or it finishes, and record every real
   result.

Nothing is teacher-forced: what the recorded run did after the cut is never
shown to the agent. Both arms of a boundary restore the same prefix, so a
difference between them is attributable to the context alone. PRE does not
depend on the strategy, so one set of PRE rollouts serves every strategy
compared at a boundary.
"""

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from typing_extensions import deprecated

from ag2 import Agent
from ag2.annotations import Context
from ag2.compact import CompactStrategy
from ag2.eval import Trace
from ag2.events import BaseEvent, ModelMessage, ModelResponse, ToolResultEvent, ToolResultsEvent
from ag2.middleware import BaseMiddleware
from ag2.middleware.base import LLMCall
from ag2.stream import MemoryStream

from .actions import Action, actions_from_events
from .boundary import Boundary, CompactedContext, compact_context, make_boundary, resumable_cuts, select_cuts
from .burden import score_boundary
from .environment import Environment
from .report import Arm, BoundaryResult, Rollout, StrategyReport, VerificationReport, error_counts

__all__ = ("ActionBudget", "CompactionVerifier", "Recording", "run_rollout")

logger = logging.getLogger(__name__)

BUDGET_REACHED = "[compaction verifier] action budget reached"


@deprecated("AG2 1.6.0 will remove this import. Use ag2_extensions.compaction_verifier.ActionBudget.", category=None)
class ActionBudget:
    """Middleware factory that ends a turn once ``limit`` tool calls have completed.

    Every tool result that reaches the history counts: a successful call, a
    call that raised, and a call to a tool that does not exist, whose
    ``ToolNotFoundEvent`` AG2 sends without running any tool middleware. Once
    ``limit`` results are in, the model is not called again: the turn ends with
    a synthetic final message instead, the same way AG2's halt check ends a
    turn. Independently, the model answers at most ``limit`` times per turn,
    so a turn ends even if its calls never produce a result. A model call that
    raises is not counted: the agent's own middleware (``RetryMiddleware``,
    say) wraps this one, so a retried provider error must not end a rollout
    early, where it would read as the agent stopping.

    Calls the model issued in one response all execute, so a rollout can
    overshoot ``limit`` by the width of its last response; scoring reads only
    the first ``limit`` actions.
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit = limit

    def __call__(self, event: BaseEvent, context: Context) -> BaseMiddleware:
        return _ActionBudgetMiddleware(event, context, limit=self._limit)


class _ActionBudgetMiddleware(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, *, limit: int) -> None:
        super().__init__(event, context)
        self._limit = limit
        self._results_before: int | None = None
        self._model_calls = 0

    async def on_llm_call(
        self,
        call_next: LLMCall,
        events: Sequence[BaseEvent],
        context: Context,
    ) -> ModelResponse:
        results = _completed_results(events)
        if self._results_before is None:
            self._results_before = results
        if results - self._results_before >= self._limit or self._model_calls >= self._limit:
            return ModelResponse(ModelMessage(content=BUDGET_REACHED))
        response = await call_next(events, context)
        # Counted once answered: an attempt that raised, and that a retry
        # middleware wrapping this one repeats, used none of the budget.
        self._model_calls += 1
        return response


def _completed_results(events: Sequence[BaseEvent]) -> int:
    """Tool results in ``events``, read from the containers each round of calls ends with."""
    return sum(len(e.results) for e in events if isinstance(e, ToolResultsEvent))


@deprecated("AG2 1.6.0 will remove this import. Use ag2_extensions.compaction_verifier.run_rollout.", category=None)
async def run_rollout(
    agent: Agent[Any],
    context: Sequence[BaseEvent],
    environment: Environment,
    prefix: Sequence[Action],
    *,
    horizon: int,
    arm: Arm,
    sample: int = 0,
) -> Rollout:
    """Resume ``agent`` from ``context`` in a restored environment and record what it does.

    A failure is recorded on the rollout rather than raised, so one bad sample
    or one bad boundary does not discard the rest of a verification; such a
    rollout is not scored. That covers a failure while the agent runs (a
    provider error, say) and a failure to restore the environment (a
    :class:`ReplayMismatchError`, say): in the second case the agent never
    starts, so nothing runs from the wrong state.
    """
    try:
        tools = await environment.restore(prefix)
    except Exception as exc:
        logger.warning("%s rollout %d: environment not restored: %s: %s", arm, sample, type(exc).__name__, exc)
        return Rollout(arm=arm, sample=sample, actions=(), ending="error", error=f"{type(exc).__name__}: {exc}")
    stream = MemoryStream()
    emitted = _EventLog()
    # Only what this run emits: the seeded history is written to storage, not
    # sent, so the agent's new calls are read here whatever ids they reuse.
    stream.subscribe(emitted.add, sync_to_thread=False)
    try:
        await agent.resume(*context, stream=stream, tools=tools, middleware=[ActionBudget(horizon)])
        actions = tuple(actions_from_events(emitted.events))
    except Exception as exc:
        logger.warning("%s rollout %d failed: %s: %s", arm, sample, type(exc).__name__, exc)
        return Rollout(arm=arm, sample=sample, actions=(), ending="error", error=f"{type(exc).__name__}: {exc}")
    return Rollout(arm=arm, sample=sample, actions=actions, ending="budget" if len(actions) >= horizon else "answer")


class _EventLog:
    __slots__ = ("events",)

    def __init__(self) -> None:
        self.events: list[BaseEvent] = []

    async def add(self, event: BaseEvent) -> None:
        self.events.append(event)


@deprecated("AG2 1.6.0 will remove this import. Use ag2_extensions.compaction_verifier.Recording.", category=None)
@dataclass(frozen=True, slots=True)
class Recording:
    """A recorded run and the environment it ran against.

    Attributes:
        events: The run's history as the agent's own stream kept it:
            ``list(await stream.history.get_events())`` after
            ``agent.ask(..., stream=stream)``. An :class:`ag2.eval.Trace` is
            not accepted: it is rebuilt from telemetry spans and keeps each
            tool call and result, but not the user request, the calls on each
            model response, or the ``ToolResultsEvent`` that closes each
            round, so there is no point the agent could resume from.
        environment: Rebuilds this run's environment at a cut; see
            :class:`Environment`. Runs of different tasks usually start from
            different states, so each recording carries its own.
        cuts: Explicit cut indices. When ``None``, cuts are chosen by
            :func:`select_cuts`.

    Raises:
        TypeError: ``events`` is an :class:`ag2.eval.Trace`.
    """

    events: Sequence[BaseEvent]
    environment: Environment
    cuts: Sequence[int] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.events, Trace):
            raise TypeError(
                "Recording takes the history the agent's stream kept, not an ag2.eval.Trace: a Trace is rebuilt "
                "from telemetry spans and drops the user request, the calls on each model response and the "
                "ToolResultsEvent that closes each round, so it cannot be resumed. Run agent.ask(..., stream=stream) "
                "and pass list(await stream.history.get_events())."
            )


@deprecated(
    "AG2 1.6.0 will remove this import. Use ag2_extensions.compaction_verifier.CompactionVerifier.", category=None
)
class CompactionVerifier:
    """Measures whether compacting an agent's history makes its next actions worse.

    For every boundary of every recorded trajectory, the agent is resumed
    ``samples`` times from the raw history (PRE) and ``samples`` times from each
    strategy's compaction of it (POST), in an environment restored to the same
    state each time. A strategy's score at a boundary is POST minus PRE burden
    over the first ``horizon`` actions (see :mod:`.burden`), so the agent's own
    run-to-run variance is differenced out rather than assumed away.

    Args:
        agent: The agent under test, built without the environment's tools —
            each rollout passes tools bound to its own restored environment.
            Sampling variance only averages out if its model samples with a
            non-zero temperature.
        horizon: Actions per rollout, and the ``k`` scores are read at.
        samples: Rollouts per arm per boundary.
        concurrency: Rollouts and compactions allowed in flight at once.
    """

    def __init__(
        self,
        agent: Agent[Any],
        *,
        horizon: int = 5,
        samples: int = 3,
        concurrency: int = 4,
    ) -> None:
        if horizon < 1 or samples < 1 or concurrency < 1:
            raise ValueError("horizon, samples and concurrency must each be at least 1")
        self.agent = agent
        self.horizon = horizon
        self.samples = samples
        self.concurrency = concurrency

    async def verify(
        self,
        recordings: Iterable[Recording],
        strategies: Mapping[str, CompactStrategy],
        *,
        every: int = 5,
        min_prefix: int = 3,
    ) -> VerificationReport:
        """Score every strategy at every boundary of ``recordings``.

        Args:
            recordings: Recorded runs, each with its environment.
            strategies: The strategies to compare, by display name. They are
                scored against the same PRE rollouts.
            every: Actions between consecutive chosen cuts, for recordings
                without explicit ``cuts``.
            min_prefix: Actions that must precede the first chosen cut.

        Raises:
            ValueError: No strategy was given; a recording has tool results
                but no ``ToolResultsEvent``, as a history rebuilt from
                telemetry does; or no recording has a boundary to test. The
                message says how many actions and tool rounds each recording
                has.
        """
        if not strategies:
            raise ValueError("give at least one strategy to verify")
        planned: list[tuple[Boundary, Environment]] = []
        scanned: list[tuple[Sequence[BaseEvent], Sequence[int] | None]] = []
        for t, recording in enumerate(recordings):
            events = tuple(recording.events)
            _require_rounds(t, events)
            cuts = recording.cuts
            if cuts is None:
                cuts = select_cuts(events, every=every, min_prefix=min_prefix)
            planned.extend((make_boundary(events, cut, trajectory=t), recording.environment) for cut in cuts)
            scanned.append((events, recording.cuts))
        if not planned:
            raise ValueError(_no_boundaries(scanned, min_prefix=min_prefix))
        logger.info("verifying %d strategies at %d boundaries", len(strategies), len(planned))

        gate = asyncio.Semaphore(self.concurrency)
        results = await asyncio.gather(*(self._verify_boundary(b, env, strategies, gate) for b, env in planned))

        by_strategy: dict[str, list[BoundaryResult]] = {name: [] for name in strategies}
        pre: list[Rollout] = []
        for boundary_results, boundary_pre in results:
            pre.extend(boundary_pre)
            for result in boundary_results:
                by_strategy[result.strategy].append(result)
        return VerificationReport(
            horizon=self.horizon,
            samples=self.samples,
            strategies={name: StrategyReport.build(name, rs, self.horizon) for name, rs in by_strategy.items()},
            failed_pre_rollouts=sum(1 for r in pre if r.ending == "error"),
            pre_rollouts=len(pre),
            pre_errors=error_counts(pre),
        )

    async def _verify_boundary(
        self,
        boundary: Boundary,
        environment: Environment,
        strategies: Mapping[str, CompactStrategy],
        gate: asyncio.Semaphore,
    ) -> tuple[list[BoundaryResult], tuple[Rollout, ...]]:
        names = list(strategies)
        outcomes = await asyncio.gather(*(self._gated_compact(strategies[n], boundary, gate) for n in names))
        # PRE serves only the strategies that compacted; with none, it would be compared with nothing.
        samples = self.samples if any(isinstance(o, CompactedContext) for o in outcomes) else 0
        pre_task = asyncio.gather(
            *(self._gated_rollout(boundary.context, boundary, environment, "pre", i, gate) for i in range(samples))
        )
        post_tasks: list[asyncio.Future[list[Rollout]]] = [
            asyncio.gather(
                *(self._gated_rollout(o.events, boundary, environment, "post", i, gate) for i in range(self.samples))
            )
            if isinstance(o, CompactedContext)
            else asyncio.gather()
            for o in outcomes
        ]
        pre, *posts = await asyncio.gather(pre_task, *post_tasks)
        scorable_pre = [r.actions for r in pre if r.ending != "error"]
        results = []
        for name, outcome, post in zip(names, outcomes, posts, strict=True):
            scorable_post = [r.actions for r in post if r.ending != "error"]
            deltas = (
                score_boundary(scorable_pre, scorable_post, boundary.history, range(1, self.horizon + 1))
                if scorable_pre and scorable_post
                else ()
            )
            compacted = outcome if isinstance(outcome, CompactedContext) else None
            results.append(
                BoundaryResult(
                    trajectory=boundary.trajectory,
                    cut=boundary.cut,
                    strategy=name,
                    deltas=deltas,
                    pre_size=boundary.size,
                    post_size=compacted.size if compacted else None,
                    pre=tuple(pre),
                    post=tuple(post),
                    compaction_tokens=_spent(compacted) if compacted else 0,
                    unchanged=compacted is not None and compacted.events == boundary.context,
                    compaction_error=None if compacted else str(outcome),
                )
            )
        logger.info("boundary %d@%d done", boundary.trajectory, boundary.cut)
        return results, tuple(pre)

    async def _gated_compact(
        self, strategy: CompactStrategy, boundary: Boundary, gate: asyncio.Semaphore
    ) -> CompactedContext | str:
        """The POST context, or the error that kept the strategy from producing one."""
        async with gate:
            try:
                return await compact_context(strategy, boundary)
            except Exception as exc:
                logger.warning(
                    "%s failed to compact boundary %d@%d: %s: %s",
                    type(strategy).__name__,
                    boundary.trajectory,
                    boundary.cut,
                    type(exc).__name__,
                    exc,
                )
                return f"{type(exc).__name__}: {exc}"

    async def _gated_rollout(
        self,
        context: Sequence[BaseEvent],
        boundary: Boundary,
        environment: Environment,
        arm: Arm,
        sample: int,
        gate: asyncio.Semaphore,
    ) -> Rollout:
        async with gate:
            return await run_rollout(
                self.agent, context, environment, boundary.prefix, horizon=self.horizon, arm=arm, sample=sample
            )


def _require_rounds(trajectory: int, events: Sequence[BaseEvent]) -> None:
    """Reject a history whose tool results are not closed into rounds, which no cut can resume."""
    if any(isinstance(e, ToolResultsEvent) for e in events):
        return
    if any(isinstance(e, ToolResultEvent) for e in events):
        raise ValueError(
            f"recording {trajectory} has tool results but no ToolResultsEvent, so no point in it can be resumed. "
            "This is what an ag2.eval Trace rebuilt from telemetry spans holds (its events from run_agent or "
            "evaluate_traces): each tool call and result, but not the user request, the calls on each model "
            "response, or the ToolResultsEvent that closes each round. No setting of every, min_prefix or cuts "
            "can fix that. Record the agent's own stream instead: run agent.ask(..., stream=stream) and pass "
            "list(await stream.history.get_events())."
        )


def _shape(trajectory: int, events: Sequence[BaseEvent], cuts: Sequence[int] | None) -> str:
    if cuts is not None:
        return f"recording {trajectory}: {len(cuts)} cuts given"
    actions = len(actions_from_events(events))
    rounds = len(resumable_cuts(events))
    return (
        f"recording {trajectory}: {actions} action{'' if actions == 1 else 's'} "
        f"in {rounds} tool round{'' if rounds == 1 else 's'}"
    )


def _no_boundaries(scanned: Sequence[tuple[Sequence[BaseEvent], Sequence[int] | None]], *, min_prefix: int) -> str:
    """Why no boundary was found, and what to change."""
    if not scanned:
        return "no boundary to verify: no recordings given"
    shapes = [_shape(t, events, cuts) for t, (events, cuts) in enumerate(scanned[:5])]
    listed = "; ".join(shapes) + ("; ..." if len(scanned) > 5 else "")
    return (
        f"no boundary to verify ({listed}). The first boundary is taken once min_prefix={min_prefix} "
        "actions have executed, and only where another tool round follows: calls issued in one model "
        "response are one round, and the last round is never a boundary. Record longer runs, lower "
        "min_prefix, or pass Recording(..., cuts=[...])."
    )


def _spent(context: CompactedContext) -> int:
    total = 0
    for event in context.usage:
        usage = event.usage
        total += int(usage.prompt_tokens or 0) + int(usage.completion_tokens or 0)
    return total
