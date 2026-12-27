# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Trace — a read-only view of one graded unit of work.

A :class:`Trace` is what every scorer sees: the ordered sequence of *typed*
events (``ModelResponse``, ``ToolCallEvent``, ``ToolResultEvent``, …) plus the
run-level signals — wall-clock duration and the exception, if the run crashed.
Scorers consume structure directly (``trace.events_of(ToolCallEvent)``) rather
than parsing free-form text.

A Trace is **reconstructed from OpenTelemetry spans** — the same path for a live
``run_agent`` and for grading stored / cloud traces via ``evaluate_traces`` — so it carries
exactly what those spans captured. Stream-only events that never become spans
(``HaltEvent``, ``ToolNotFoundEvent``) are absent on this path; see
:mod:`ag2.eval.sources._spans`.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from ag2.events import BaseEvent, ModelRequest, ModelResponse, ToolCallEvent, ToolResultEvent
from ag2.usage import UsageReport

__all__ = (
    "TokenUsage",
    "Trace",
)


_E = TypeVar("_E", bound=BaseEvent)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token counts summed across every model call in one task.

    ``input`` is the whole input, cache included (ADR 0036).
    ``cache_creation`` and ``cache_read`` are parts of ``input``, reported
    separately so that scorers and dashboards can attribute prompt-cache
    savings; the uncached input is ``input`` minus both. :attr:`total` is
    input + output.
    """

    input: int = 0
    output: int = 0
    cache_creation: int = 0
    cache_read: int = 0

    @property
    def total(self) -> int:
        """Sum of ``input`` and ``output`` tokens; cache tokens are counted once, inside ``input``."""
        return self.input + self.output


class Trace:
    """Read-only view of one captured eval run.

    Scorers receive a Trace through the ``trace`` parameter (resolved by
    name by the ``@scorer`` decorator). Use :meth:`events_of` to filter
    by event type, and :attr:`has_final_answer`, :attr:`tokens`,
    :attr:`duration_ms` and :attr:`exception` for run-level signals.

    Trace is constructed by the eval runner and has no equivalent inside
    ``ag2`` itself — it is an eval-only view object.
    """

    __slots__ = ("_events", "_exception", "_duration_ms", "_has_final_answer", "_final_text", "_turn_events")

    def __init__(
        self,
        *,
        events: Iterable[BaseEvent],
        exception: BaseException | None,
        duration_ms: int,
        has_final_answer: bool | None = None,
        _turn_text: str | None = None,
        _turn_events: Sequence[BaseEvent] | None = None,
    ) -> None:
        self._events: tuple[BaseEvent, ...] = tuple(events)
        self._exception = exception
        self._duration_ms = duration_ms
        if _turn_events is None:
            # An inbox drain continues the current turn, even when sent by a user.
            start = 0
            for i, event in enumerate(self._events):
                if isinstance(event, ModelRequest) and event.starts_turn:
                    start = i
            _turn_events = self._events[start:]
        self._turn_events = tuple(_turn_events)
        self._final_text = _turn_text if _turn_text is not None else self._reply_text(has_final_answer)
        if has_final_answer is False and self._final_text:
            # Discard intermediate text, but keep a captured empty string distinct from missing content.
            self._final_text = None
        self._has_final_answer = bool(self._final_text) if has_final_answer is None else has_final_answer

    def _reply_text(self, has_final_answer: bool | None) -> str | None:
        """Only a local reply can answer the turn. Never project a worker's private response."""
        for event in reversed(self._turn_events):
            if isinstance(event, ModelResponse):
                return event.content if not event.tool_calls or event.response_force else None
            # Only infer an intermediate reply from event order on older traces.
            # An observer can run a tool after the agent has already answered.
            if has_final_answer is None and isinstance(event, (ToolCallEvent, ToolResultEvent)):
                break
        return None

    @property
    def has_final_answer(self) -> bool:
        """Whether the traced agent returned non-empty text, even if not captured."""
        return self._has_final_answer

    @property
    def events(self) -> tuple[BaseEvent, ...]:
        """Every event emitted on the agent's stream during this task, in order."""
        return self._events

    @property
    def exception(self) -> BaseException | None:
        """Exception raised by ``agent.ask(...)``, or ``None`` on clean completion."""
        return self._exception

    @property
    def duration_ms(self) -> int:
        """Wall-clock duration of the task, in milliseconds."""
        return self._duration_ms

    @property
    def tokens(self) -> TokenUsage:
        """Token counts summed across every :class:`UsageEvent` in this run.

        ``UsageEvent`` is the framework's accounting record, emitted wherever
        tokens are spent, and :class:`~ag2.UsageReport` — the same aggregation
        the framework reports as your bill — is reused here rather than
        maintaining a parallel summation.

        Deliberately *not* :class:`ModelResponse`. Most spend never produces
        one: a delegating agent's workers report original UsageEvent records,
        history compaction and memory aggregation report usage alone, and live
        sessions map realtime usage straight to the accounting event. Counting
        responses *as well* would double every main-loop call, which emits both.
        """
        total = UsageReport.from_events(self._events).total
        return TokenUsage(
            input=int(total.prompt_tokens or 0),
            output=int(total.completion_tokens or 0),
            cache_creation=int(total.cache_creation_input_tokens or 0),
            cache_read=int(total.cache_read_input_tokens or 0),
        )

    def events_of(
        self,
        event_type: type[_E],
        *,
        name: str | None = None,
    ) -> tuple[_E, ...]:
        """Return events matching ``event_type`` (and optionally ``.name``).

        ``isinstance`` is used to test the type, so subclasses match too.
        When ``name`` is supplied, only events whose ``.name`` attribute
        equals it are returned — useful for tool events::

            trace.events_of(ToolCallEvent, name="get_weather")

        Events without a ``name`` attribute are excluded when ``name`` is set.

        Returns:
            A tuple preserving original event order.
        """
        if name is None:
            return tuple(e for e in (event.source_event for event in self._events) if isinstance(e, event_type))
        return tuple(
            e
            for e in (event.source_event for event in self._events)
            if isinstance(e, event_type) and getattr(e, "name", None) == name
        )
