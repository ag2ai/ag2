# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Prebuilt scorers for tool-use and delegation correctness.

These are factory functions: each call returns a :class:`Scorer` ready
to drop into ``scorers=[...]``::

    from ag2.eval.scorers import tool_called, no_tool_errors, no_subagent_failures

    scorers = [
        tool_called("get_weather"),
        no_tool_errors(),
        no_subagent_failures(),
    ]

The closures inside each factory are created once per scorer instance
(at user setup time), not per task — same shape as a decorator factory,
which AGENTS.md explicitly permits.
"""

from ag2._telemetry_consts import ATTR_SUBAGENT_NAME, ATTR_SUBAGENT_STATUS, SUBAGENT_STATUS_FAILED
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent

from ..scorer import Scorer
from ..trace import Trace

__all__ = (
    "no_subagent_failures",
    "no_tool_errors",
    "tool_called",
)


def _subagent_outcome(event: ToolResultEvent) -> tuple[str | None, str] | None:
    """Return ``(worker_name, status)`` for a delegation ``ToolResultEvent``, or ``None``."""
    if isinstance(event, ToolErrorEvent):
        return None
    metadata = event.result.metadata
    status = metadata.get(ATTR_SUBAGENT_STATUS)
    if not isinstance(status, str) or not status:
        return None
    name = metadata.get(ATTR_SUBAGENT_NAME)
    return (name if isinstance(name, str) and name else None, status)


def _is_subagent_failure(event: ToolResultEvent) -> bool:
    outcome = _subagent_outcome(event)
    return outcome is not None and outcome[1] == SUBAGENT_STATUS_FAILED


def tool_called(name: str, *, exactly: int | None = None) -> Scorer:
    """Pass iff the agent called the tool ``name``.

    Args:
        name: The tool name to look for in ``ToolCallEvent.name``.
        exactly: If set, pass iff the call count equals this value.
            Default (``None``) means "at least one call".

    Returns:
        A :class:`Scorer` with key ``"tool_called[<name>]"`` so multiple
        instances coexist in one run without clashing.
    """

    def _check(trace: Trace) -> bool:
        count = len(trace.events_of(ToolCallEvent, name=name))
        if exactly is not None:
            return count == exactly
        return count >= 1

    return Scorer(_check, key=f"tool_called[{name}]")


def no_tool_errors() -> Scorer:
    """Pass iff zero :class:`ToolErrorEvent`\\ s fired during the run."""

    def _check(trace: Trace) -> bool:
        return len(trace.events_of(ToolErrorEvent)) == 0

    return Scorer(_check, key="no_tool_errors")


def no_subagent_failures() -> Scorer:
    """Pass iff zero delegated sub-agents failed during the run.

    Reads the structured ``ag2.subagent.status`` metadata attached by
    ``subagent_tool`` (and preserved across telemetry spans), rather than
    inferring from tool names or message text. Intentional cancellations
    (``"cancelled"``) and plain tool errors do not fail this check.
    """

    def _check(trace: Trace) -> bool:
        return not any(_is_subagent_failure(event) for event in trace.events_of(ToolResultEvent))

    return Scorer(_check, key="no_subagent_failures")
