# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Conversation inputs, attribution scores and execution usage for SAFARI."""

from collections.abc import Sequence
from dataclasses import dataclass

from ag2.eval.scorers import Attribution

__all__ = ("Conversation", "Diagnosis", "ErrorMode", "Event", "GroupScore", "Localization", "ModeScore", "StageUsage")


@dataclass(frozen=True, slots=True)
class Event:
    """A recorded event and its optional source coordinate."""

    agent: str
    content: str
    coordinate: str | None = None

    def __post_init__(self) -> None:
        if not self.agent.strip() or not self.content.strip():
            raise ValueError("an event needs a nonempty agent and recorded content")
        if "\n" in self.agent or "\r" in self.agent:
            raise ValueError("agent names must fit on one header line")
        if self.coordinate is not None and (
            not self.coordinate.strip() or "\n" in self.coordinate or "\r" in self.coordinate
        ):
            raise ValueError("coordinates must be nonempty single-line strings")


@dataclass(frozen=True, slots=True)
class Conversation:
    """A known-failed execution and its public, transitively closed visibility relation.

    ``predecessors[t]`` contains every earlier event visible to event ``t``.
    Supply the recorded visibility relation for concurrent executions. Use
    :meth:`sequential` when every event sees all preceding events.
    """

    task: str
    events: tuple[Event, ...]
    predecessors: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "predecessors", tuple(tuple(p) for p in self.predecessors))
        if not self.task.strip() or not self.events or len(self.events) != len(self.predecessors):
            raise ValueError("a task, events and one visible predecessor set per event are required")
        coordinates = [
            event.coordinate if event.coordinate is not None else str(i) for i, event in enumerate(self.events)
        ]
        if len(set(coordinates)) != len(coordinates):
            raise ValueError("event coordinates must be unique")
        for index, parents in enumerate(self.predecessors):
            if tuple(sorted(set(parents))) != parents or any(type(p) is not int or not 0 <= p < index for p in parents):
                raise ValueError("visible predecessors must be sorted unique earlier event indices")
            if any(not set(self.predecessors[p]).issubset(parents) for p in parents):
                raise ValueError("the visible predecessor relation must be transitively closed")

    @classmethod
    def sequential(cls, task: str, events: Sequence[Event]) -> "Conversation":
        """Explicitly declare that every event saw every preceding event."""
        return cls(task, tuple(events), tuple(tuple(range(i)) for i in range(len(events))))


@dataclass(frozen=True, slots=True)
class ErrorMode:
    """One caller-supplied category, its meaningful name and its definition."""

    id: str
    name: str
    definition: str

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.id, self.name, self.definition)):
            raise ValueError("error modes need a nonempty id, name and definition")
        if any("\n" in value or "\r" in value for value in (self.id, self.name)):
            raise ValueError("error-mode ids and names must fit on one line")


@dataclass(frozen=True, slots=True)
class GroupScore:
    """A visible-predecessor group and its temporal ranking affinity."""

    events: tuple[int, ...]
    anomaly: float
    affinity: float


@dataclass(frozen=True, slots=True)
class Localization:
    """Who/When readout; indices refer to ``Conversation.events``."""

    step: int
    agent: str
    owner_seed: int
    alpha: float
    event_scores: tuple[float, ...]
    groups: tuple[GroupScore, ...]


@dataclass(frozen=True, slots=True)
class ModeScore:
    """Independent definition fit plus matched category-name evidence."""

    mode: str
    definition_log_odds: float
    name_evidence: float
    total: float


@dataclass(frozen=True, slots=True)
class StageUsage:
    """Decoder calls and processed, independent-equivalent and scored input tokens."""

    stage: str
    processed_tokens: int
    independent_tokens: int
    scored_tokens: int
    decoder_forwards: int = 1


@dataclass(frozen=True, slots=True)
class Diagnosis:
    """Attribution and the numeric evidence used to produce it."""

    attribution: Attribution
    localization: Localization
    surprise: tuple[float, ...]
    diagnostic_evidence: tuple[float, ...]
    modes: tuple[ModeScore, ...]
    usage: tuple[StageUsage, ...]

    @property
    def decoder_forwards(self) -> int:
        """Number of decoder executions, including all candidate branches."""
        return sum(stage.decoder_forwards for stage in self.usage)

    @property
    def processed_tokens(self) -> int:
        """Total input positions processed by the three decoder executions."""
        return sum(stage.processed_tokens for stage in self.usage)
