# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any, Self, Union
from uuid import uuid4

from .base import BaseEvent, Field, _ToolScopedEvent
from .delegation import InertEvent
from .tool_events import ToolCallsEvent


def _add_tokens(a: float | None, b: float | None) -> float | None:
    """Add two optional token counts. ``None + None`` stays ``None`` so a
    field absent on both sides isn't fabricated as ``0``; if either side has a
    value, the missing side counts as ``0``."""
    if a is None and b is None:
        return None
    return (a or 0) + (b or 0)


@dataclass(frozen=True, slots=True)
class Usage:
    """Token usage normalized across LLM providers.

    Every provider mapper fills the fields with the same meaning (ADR 0036), so a
    consumer never needs to know which provider reported them.
    """

    prompt_tokens: float | None = None
    """The whole input the model read, including tokens read from or written to
    the cache. The uncached input is ``prompt_tokens`` minus both cache counts."""
    completion_tokens: float | None = None
    """The whole output, including ``thinking_tokens``."""
    total_tokens: float | None = None
    cache_read_input_tokens: float | None = None
    """The part of ``prompt_tokens`` read from the provider's prompt cache."""
    cache_creation_input_tokens: float | None = None
    """The part of ``prompt_tokens`` written to the provider's prompt cache."""
    cache_creation_extended_input_tokens: float | None = None
    """The part of ``cache_creation_input_tokens`` written with the provider's
    extended cache retention: OpenAI's 12-hour TTL, Anthropic's 1-hour TTL.

    Extended writes are priced differently from default-retention writes; the
    duration is provider-specific, so read it together with ``UsageEvent.provider``.
    ``None`` where the provider reported no per-retention breakdown.
    """
    thinking_tokens: float | None = None

    def __bool__(self) -> bool:
        return any((
            self.prompt_tokens,
            self.completion_tokens,
            self.total_tokens,
            self.cache_read_input_tokens,
            self.cache_creation_input_tokens,
            self.cache_creation_extended_input_tokens,
            self.thinking_tokens,
        ))

    def __add__(self, other: "Usage") -> "Usage":
        """Field-wise sum so ``sum(usages, Usage())`` aggregates an iterable."""
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            prompt_tokens=_add_tokens(self.prompt_tokens, other.prompt_tokens),
            completion_tokens=_add_tokens(self.completion_tokens, other.completion_tokens),
            total_tokens=_add_tokens(self.total_tokens, other.total_tokens),
            cache_read_input_tokens=_add_tokens(self.cache_read_input_tokens, other.cache_read_input_tokens),
            cache_creation_input_tokens=_add_tokens(
                self.cache_creation_input_tokens, other.cache_creation_input_tokens
            ),
            cache_creation_extended_input_tokens=_add_tokens(
                self.cache_creation_extended_input_tokens, other.cache_creation_extended_input_tokens
            ),
            thinking_tokens=_add_tokens(self.thinking_tokens, other.thinking_tokens),
        )


class ModelEvent(BaseEvent):
    """Base class for all model-related events."""


class ModelReasoning(ModelEvent):
    """Intermediate reasoning content emitted by the model.

    Transient: intermediate thinking content, not part of the final response.
    """

    __transient__ = True

    content: str = Field(kw_only=False)


class ModelMessage(ModelEvent):
    """Single message emitted by the model.

    Transient: already embedded in ``ModelResponse.message``.
    Not persisted to durable storage by default.
    """

    __transient__ = True

    content: str = Field(kw_only=False)

    metadata: dict[str, Any] = Field(default_factory=dict)


class MultipartModelMessage(ModelEvent):
    """One model message whose ordered text parts are retained in ``ModelResponse``."""

    __transient__ = True

    parts: list[str] = Field(kw_only=False)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def content(self) -> str:
        """The complete text without added separators."""
        return "".join(self.parts)


@dataclass(frozen=True, slots=True)
class BinaryResult:
    """Binary result emitted by the model."""

    data: bytes
    metadata: dict[str, Any] = dataclass_field(default_factory=dict)

    @property
    def name(self) -> str:
        name: str = self.metadata.get("filename", "generated_file")
        return name

    async def content(self) -> bytes:
        return self.data


class ModelResponse(ModelEvent):
    """Final model response produced for a given request."""

    # Event classes overload `|` for the subscription DSL, not type unions.
    message: Union[ModelMessage, MultipartModelMessage, None] = Field(default=None, kw_only=False)  # noqa: UP007
    tool_calls: ToolCallsEvent = Field(default_factory=ToolCallsEvent)
    usage: Usage = Field(default_factory=Usage)
    # One response can cover several model calls. Only the source events are
    # persisted for accounting; this handoff is not part of replay history.
    _usage_sources: "tuple[UsageEvent, ...]" = Field(default=(), compare=False, repr=False)
    response_force: bool = False

    files: list[BinaryResult] = Field(default_factory=list)

    # Tracing information
    model: str | None = Field(default=None, compare=False)
    provider: str | None = Field(default=None, compare=False)
    finish_reason: str | None = Field(default=None, compare=False)
    response_id: str | None = Field(default=None, compare=False)
    """The provider's own identifier for this response. Absent when the provider
    supplied none — never synthesised, since a fabricated id is indistinguishable
    from a real one downstream."""

    def _usage_events(self, *, kind: str = "model_call") -> Iterator["UsageEvent"]:
        """Publish the sources or the ordinary one-call response, never both."""
        if self._usage_sources:
            for source in self._usage_sources:
                if source.kind != kind:
                    source = copy(source)
                    source.kind = kind
                yield source
        elif self.usage:
            yield UsageEvent(
                self.usage,
                kind=kind,
                model=self.model,
                provider=self.provider,
                finish_reason=self.finish_reason if kind == "model_call" else None,
            )

    @property
    def metadata(self) -> dict[str, Any]:
        return self.message.metadata if self.message else {}

    @property
    def content(self) -> str | None:
        return self.message.content if self.message else None

    def __repr__(self) -> str:
        if self.message:
            text = f"content={self.message.content}"
            if self.message.metadata:
                text += f", metadata={self.message.metadata}"
        else:
            text = "content=None"
        if self.tool_calls:
            text += f", tool_calls={self.tool_calls}"
        if self.usage:
            text += f", usage={self.usage}"
        if self.files:
            text += f", files={len(self.files)}"
        return f"ModelResponse({text})"

    def to_api(self) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "content": self.message.content if self.message else None,
            "role": "assistant",
        }
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls.to_api()
        return msg


class ClientToolHandoff(ModelResponse):
    """Ends a turn by handing pending tool calls to the application.

    The original model response already records the calls for replay. This
    event is for dispatch only and is not retained in history by default.
    """

    __transient__ = True
    __conversational__ = False


class UsageEvent(InertEvent):
    """Token usage for a single unit of work, emitted at the point the tokens
    are spent.

    Decoupled from :class:`ModelResponse` so token accounting is independent of
    whether a response is produced and persisted: every LLM call (main loop,
    live session, history compaction, memory aggregation) emits one source
    record. Ancestors receive the original UsageEvent without an envelope or
    rollup. :class:`~ag2.UsageReport`
    aggregates the event log over these events alone — the single source of
    truth, so there is no double counting.

    Persisted (not transient): the report reads it back from history.
    Not conversational: telemetry, so it must not drive history management
    (compaction trigger, retention window, summary input).
    """

    __conversational__ = False

    event_id: str = Field(default_factory=lambda: uuid4().hex, compare=False, repr=False)
    usage: Usage = Field(default_factory=Usage, kw_only=False)
    missing_counts_unknown: bool = Field(default=False, compare=False, repr=False)
    """An omitted count is unknown, not zero, even when another call reports it."""
    kind: str = Field(default="model_call")
    """Original stage: model_call, compaction, aggregation, or a client-specific kind.

    Archived records may contain the old subtask rollup kind.
    """

    model: str | None = Field(default=None, compare=False)
    provider: str | None = Field(default=None, compare=False)
    finish_reason: str | None = Field(default=None, compare=False)
    label: str | None = Field(default=None, compare=False)
    """Sub-agent name on an archived ``"subtask"`` rollup; ``None`` otherwise.

    Spend forwarded from a sub-agent names it in ``agent_name`` instead.
    """
    task_id: str | None = Field(default=None, compare=False)
    """The delegation that spent these tokens; ``None`` for the local agent's own spend."""
    agent_name: str | None = Field(default=None, compare=False)
    """The sub-agent that spent these tokens; ``None`` for the local agent's own spend."""
    parts: "list[UsageEvent]" = Field(default_factory=list, compare=False)
    """Legacy rollup details retained for reading archived records.

    New delegations forward source events and do not populate this field.
    For an archived ``"subtask"`` rollup, the model calls it sums, each under its own provider and model.

    For a reader that has to count each provider's figures its own way before
    adding them up. :class:`~ag2.UsageReport` reads the rollup alone, so these
    are never counted twice.
    """

    def as_local(self) -> Self:
        """A new publication: a fresh ``event_id`` and no inherited provenance."""
        event = copy(super().as_local())
        event.event_id = uuid4().hex
        event.task_id = None
        event.agent_name = None
        return event


class ModelMessageChunk(ModelEvent):
    """Chunk of a streamed model message.

    Transient: superseded by the final ``ModelResponse`` which carries the
    complete content.  Not persisted to durable storage by default.
    """

    __transient__ = True

    content: str = Field(kw_only=False)


class HumanInputRequest(_ToolScopedEvent):
    """Event requesting input from a human user.

    ``timeout`` is how long the asking call waits, in seconds, or ``None`` for
    indefinitely. It rides on the event so a transport routing the question to a
    remote human can tell them when it stops being worth answering.

    Reply to the published request's opaque ``id``. Nested tools publish a copy
    with a fresh AG2-owned ID, even when the caller supplied a custom one.
    """

    id: str = Field(default_factory=lambda: str(uuid4()), compare=False)
    content: str = Field(kw_only=False)
    timeout: float | None = Field(default=None, compare=False)
    task_id: str | None = Field(default=None, compare=False)
    """The delegation this request reached the stream through, or ``None`` if raised on it directly.

    Stamped by ``run_task`` as it forwards a sub-task's question to its parent,
    so a transport can say which delegation is asking.
    """

    def reply(self, answer: object) -> "HumanMessage":
        """Turn a hook's answer into a message correlated with this request.

        Protocol-specific requests can also accept their SDK's native result.
        """
        if not isinstance(answer, (str, HumanMessage)):
            raise TypeError(f"{type(self).__name__} expected a string or HumanMessage, got {type(answer).__name__}")
        return HumanMessage.ensure_message(answer, parent_id=self.id)

    def _nested(self, outer_call_id: str) -> Self:
        # A late reply may carry only this ID. Mark it without exposing any
        # provider or application identifier to the transport.
        request = copy(self)
        request.id = f"ag2:nested:{uuid4().hex}"
        request.outer_call_id = outer_call_id
        return request


@dataclass(frozen=True, slots=True)
class ApprovalChoice:
    """One answer a tool approval offers beyond a plain yes or no.

    Attributes:
        value: The answer to give to pick this choice.
        label: What to show for it.
    """

    value: str
    label: str


class ToolApprovalRequest(HumanInputRequest):
    """A human-input request asking whether one tool call may go ahead.

    A :class:`HumanInputRequest` carrying the call it is about, so a transport
    rendering the question can name it rather than making the human read it out
    of the prose.

    ``choices`` lists answers the asker accepts besides a plain yes or no, so a
    transport can offer one button per choice instead of two. Empty means yes
    or no is the whole of it.
    """

    tool_call_id: str = Field(compare=False)
    choices: list[ApprovalChoice] = Field(default_factory=list)


class HumanMessage(_ToolScopedEvent):
    """Event representing a human user's response."""

    parent_id: str = Field(default="", compare=False)
    content: str = Field(kw_only=False)

    @property
    def _is_nested_reply(self) -> bool:
        return isinstance(self.parent_id, str) and re.fullmatch(r"ag2:nested:[0-9a-f]{32}", self.parent_id) is not None

    @classmethod
    def ensure_message(cls, content: "str | HumanMessage", parent_id: str) -> "HumanMessage":
        msg = content if isinstance(content, HumanMessage) else cls(content)
        if not msg.parent_id:
            # Set parent_id after creation to hide this option from public API
            msg.parent_id = parent_id
        return msg


class ApprovalChoiceMessage(HumanMessage):
    """A human's answer to a :class:`ToolApprovalRequest` that picks one of its ``choices``.

    ``content`` is the picked :attr:`ApprovalChoice.value`, exactly as offered.
    A plain :class:`HumanMessage` is a yes or no in words; this one is a
    selection, so the asker matches it against its choices and never reads it
    as a word. A choice whose value happens to be ``"y"`` or ``"n"`` therefore
    means that choice, not yes or no.
    """
