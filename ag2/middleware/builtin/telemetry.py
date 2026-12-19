# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import json
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from typing import Any
from weakref import ReferenceType, ref

from ag2._telemetry_consts import (
    ATTR_AGENT_TURN_PATH,
    ATTR_HUMAN_INPUT_PROMPT,
    ATTR_HUMAN_INPUT_RESPONSE,
    ATTR_RESPONSE_HAS_CONTENT,
    ATTR_RESPONSE_TEXT,
    ATTR_SPAN_TYPE,
    ATTR_TOOL_RESULT_TRUNCATED,
    ATTR_USAGE_KIND,
    ATTR_USAGE_LABEL,
    ATTR_USAGE_TOTAL,
    OTEL_INSTRUMENTING_MODULE,
    OTEL_SCHEMA_URL,
    SPAN_TYPE_AGENT,
    SPAN_TYPE_HUMAN_INPUT,
    SPAN_TYPE_LLM,
    SPAN_TYPE_TOOL,
    SPAN_TYPE_USAGE,
    TRACEPARENT_DEP_KEY,
)
from ag2.annotations import Context
from ag2.events import (
    BaseEvent,
    BinaryInput,
    BuiltinToolCallEvent,
    DataInput,
    FileIdInput,
    HumanInputRequest,
    HumanMessage,
    Input,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
    UrlInput,
    UsageEvent,
)
from ag2.events.delegation import _DelegationOutcome
from ag2.middleware.base import (
    AgentTurn,
    BaseMiddleware,
    HumanInputHook,
    LLMCall,
    MiddlewareFactory,
    ToolExecution,
    ToolResultType,
)
from ag2.middleware.describe import MiddlewareDescription
from ag2.usage import usage_event_from
from ag2.utils import TURN_ENTER_CONTEXT_KEY

try:
    from opentelemetry import context as otel_context
    from opentelemetry import trace
    from opentelemetry.propagate import extract
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import SpanKind, StatusCode
except ImportError as _err:
    raise ImportError(
        "OpenTelemetry packages are required for TelemetryMiddleware. Install them with: pip install ag2[tracing]"
    ) from _err


def _get_tracer(tracer_provider: TracerProvider | None = None) -> trace.Tracer:
    provider = tracer_provider or trace.get_tracer_provider()
    return provider.get_tracer(OTEL_INSTRUMENTING_MODULE, schema_url=OTEL_SCHEMA_URL)


# Default cap on the serialized tool result recorded on a tool span.
MAX_TOOL_RESULT_CHARS = 8192
_TOOL_RESULT_TRUNCATION_MARKER = "...[truncated]"


def _json_default(obj: Any) -> Any:
    """Coerce a value ``json`` cannot encode into one it can."""
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    return str(obj)


def _render_tool_result_part(part: Input) -> str | None:
    """Render one ``Input`` part of a tool result as span-attribute text.

    ``None`` for a binary or file part: it has no text, and none is invented for it.
    """
    if isinstance(part, TextInput):
        return part.content
    if isinstance(part, DataInput):
        try:
            return json.dumps(part.data, default=_json_default)
        except Exception:
            # Telemetry must not fail a tool call the tool itself completed.
            return repr(part.data)
    if isinstance(part, UrlInput):
        return part.url
    if isinstance(part, (FileIdInput, BinaryInput)):
        return None
    return repr(part)


def _serialize_tool_result(result: ToolResult, max_chars: int | None) -> tuple[str, bool]:
    """Flatten a ``ToolResult`` into ``(rendered text, was truncated)``.

    A single text part stays an unwrapped plain string for backward
    compatibility; multiple parts are newline-joined, not JSON-wrapped,
    because the attribute is read as free text. ``max_chars=None`` disables
    truncation.
    """
    rendered = "\n".join(text for p in result.parts if (text := _render_tool_result_part(p)) is not None)
    return _truncate_tool_text(rendered, max_chars)


def _truncate_tool_text(rendered: str, max_chars: int | None) -> tuple[str, bool]:
    if max_chars is None or len(rendered) <= max_chars:
        return rendered, False
    keep = max_chars - len(_TOOL_RESULT_TRUNCATION_MARKER)
    if keep < 0:
        return "", True  # Not even the marker fits.
    return rendered[:keep] + _TOOL_RESULT_TRUNCATION_MARKER, True


def _tool_result_message(event: ToolResultEvent, max_chars: int | None) -> dict[str, Any]:
    """Render one tool result as an OpenAI-style ``tool`` message."""
    rendered, _ = _serialize_tool_result(event.result, max_chars)
    return {"role": "tool", "tool_call_id": event.parent_id, "content": rendered}


def _tool_call_api(call: ToolCallEvent) -> dict[str, Any]:
    """Serialise a tool call, keeping ``arguments`` as the provider sent it."""
    # ``ToolCallEvent.to_api`` reparses the JSON; malformed arguments must not raise here.
    return {"id": call.id, "type": "function", "function": {"arguments": call.arguments, "name": call.name}}


def _response_message(response: ModelResponse) -> dict[str, Any]:
    """Render a model reply as an OpenAI-style ``assistant`` message."""
    message: dict[str, Any] = {"content": response.content, "role": "assistant"}
    if response.tool_calls:
        message["tool_calls"] = [_tool_call_api(c) for c in response.tool_calls.calls]
    return message


def _build_input_messages(events: Sequence[BaseEvent], max_tool_result_chars: int | None) -> list[dict[str, Any]]:
    """Serialise the history sent to the model as OpenAI-style message dicts.

    Binary user inputs are omitted; tool results honour ``max_tool_result_chars``.
    """
    # Local: a module-level import cycles via ``ag2.config`` mappers.
    from ag2.compact import CompactionSummary

    # Recorded as AG2 assembled it, repairing nothing: providers disagree on which
    # half of an orphaned tool pair they drop, and dropping one hides the defect.
    # History holds the loose result and its wrapper; emit at the wrapper only.
    wrapped: set[str] = {
        r.parent_id for event in events if isinstance(event, ToolResultsEvent) for r in event.results if r.parent_id
    }
    loose_seen: set[str] = set()

    result: list[dict[str, Any]] = []
    for event in events:
        if isinstance(event, ModelRequest):
            for inp in event.parts:
                if isinstance(inp, TextInput):
                    result.append(inp.to_api())
        elif isinstance(event, ModelResponse):
            message = _response_message(event)
            # The tool batch itself may already have fallen out of the replay window.
            if event.final_tool_call_id is not None and event.content:
                message["content"], _ = _truncate_tool_text(event.content, max_tool_result_chars)
            result.append(message)
        elif isinstance(event, BuiltinToolCallEvent):
            # Server-side tools are sent standalone, never via ``ModelResponse``.
            result.append({"content": None, "role": "assistant", "tool_calls": [_tool_call_api(event)]})
        elif isinstance(event, ToolResultsEvent):
            for r in event.results:
                result.append(_tool_result_message(r, max_tool_result_chars))
        elif isinstance(event, ToolResultEvent):
            # Fallback when the wrapper was never persisted; an id-less result cannot be paired.
            if event.parent_id and event.parent_id not in wrapped and event.parent_id not in loose_seen:
                loose_seen.add(event.parent_id)
                result.append(_tool_result_message(event, max_tool_result_chars))
        elif isinstance(event, CompactionSummary):
            # The synthetic user turn the provider mappers send.
            result.append({"role": "user", "content": f"[Summary of earlier conversation]\n{event.summary}"})
    return result


class _TurnTelemetry:
    """One logical turn and usage subscription, shared by its stacked exporters."""

    def __init__(self, context: Context, span: trace.Span, parent: "_TurnTelemetry | None") -> None:
        self.context_id = id(context)
        turn_id = trace.format_span_id(span.get_span_context().span_id)
        self.path: tuple[str, ...] = (*parent.path, turn_id) if parent else (turn_id,)
        self.owners: list[ReferenceType[_TelemetryMiddlewareInstance]] = []
        self.seen: set[str] = set()

    async def __call__(self, event: BaseEvent) -> None:
        record = usage_event_from(event)
        if record is not None and record.event_id not in self.seen:
            self.seen.add(record.event_id)
            for owner in self.owners:
                if (middleware := owner()) is not None:
                    await middleware.record_usage_span(record)


class TelemetryMiddleware(MiddlewareFactory):
    """Middleware that emits OpenTelemetry spans for agent turns, LLM calls, tool executions, and human input.

    Follows the OpenTelemetry GenAI Semantic Conventions.

    Args:
        tracer_provider: Optional TracerProvider. Defaults to the global provider.
        capture_content: Whether to include message content, tool arguments/results in spans. Defaults to True.
        max_tool_result_chars: Cap on the serialized tool result recorded per tool span. Defaults to
            ``MAX_TOOL_RESULT_CHARS`` (8192). ``None`` disables truncation; large results may then exceed
            your backend's attribute or payload limits.
        agent_name: Agent name for span attributes. If not set, defaults to "unknown".
        provider_name: LLM provider name (e.g. "openai", "anthropic").
        model_name: Model name (e.g. "gpt-4o-mini").
        span_attributes: Optional dict of extra key-value pairs stamped onto every span this middleware emits.
    """

    def __init__(
        self,
        *,
        tracer_provider: TracerProvider | None = None,
        capture_content: bool = True,
        max_tool_result_chars: int | None = MAX_TOOL_RESULT_CHARS,
        agent_name: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        span_attributes: dict[str, str] | None = None,
    ) -> None:
        self._tracer = _get_tracer(tracer_provider)
        self._capture_content = capture_content
        self._max_tool_result_chars = max_tool_result_chars
        self._agent_name = agent_name or "unknown"
        self._provider_name = provider_name
        self._model_name = model_name
        self._span_attributes: dict[str, str] = span_attributes or {}

    def describe(self) -> MiddlewareDescription:
        # span_attributes may carry secrets; report keys only.
        return MiddlewareDescription(
            kind=type(self).__qualname__,
            config={
                "capture_content": self._capture_content,
                "max_tool_result_chars": self._max_tool_result_chars,
                "agent_name": self._agent_name,
                "provider_name": self._provider_name,
                "model_name": self._model_name,
                "span_attributes": tuple(sorted(self._span_attributes)),
            },
        )

    def __call__(self, event: BaseEvent, context: Context) -> BaseMiddleware:
        return _TelemetryMiddlewareInstance(
            event,
            context,
            tracer=self._tracer,
            capture_content=self._capture_content,
            max_tool_result_chars=self._max_tool_result_chars,
            agent_name=self._agent_name,
            provider_name=self._provider_name,
            model_name=self._model_name,
            span_attributes=self._span_attributes,
        )


class _TelemetryMiddlewareInstance(BaseMiddleware):
    def __init__(
        self,
        event: BaseEvent,
        context: Context,
        *,
        tracer: trace.Tracer,
        capture_content: bool,
        max_tool_result_chars: int | None,
        agent_name: str,
        provider_name: str | None,
        model_name: str | None,
        span_attributes: dict[str, str],
    ) -> None:
        super().__init__(event, context)
        self._turn_context: otel_context.Context | None = None
        self._turn_path: tuple[str, ...] = ()
        self._stacked = False
        self._tracer = tracer
        self._capture_content = capture_content
        self._max_tool_result_chars = max_tool_result_chars
        self._agent_name = agent_name
        self._provider_name = provider_name
        self._model_name = model_name
        self._span_attributes = span_attributes

    def _span(
        self, name: str, kind: SpanKind, *, context: otel_context.Context | None = None
    ) -> contextlib.AbstractContextManager[trace.Span]:
        # A second exporter for the same turn (e.g. run_agent) must not become
        # the ambient parent of the application's calls or delegated workers.
        if self._stacked:
            return self._tracer.start_span(name, kind=kind, context=self._turn_context or context)
        return self._tracer.start_as_current_span(name, kind=kind, context=context)

    async def on_turn(
        self,
        call_next: AgentTurn,
        event: BaseEvent,
        context: Context,
    ) -> ModelResponse:
        # When this turn was triggered by a network envelope, the hub's
        # network.envelope span traceparent is relayed via dependencies
        # (the Envelope itself never reaches middleware). Parent the
        # invoke_agent span under it. Absent → fresh root, as before.
        turn_key = "ag2.otel.turn"
        active = otel_context.get_value(turn_key)
        turn = active if isinstance(active, _TurnTelemetry) else None
        parent_ctx = None
        traceparent = context.dependencies.get(TRACEPARENT_DEP_KEY)
        if traceparent:
            envelope = extract({"traceparent": traceparent})
            # Only an agent already running inside this envelope can supply
            # a more specific parent (e.g. the delegating tool).
            active_trace_id = trace.get_current_span().get_span_context().trace_id
            if turn is None or active_trace_id != trace.get_current_span(envelope).get_span_context().trace_id:
                parent_ctx = envelope
                turn = None

        self._stacked = turn is not None and turn.context_id == id(context)
        with self._span(
            f"invoke_agent {self._agent_name}",
            kind=SpanKind.INTERNAL,
            context=parent_ctx,
        ) as span:
            for k, v in self._span_attributes.items():
                span.set_attribute(k, v)
            span.set_attribute(ATTR_SPAN_TYPE, SPAN_TYPE_AGENT)
            span.set_attribute("gen_ai.operation.name", "invoke_agent")
            span.set_attribute("gen_ai.agent.name", self._agent_name)
            if self._provider_name:
                span.set_attribute("gen_ai.provider.name", self._provider_name)
            if self._model_name:
                span.set_attribute("gen_ai.request.model", self._model_name)

            # Late usage and non-current spans need an explicit parent.
            self._turn_context = trace.set_span_in_context(span)
            if turn is None or not self._stacked:
                turn = _TurnTelemetry(context, span, turn)
                # Outer middleware can emit usage after this span closes (ADR 0014).
                # Release the shared watcher before the run gives up the stream lock,
                # even if a failed worker's traceback keeps its middleware alive.
                enter_context = context.dependencies[TURN_ENTER_CONTEXT_KEY]
                enter_context(context.stream.where(UsageEvent).sub_scope(turn))
            # Keep the primary span IDs so a partial export can find the nearest
            # recorded ancestor even when a whole intermediate agent is absent.
            if self._stacked or len(turn.path) > 1:
                span.set_attribute(ATTR_AGENT_TURN_PATH, turn.path)
            self._turn_path = turn.path
            turn.owners.append(ref(self))

            token = otel_context.attach(otel_context.set_value(turn_key, turn))
            try:
                response = await call_next(event, context)
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(StatusCode.ERROR, str(exc))
                raise
            finally:
                otel_context.detach(token)

            content = response.content
            span.set_attribute(ATTR_RESPONSE_HAS_CONTENT, bool(content))
            # Only the selected final tool supplies an answer outside a chat span.
            # response_force also covers client handoffs and incomplete model replies.
            if self._capture_content and content and response.final_tool_call_id is not None:
                text, _ = _truncate_tool_text(content, self._max_tool_result_chars)
                if text:
                    span.set_attribute(ATTR_RESPONSE_TEXT, text)
            return response

    async def record_usage_span(self, event: UsageEvent) -> None:
        """Record one accounting event as its own span.

        Parented at the turn rather than at the ambient context: this runs in a
        stream callback that may fire after the turn span closed, where the
        ambient context would start a *new trace* and a backend grouping by
        trace id would lose the spend. Not made current either — rebinding the
        ambient context inside a callback would reparent whatever runs next.
        """
        span = self._tracer.start_span(
            f"record_usage {event.kind}",
            kind=SpanKind.INTERNAL,
            context=self._turn_context,
        )
        try:
            for k, v in self._span_attributes.items():
                span.set_attribute(k, v)
            span.set_attribute(ATTR_SPAN_TYPE, SPAN_TYPE_USAGE)
            span.set_attribute("ag2.usage.event_id", event.event_id)
            span.set_attribute(ATTR_USAGE_KIND, event.kind)
            if event.label:
                span.set_attribute(ATTR_USAGE_LABEL, event.label)
            if event.model:
                span.set_attribute("gen_ai.response.model", event.model)
            if event.provider:
                span.set_attribute("gen_ai.provider.name", event.provider)

            usage = event.usage
            if usage.prompt_tokens:
                span.set_attribute("gen_ai.usage.input_tokens", int(usage.prompt_tokens))
            if usage.completion_tokens:
                span.set_attribute("gen_ai.usage.output_tokens", int(usage.completion_tokens))
            if usage.cache_creation_input_tokens:
                span.set_attribute("gen_ai.usage.cache_creation_input_tokens", int(usage.cache_creation_input_tokens))
            if usage.cache_creation_extended_input_tokens is not None:
                span.set_attribute(
                    "gen_ai.usage.cache_creation_extended_input_tokens", int(usage.cache_creation_extended_input_tokens)
                )
            if usage.cache_read_input_tokens:
                span.set_attribute("gen_ai.usage.cache_read_input_tokens", int(usage.cache_read_input_tokens))
            if usage.thinking_tokens:
                span.set_attribute("gen_ai.usage.thinking_tokens", int(usage.thinking_tokens))
            if usage.total_tokens:
                span.set_attribute(ATTR_USAGE_TOTAL, int(usage.total_tokens))
        finally:
            span.end()

    def _operation_attributes(self, span: trace.Span, kind: str) -> None:
        for k, v in self._span_attributes.items():
            span.set_attribute(k, v)
        span.set_attribute(ATTR_SPAN_TYPE, kind)
        if not self._turn_path:
            # Conditional middleware can record operations without invoking on_turn.
            # Reuse a sibling exporter's turn, or identify this otherwise unrecorded
            # child turn by its first operation, not by the enclosing parent's span.
            active = otel_context.get_value("ag2.otel.turn")
            if isinstance(active, _TurnTelemetry):
                self._turn_path = active.path
                if active.context_id != id(self.context):
                    self._turn_path = (*active.path, trace.format_span_id(span.get_span_context().span_id))
        if len(self._turn_path) > 1:
            span.set_attribute(ATTR_AGENT_TURN_PATH, self._turn_path)

    async def on_llm_call(
        self,
        call_next: LLMCall,
        events: Sequence[BaseEvent],
        context: Context,
    ) -> ModelResponse:
        span_name = f"chat {self._model_name}" if self._model_name else "chat"

        with self._span(span_name, kind=SpanKind.CLIENT) as span:
            self._operation_attributes(span, SPAN_TYPE_LLM)
            span.set_attribute("gen_ai.operation.name", "chat")
            if self._provider_name:
                span.set_attribute("gen_ai.provider.name", self._provider_name)
            if self._model_name:
                span.set_attribute("gen_ai.request.model", self._model_name)

            if self._capture_content:
                # Recording a call must never be able to fail it.
                with contextlib.suppress(Exception):
                    input_messages = _build_input_messages(events, self._max_tool_result_chars)
                    span.set_attribute("gen_ai.input.messages", json.dumps(input_messages, default=_json_default))

            try:
                response = await call_next(events, context)
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(StatusCode.ERROR, str(exc))
                raise

            # Auto-detect provider/model from response, falling back to constructor params
            provider = response.provider or self._provider_name
            model = response.model or self._model_name

            if provider and not self._provider_name:
                span.set_attribute("gen_ai.provider.name", provider)
            if model and not self._model_name:
                span.set_attribute("gen_ai.request.model", model)
                span.update_name(f"chat {model}")
            if model:
                span.set_attribute("gen_ai.response.model", model)
            if response.finish_reason:
                span.set_attribute("gen_ai.response.finish_reasons", [response.finish_reason])

            usage = response.usage
            if usage.prompt_tokens:
                span.set_attribute("gen_ai.usage.input_tokens", int(usage.prompt_tokens))
            if usage.completion_tokens:
                span.set_attribute("gen_ai.usage.output_tokens", int(usage.completion_tokens))
            if usage.cache_creation_input_tokens:
                span.set_attribute("gen_ai.usage.cache_creation_input_tokens", int(usage.cache_creation_input_tokens))
            if usage.cache_creation_extended_input_tokens is not None:
                span.set_attribute(
                    "gen_ai.usage.cache_creation_extended_input_tokens", int(usage.cache_creation_extended_input_tokens)
                )
            if usage.cache_read_input_tokens:
                span.set_attribute("gen_ai.usage.cache_read_input_tokens", int(usage.cache_read_input_tokens))
            if usage.thinking_tokens:
                span.set_attribute("gen_ai.usage.thinking_tokens", int(usage.thinking_tokens))

            # ``message`` is None on a tool-call-only reply, which still has the calls.
            if self._capture_content and (response.message or response.tool_calls):
                # Recording a reply must never be able to discard it.
                with contextlib.suppress(Exception):
                    span.set_attribute(
                        "gen_ai.output.messages", json.dumps([_response_message(response)], default=_json_default)
                    )

            return response

    async def on_tool_execution(
        self,
        call_next: ToolExecution,
        event: ToolCallEvent,
        context: Context,
    ) -> ToolResultType:
        with self._span(f"execute_tool {event.name}", kind=SpanKind.INTERNAL) as span:
            self._operation_attributes(span, SPAN_TYPE_TOOL)
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", event.name)
            span.set_attribute("gen_ai.tool.call.id", event.id)
            span.set_attribute("gen_ai.tool.type", "function")

            if self._capture_content:
                span.set_attribute("gen_ai.tool.call.arguments", event.arguments)

            try:
                result = await call_next(event, context)
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(StatusCode.ERROR, str(exc))
                raise

            if isinstance(result, ToolErrorEvent):
                span.record_exception(result.error)
                span.set_status(StatusCode.ERROR, str(result.error))
            elif isinstance(result, ToolResultEvent):
                if outcome := _DelegationOutcome.from_metadata(result.result.metadata):
                    span.set_attributes(outcome.as_metadata())
                if self._capture_content and result.result.parts:
                    rendered, truncated = _serialize_tool_result(result.result, self._max_tool_result_chars)
                    span.set_attribute("gen_ai.tool.call.result", rendered)
                    if truncated:
                        span.set_attribute(ATTR_TOOL_RESULT_TRUNCATED, True)

            return result

    async def on_human_input(
        self,
        call_next: HumanInputHook,
        event: HumanInputRequest,
        context: Context,
    ) -> HumanMessage:
        with self._span(f"await_human_input {self._agent_name}", kind=SpanKind.INTERNAL) as span:
            self._operation_attributes(span, SPAN_TYPE_HUMAN_INPUT)
            span.set_attribute("gen_ai.operation.name", "await_human_input")
            span.set_attribute("gen_ai.agent.name", self._agent_name)

            if self._capture_content:
                span.set_attribute(ATTR_HUMAN_INPUT_PROMPT, event.content)

            try:
                response = await call_next(event, context)
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(StatusCode.ERROR, str(exc))
                raise

            if self._capture_content:
                span.set_attribute(ATTR_HUMAN_INPUT_RESPONSE, response.content)

            return response
