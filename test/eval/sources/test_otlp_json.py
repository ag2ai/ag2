# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Read OTLP-JSON through the public Tempo trace source.

The fixture mirrors the real shape returned by Tempo's ``GET /api/traces/{id}``:
``batches`` of ``scopeSpans``, attributes as ``{"key","value":{"<type>Value"}}``,
nanosecond times as strings, int attrs as strings, numeric/string status codes.
"""

import httpx
import pytest
from dirty_equals import HasAttributes, IsPartialDict

from ag2.eval import DEFAULT_CONVENTIONS, TempoTraceSource, TraceRef
from ag2.eval.sources import SpanData
from ag2.events import ModelResponse, ToolCallEvent, ToolErrorEvent


class RecordingConvention:
    """Observe normalized spans before the default conventions process them."""

    def __init__(self) -> None:
        self.spans: list[SpanData] = []

    def to_events(self, span: SpanData) -> None:
        self.spans.append(span)


def _exception_event(message: str) -> dict[str, object]:
    return {
        "name": "exception",
        "attributes": [{"key": "exception.message", "value": {"stringValue": message}}],
    }


def _otlp_response(request: httpx.Request) -> httpx.Response:
    root_failed = request.url.path == "/api/traces/failed"
    return httpx.Response(
        200,
        json={
            "batches": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "name": "invoke_agent weather",
                                    "spanId": "AAAA",
                                    "startTimeUnixNano": "0",
                                    "endTimeUnixNano": "500000000",
                                    "attributes": [{"key": "ag2.span.type", "value": {"stringValue": "agent"}}],
                                    "status": {"code": 2} if root_failed else {},
                                    "events": [_exception_event("agent failed")] if root_failed else [],
                                }
                            ]
                        }
                    ]
                },
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "name": "chat mock",
                                    "spanId": "BBBB",
                                    "parentSpanId": "AAAA",
                                    "startTimeUnixNano": "100000000",
                                    "endTimeUnixNano": "150000000",
                                    "attributes": [
                                        {"key": "ag2.span.type", "value": {"stringValue": "llm"}},
                                        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "12"}},
                                        {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "7"}},
                                        {
                                            "key": "gen_ai.output.messages",
                                            "value": {
                                                "stringValue": '[{"content": "Sunny in Paris.", "role": "assistant"}]'
                                            },
                                        },
                                    ],
                                    "status": {"code": "STATUS_CODE_OK"},
                                },
                                {
                                    "name": "execute_tool book",
                                    "spanId": "CCCC",
                                    "parentSpanId": "AAAA",
                                    "startTimeUnixNano": "200000000",
                                    "endTimeUnixNano": "220000000",
                                    "attributes": [
                                        {"key": "ag2.span.type", "value": {"stringValue": "tool"}},
                                        {"key": "gen_ai.tool.name", "value": {"stringValue": "book"}},
                                        {"key": "gen_ai.tool.call.id", "value": {"stringValue": "c1"}},
                                        {"key": "gen_ai.tool.call.arguments", "value": {"stringValue": "{}"}},
                                    ],
                                    "status": {"code": 2},
                                    "events": [_exception_event("boom")],
                                },
                            ]
                        }
                    ]
                },
            ]
        },
    )


@pytest.mark.asyncio
async def test_parses_attributes_status_and_events_across_batches() -> None:
    recorder = RecordingConvention()
    async with httpx.AsyncClient(transport=httpx.MockTransport(_otlp_response)) as client:
        source = TempoTraceSource("http://tempo", client=client, conventions=[recorder, *DEFAULT_CONVENTIONS])
        await source.load(TraceRef("weather"))

    assert recorder.spans == [
        HasAttributes(parent_id=None, attributes={"ag2.span.type": "agent"}),
        HasAttributes(attributes=IsPartialDict({"ag2.span.type": "llm", "gen_ai.usage.input_tokens": 12})),
        HasAttributes(
            attributes=IsPartialDict({"ag2.span.type": "tool"}),
            status="ERROR",
            events=(HasAttributes(name="exception", attributes={"exception.message": "boom"}),),
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("trace_id", ["weather", "failed"])
async def test_reconstructs_trace_via_adapter(trace_id: str) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(_otlp_response)) as client:
        source = TempoTraceSource("http://tempo", client=client)
        trace = await source.load(TraceRef(trace_id))

    assert trace.tokens.input == 12
    assert trace.tokens.output == 7
    assert [r.content for r in trace.events_of(ModelResponse)] == ["Sunny in Paris."]
    assert [c.name for c in trace.events_of(ToolCallEvent)] == ["book"]
    [error] = trace.events_of(ToolErrorEvent)
    assert "boom" in str(error.error)
    assert trace.duration_ms == 500
    if trace_id == "failed":
        assert trace.exception is not None
        assert "agent failed" in str(trace.exception)
    else:
        assert trace.exception is None
