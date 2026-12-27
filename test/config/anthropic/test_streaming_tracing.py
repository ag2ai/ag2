# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Literal

import httpx2
import pytest
from anthropic.types import Message, TextBlock, Usage
from dirty_equals import IsPartialDict

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ag2 import Context
from ag2.config.anthropic import AnthropicConfig
from test.config.anthropic._helpers import call_with_mocked_response, stream_response


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["content", "metadata_only"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_messages_honor_sdk_trace_content_mode(
    context: Context, mode: Literal["content", "metadata_only"], streaming: bool
) -> None:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    message = Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[TextBlock(type="text", text="Streamed answer")],
        stop_reason="end_turn",
        usage=Usage(input_tokens=1, output_tokens=2),
    )
    reply = stream_response(message) if streaming else httpx2.Response(200, json=message.model_dump(mode="json"))
    try:
        await call_with_mocked_response(
            reply,
            context,
            streaming=streaming,
            open_telemetry={"tracer_provider": tracer_provider, "traces": {"content_mode": mode}},
        )
        [span] = exporter.get_finished_spans()
    finally:
        tracer_provider.shutdown()

    assert span.attributes is not None
    assert dict(span.attributes) == IsPartialDict({"gen_ai.usage.output_tokens": 2})
    output = span.attributes.get("gen_ai.output.messages")
    if mode == "content":
        assert isinstance(output, str)
        assert json.loads(output) == [{"role": "assistant", "parts": [{"type": "text", "content": "Streamed answer"}]}]
    else:
        assert output is None


def _list_files(request: httpx2.Request) -> httpx2.Response:
    assert (request.method, request.url.path) == ("GET", "/v1/files")
    return httpx2.Response(200, json={"data": [], "next_page": None})


@pytest.mark.asyncio
async def test_files_emit_sdk_spans_to_the_configured_provider() -> None:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    transport = httpx2.MockTransport(_list_files)
    try:
        async with httpx2.AsyncClient(transport=transport) as http_client:
            config = AnthropicConfig(
                model="claude-sonnet-5",
                api_key="test",
                http_client=http_client,
                open_telemetry={"tracer_provider": tracer_provider},
            )
            assert await config.create_files_client().list() == []
        [span] = exporter.get_finished_spans()
    finally:
        tracer_provider.shutdown()
    assert span.name == "anthropic.files.list"
