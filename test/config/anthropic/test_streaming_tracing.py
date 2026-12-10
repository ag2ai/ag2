# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Literal

import pytest
from anthropic.types import Message, TextBlock, Usage

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ag2 import Context
from test.config.anthropic._helpers import call_with_mocked_response, stream_response


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["content", "metadata_only"])
async def test_stream_honors_sdk_trace_content_mode(
    context: Context, mode: Literal["content", "metadata_only"]
) -> None:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reply = stream_response(
        Message(
            id="msg_1",
            type="message",
            role="assistant",
            model="claude-sonnet-5",
            content=[TextBlock(type="text", text="Streamed answer")],
            stop_reason="end_turn",
            usage=Usage(input_tokens=1, output_tokens=2),
        )
    )
    try:
        await call_with_mocked_response(
            reply,
            context,
            streaming=True,
            open_telemetry={"tracer_provider": tracer_provider, "traces": {"content_mode": mode}},
        )
        [span] = exporter.get_finished_spans()
    finally:
        tracer_provider.shutdown()

    assert span.attributes is not None
    assert span.attributes["gen_ai.usage.output_tokens"] == 2
    output = span.attributes.get("gen_ai.output.messages")
    if mode == "content":
        assert isinstance(output, str)
        assert json.loads(output) == [{"role": "assistant", "parts": [{"type": "text", "content": "Streamed answer"}]}]
    else:
        assert output is None
