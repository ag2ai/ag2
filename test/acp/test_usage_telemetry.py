# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from acp import schema

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ag2 import Agent
from ag2.acp.testing import ACPTurn, fake_acp_config
from ag2.eval import readable_spans_to_trace
from ag2.events import Usage
from ag2.middleware import TelemetryMiddleware
from ag2.usage import UsageReport


@pytest.mark.asyncio
async def test_usage_replays_each_reported_model_once_with_its_own_counts() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    cfg = fake_acp_config(
        ACPTurn(
            updates=[
                schema.SessionUpdateTokenUsage(
                    model="primary", usage=schema.Usage(input_tokens=8, output_tokens=0, total_tokens=8)
                ),
                schema.SessionUpdateTokenUsage(model="helper", usage=schema.Usage(total_tokens=3)),
                schema.SessionUpdateTokenUsage(model="idle", usage=schema.Usage(total_tokens=0)),
                schema.AgentMessageChunk(content=schema.TextContentBlock(type="text", text="done")),
            ]
        ),
        model="requested",
    )
    try:
        agent = Agent("acp", config=cfg, middleware=[TelemetryMiddleware(tracer_provider=provider)])
        reply = await agent.ask("test")
        trace = readable_spans_to_trace(exporter.get_finished_spans())
    finally:
        await cfg.aclose()
        provider.shutdown()

    report = UsageReport.from_events(trace.events)
    assert report == await reply.usage()
    assert report.total == Usage(total_tokens=11)
    assert report.by_model == {
        "primary": Usage(prompt_tokens=8, completion_tokens=0, total_tokens=8),
        "helper": Usage(total_tokens=3),
        "idle": Usage(total_tokens=0),
    }
