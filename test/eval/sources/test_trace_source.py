# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for TraceSource backends (``ag2.eval.sources.trace_source``)."""

import pytest

from ag2.eval import DirectoryTraceSource, InMemoryTraceSource, Trace, TraceRef
from ag2.eval.sources import SpanData
from ag2.eval.sources.trace_source import save_trace
from ag2.events import ToolCallEvent, ToolResultEvent

_MS = 1_000_000


@pytest.mark.asyncio()
async def test_in_memory_source_lists_and_loads() -> None:
    t1 = Trace(events=[], exception=None, duration_ms=5)
    t2 = Trace(events=[], exception=None, duration_ms=7)
    source = InMemoryTraceSource([(TraceRef("a", task_id="task-a"), t1), (TraceRef("b"), t2)])

    refs = [ref async for ref in source.list()]

    assert refs == [TraceRef("a", task_id="task-a"), TraceRef("b")]
    assert [(await source.load(ref)).duration_ms for ref in refs] == [5, 7]


@pytest.mark.asyncio()
async def test_directory_source_round_trip(tmp_path) -> None:
    spans = [
        SpanData("invoke_agent x", "root", None, 0, 300 * _MS, {"ag2.span.type": "agent"}),
        SpanData(
            "execute_tool get_weather",
            "tool-1",
            "root",
            10 * _MS,
            30 * _MS,
            {
                "ag2.span.type": "tool",
                "gen_ai.tool.name": "get_weather",
                "gen_ai.tool.call.id": "c1",
                "gen_ai.tool.call.arguments": '{"city": "NYC"}',
                "gen_ai.tool.call.result": "sunny",
            },
        ),
    ]
    save_trace(tmp_path, "trace-1", spans, task_id="task-1", metadata={"k": "v"})

    source = DirectoryTraceSource(tmp_path)
    [ref] = [ref async for ref in source.list()]

    assert ref == TraceRef(trace_id="trace-1", task_id="task-1", metadata={"k": "v"})

    trace = await source.load(ref)
    assert [(c.name, c.arguments) for c in trace.events_of(ToolCallEvent)] == [("get_weather", '{"city": "NYC"}')]
    assert len(trace.events_of(ToolResultEvent)) == 1
    assert trace.duration_ms == 300


@pytest.mark.asyncio()
async def test_directory_source_reads_trace_saved_with_a_bom(tmp_path) -> None:
    spans = [SpanData("invoke_agent x", "root", None, 0, 300 * _MS, {"ag2.span.type": "agent"})]
    save_trace(tmp_path, "trace-1", spans, task_id="task-1")
    file = tmp_path / "trace-1.json"
    file.write_bytes(b"\xef\xbb\xbf" + file.read_bytes())

    source = DirectoryTraceSource(tmp_path)
    [ref] = [ref async for ref in source.list()]

    assert ref == TraceRef(trace_id="trace-1", task_id="task-1", metadata={})
    assert (await source.load(ref)).duration_ms == 300
