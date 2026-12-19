# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from typing import Any

import pytest
from dirty_equals import IsPartialDict
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS, CallToolResult, ErrorData, TextContent

from ag2.mcp import MCPFunctionTool, MCPServer
from ag2.mcp.middleware import CallNextTool, ToolCall, ToolCallResult
from ag2.mcp.testing import connect, connect_modern
from ag2.mcp.tools import ToolContext

from ._helpers import greeter, text_of

_ECHO_SCHEMA = {"type": "object", "properties": {"x": {"type": "string"}}}


class _Echo:
    """A tool that records each run, so a test can tell whether it ran at all."""

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []

    async def __call__(self, args: dict[str, Any], _ctx: ToolContext) -> TextContent:
        self.runs.append(args)
        return TextContent(type="text", text=f"got {args.get('x')}")

    def tool(self) -> MCPFunctionTool:
        return MCPFunctionTool("echo", "Echo x", self, _ECHO_SCHEMA)


class _Recorder:
    """A middleware that logs what it saw on the way in and the way out."""

    def __init__(self, label: str, log: list[str]) -> None:
        self.label = label
        self.log = log
        self.calls: list[ToolCall] = []

    async def __call__(self, call: ToolCall, call_next: CallNextTool) -> ToolCallResult:
        self.calls.append(call)
        self.log.append(f"{self.label} before {call.name}")
        result = await call_next(call)
        self.log.append(f"{self.label} after {call.name}")
        return result


async def _refuse(call: ToolCall, call_next: CallNextTool) -> ToolCallResult:
    return CallToolResult(content=[TextContent(type="text", text="refused")], is_error=True)


async def _stamp(call: ToolCall, call_next: CallNextTool) -> ToolCallResult:
    result = await call_next(call)
    assert isinstance(result, CallToolResult)
    return result.model_copy(update={"meta": {"example.com/stamp": "yes"}})


async def _rewrite(call: ToolCall, call_next: CallNextTool) -> ToolCallResult:
    return await call_next(replace(call, arguments={"x": "rewritten"}))


async def _explode(call: ToolCall, call_next: CallNextTool) -> ToolCallResult:
    raise RuntimeError("middleware broke")


async def _protocol_refusal(call: ToolCall, call_next: CallNextTool) -> ToolCallResult:
    raise MCPError.from_error_data(ErrorData(code=INVALID_PARAMS, message="not allowed"))


@pytest.mark.asyncio
class TestToolCallMiddleware:
    async def test_a_server_without_middleware_dispatches_as_before(self) -> None:
        echo = _Echo()
        server = MCPServer(greeter(), tools=[echo.tool()])

        async with connect(server) as session:
            result = await session.call_tool("echo", {"x": "42"})

        assert result.is_error is False
        assert result.content == [TextContent(type="text", text="got 42")]
        assert result.meta is None

    async def test_middleware_runs_in_list_order_around_the_tool(self) -> None:
        log: list[str] = []
        echo = _Echo()
        server = MCPServer(
            greeter(), tools=[echo.tool()], middleware=[_Recorder("outer", log), _Recorder("inner", log)]
        )

        async with connect(server) as session:
            result = await session.call_tool("echo", {"x": "1"})

        assert text_of(result) == "got 1"
        assert log == ["outer before echo", "inner before echo", "inner after echo", "outer after echo"]

    async def test_the_agent_s_own_tool_passes_through_it_too(self) -> None:
        log: list[str] = []
        server = MCPServer(greeter("hello"), middleware=[_Recorder("mw", log)])

        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "hi"})

        assert text_of(result) == "hello"
        assert log == ["mw before ask", "mw after ask"]

    async def test_middleware_sees_the_name_arguments_and_meta(self) -> None:
        recorder = _Recorder("mw", [])
        server = MCPServer(greeter(), tools=[_Echo().tool()], middleware=[recorder])

        async with connect(server) as session:
            await session.call_tool("echo", {"x": "1"}, meta={"example.com/token": "abc"})

        [call] = recorder.calls
        assert (call.name, call.arguments) == ("echo", {"x": "1"})
        assert call.meta == IsPartialDict({"example.com/token": "abc"})
        assert call.request_context is not None

    async def test_meta_is_empty_when_the_request_has_none(self) -> None:
        recorder = _Recorder("mw", [])
        server = MCPServer(greeter(), tools=[_Echo().tool()], middleware=[recorder])

        async with connect(server) as session:
            await session.call_tool("echo", {"x": "1"})

        assert "example.com/token" not in recorder.calls[0].meta

    async def test_a_middleware_that_returns_early_stops_the_tool_running(self) -> None:
        echo = _Echo()
        server = MCPServer(greeter(), tools=[echo.tool()], middleware=[_refuse])

        async with connect(server) as session:
            result = await session.call_tool("echo", {"x": "1"})

        assert result.is_error is True
        assert text_of(result) == "refused"
        assert echo.runs == []

    async def test_a_middleware_can_change_the_result(self) -> None:
        server = MCPServer(greeter(), tools=[_Echo().tool()], middleware=[_stamp])

        async with connect(server) as session:
            result = await session.call_tool("echo", {"x": "1"})

        assert text_of(result) == "got 1"
        assert result.meta == {"example.com/stamp": "yes"}

    async def test_call_next_dispatches_the_call_it_is_given(self) -> None:
        echo = _Echo()
        server = MCPServer(greeter(), tools=[echo.tool()], middleware=[_rewrite])

        async with connect(server) as session:
            result = await session.call_tool("echo", {"x": "original"})

        assert text_of(result) == "got rewritten"
        assert echo.runs == [{"x": "rewritten"}]

    async def test_input_validation_runs_inside_the_chain(self) -> None:
        log: list[str] = []
        echo = _Echo()
        server = MCPServer(greeter(), tools=[echo.tool()], middleware=[_Recorder("mw", log)])

        async with connect(server) as session:
            result = await session.call_tool("echo", {"x": 5})

        assert result.is_error is True
        assert echo.runs == []
        assert log == ["mw before echo", "mw after echo"]

    async def test_a_raising_middleware_becomes_a_tool_error(self) -> None:
        echo = _Echo()
        server = MCPServer(greeter(), tools=[echo.tool()], middleware=[_explode])

        async with connect(server) as session:
            result = await session.call_tool("echo", {"x": "1"})

        assert result.is_error is True
        assert text_of(result) == "middleware broke"
        assert echo.runs == []

    async def test_an_mcp_error_from_middleware_stays_a_protocol_error(self) -> None:
        server = MCPServer(greeter(), tools=[_Echo().tool()], middleware=[_protocol_refusal])

        async with connect(server) as session:
            with pytest.raises(MCPError, match="not allowed"):
                await session.call_tool("echo", {"x": "1"})

    async def test_discovery_does_not_pass_through_middleware(self) -> None:
        log: list[str] = []
        server = MCPServer(greeter(), tools=[_Echo().tool()], middleware=[_Recorder("mw", log)])

        async with connect(server) as session:
            tools = await session.list_tools()

        assert [t.name for t in tools.tools] == ["ask", "echo"]
        assert log == []

    async def test_it_runs_for_a_modern_era_client(self) -> None:
        recorder = _Recorder("mw", [])
        server = MCPServer(greeter(), tools=[_Echo().tool()], middleware=[recorder, _stamp])

        async with connect_modern(server) as session:
            result = await session.call_tool("echo", {"x": "1"}, meta={"example.com/token": "abc"})

        assert isinstance(result, CallToolResult)
        assert text_of(result) == "got 1"
        # The SDK adds its own serverInfo entry to every modern-era result.
        assert result.meta == IsPartialDict({"example.com/stamp": "yes"})
        assert recorder.calls[0].meta == IsPartialDict({"example.com/token": "abc"})
