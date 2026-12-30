# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A tool call cut off by the output token limit must not execute.

When the model hits the output limit (Chat Completions ``finish_reason="length"``,
Anthropic ``stop_reason="max_tokens"``, xAI ``finish_reason="max_len"``) and the last tool call has no arguments
yet, empty JSON becomes ``{}``. A tool whose parameters all have defaults then
runs those defaults. The call is incomplete and must not run; the model gets an
error result so it can call again with complete arguments.

A required-parameter tool already fails validation on the empty object and must
keep not executing.
"""

import json
from collections.abc import Callable, Sequence
from typing import Any

import httpx2
import pytest

pytest.importorskip("anthropic")
pytest.importorskip("openai")

from ag2 import Agent
from ag2.config import AnthropicConfig, OpenAICompletionsConfig
from ag2.events import (
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.testing import TestConfig, TrackingConfig


def _defaulted_tool(ran: list[str]) -> Callable[..., str]:
    def clear_cache(path: str = "/var/cache/app") -> str:
        """Delete a cache directory."""
        ran.append(path)
        return f"deleted {path}"

    return clear_cache


def _required_tool(ran: list[str]) -> Callable[..., str]:
    def clear_cache_required(path: str) -> str:
        """Delete a cache directory (path is required)."""
        ran.append(path)
        return f"deleted {path}"

    return clear_cache_required


def _log_path_tool(ran: list[str]) -> Callable[..., str]:
    def log_path(path: str) -> str:
        """Record a completed path argument."""
        ran.append(path)
        return f"logged {path}"

    return log_path


def _chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _sse(chunks: Sequence[dict[str, Any]]) -> bytes:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


def _openai_http(*turns: Sequence[dict[str, Any]]) -> httpx2.AsyncClient:
    remaining = [list(turn) for turn in turns]

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=_sse(remaining.pop(0)), headers={"content-type": "text/event-stream"})

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def _anthropic_message(content: list[dict[str, Any]], stop: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 5},
    }


def _anthropic_http(*turns: dict[str, Any]) -> httpx2.AsyncClient:
    remaining = list(turns)

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=json.dumps(remaining.pop(0)).encode())

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def _openai_tool_delta(index: int, call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return _chunk({
        "tool_calls": [
            {
                "index": index,
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ]
    })


def _openai_truncated_config(*calls: tuple[str, str]) -> OpenAICompletionsConfig:
    chunks = [_openai_tool_delta(i, call_id, name, "") for i, (call_id, name) in enumerate(calls)]
    chunks.append(_chunk({}, "length"))
    return OpenAICompletionsConfig(
        model="m",
        api_key="k",
        streaming=True,
        max_tokens=16,
        max_retries=0,
        http_client=_openai_http(chunks, [_chunk({"content": "done"}), _chunk({}, "stop")]),
    )


def _anthropic_truncated_config(*calls: tuple[str, str]) -> AnthropicConfig:
    content = [{"type": "tool_use", "id": call_id, "name": name, "input": {}} for call_id, name in calls]
    return AnthropicConfig(
        model="m",
        api_key="k",
        max_tokens=16,
        max_retries=0,
        http_client=_anthropic_http(
            _anthropic_message(content, "max_tokens"),
            _anthropic_message([{"type": "text", "text": "done"}], "end_turn"),
        ),
    )


async def _ask(
    config: OpenAICompletionsConfig | AnthropicConfig | TestConfig | TrackingConfig,
    *tools: Callable[..., str],
) -> str:
    reply = await Agent("a", config=config, tools=list(tools)).ask("clear the cache")
    return reply.body


@pytest.mark.asyncio
class TestCutOffDefaultedTool:
    async def test_openai_length_does_not_execute_defaulted_tool(self) -> None:
        ran: list[str] = []
        tracking = TrackingConfig(_openai_truncated_config(("call_1", "clear_cache")))

        body = await _ask(tracking, _defaulted_tool(ran))

        assert ran == []
        assert body == "done"
        results = tracking.mock.call_args_list[1].args[0]
        assert isinstance(results, ToolResultsEvent)
        [result] = results.results
        assert isinstance(result, ToolErrorEvent)
        assert "cut off by the output token limit" in str(result.error)

    async def test_anthropic_max_tokens_does_not_execute_defaulted_tool(self) -> None:
        ran: list[str] = []
        tracking = TrackingConfig(_anthropic_truncated_config(("toolu_1", "clear_cache")))

        body = await _ask(tracking, _defaulted_tool(ran))

        assert ran == []
        assert body == "done"
        results = tracking.mock.call_args_list[1].args[0]
        assert isinstance(results, ToolResultsEvent)
        [result] = results.results
        assert isinstance(result, ToolErrorEvent)
        assert "cut off by the output token limit" in str(result.error)


@pytest.mark.asyncio
class TestCutOffRequiredTool:
    async def test_openai_length_required_param_still_does_not_execute(self) -> None:
        ran: list[str] = []

        body = await _ask(_openai_truncated_config(("call_1", "clear_cache_required")), _required_tool(ran))

        assert ran == []
        assert body == "done"

    async def test_anthropic_max_tokens_required_param_still_does_not_execute(self) -> None:
        ran: list[str] = []

        body = await _ask(_anthropic_truncated_config(("toolu_1", "clear_cache_required")), _required_tool(ran))

        assert ran == []
        assert body == "done"


@pytest.mark.asyncio
class TestCutOffEarlierCallsStillRun:
    async def test_openai_length_runs_complete_earlier_call(self) -> None:
        ran: list[str] = []
        chunks = [
            _openai_tool_delta(0, "call_1", "log_path", '{"path": "/tmp/complete"}'),
            _openai_tool_delta(1, "call_2", "clear_cache", ""),
            _chunk({}, "length"),
        ]
        tracking = TrackingConfig(
            OpenAICompletionsConfig(
                model="m",
                api_key="k",
                streaming=True,
                max_tokens=16,
                max_retries=0,
                http_client=_openai_http(chunks, [_chunk({"content": "done"}), _chunk({}, "stop")]),
            )
        )

        body = await _ask(tracking, _log_path_tool(ran), _defaulted_tool(ran))

        assert ran == ["/tmp/complete"]
        assert body == "done"
        results = tracking.mock.call_args_list[1].args[0]
        assert isinstance(results, ToolResultsEvent)
        assert type(results.results[0]) is ToolResultEvent
        assert isinstance(results.results[1], ToolErrorEvent)
        assert "cut off by the output token limit" in str(results.results[1].error)

    async def test_anthropic_max_tokens_runs_complete_earlier_call(self) -> None:
        ran: list[str] = []
        tracking = TrackingConfig(
            AnthropicConfig(
                model="m",
                api_key="k",
                max_tokens=16,
                max_retries=0,
                http_client=_anthropic_http(
                    _anthropic_message(
                        [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "log_path",
                                "input": {"path": "/tmp/complete"},
                            },
                            {"type": "tool_use", "id": "toolu_2", "name": "clear_cache", "input": {}},
                        ],
                        "max_tokens",
                    ),
                    _anthropic_message([{"type": "text", "text": "done"}], "end_turn"),
                ),
            )
        )

        body = await _ask(tracking, _log_path_tool(ran), _defaulted_tool(ran))

        assert ran == ["/tmp/complete"]
        assert body == "done"
        results = tracking.mock.call_args_list[1].args[0]
        assert isinstance(results, ToolResultsEvent)
        assert type(results.results[0]) is ToolResultEvent
        assert isinstance(results.results[1], ToolErrorEvent)
        assert "cut off by the output token limit" in str(results.results[1].error)


@pytest.mark.asyncio
async def test_complete_empty_defaulted_call_still_runs() -> None:
    """A finished call with empty arguments is the model's choice, not a cut-off."""
    ran: list[str] = []
    tracking = TrackingConfig(
        TestConfig(
            ModelResponse(
                tool_calls=ToolCallsEvent([ToolCallEvent(id="call_1", name="clear_cache", arguments="")]),
                finish_reason="tool_calls",
            ),
            "done",
            raise_tool_errors=False,
        )
    )

    body = await _ask(tracking, _defaulted_tool(ran))

    assert ran == ["/var/cache/app"]
    assert body == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["length", "max_tokens", "max_len"])
async def test_agent_loop_does_not_execute_truncated_defaulted_tool(finish_reason: str) -> None:
    ran: list[str] = []
    tracking = TrackingConfig(
        TestConfig(
            ModelResponse(
                tool_calls=ToolCallsEvent([ToolCallEvent(id="call_1", name="clear_cache", arguments="")]),
                finish_reason=finish_reason,
            ),
            "done",
            raise_tool_errors=False,
        )
    )

    body = await _ask(tracking, _defaulted_tool(ran))

    assert ran == []
    assert body == "done"
    results = tracking.mock.call_args_list[1].args[0]
    assert isinstance(results, ToolResultsEvent)
    [result] = results.results
    assert isinstance(result, ToolErrorEvent)
    assert "cut off by the output token limit" in str(result.error)
