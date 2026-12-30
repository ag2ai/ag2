# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from openai import APIError

from ag2 import Agent, Context, tool
from ag2.events import ModelMessage, ModelResponse, Usage, UsageEvent

from ._helpers import ask_client, config, message, response, streaming_config, text_delta


@tool(description="Record execution")
def record(value: str) -> str:
    raise AssertionError("An incomplete response must not execute tools")


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
class TestTerminalStatus:
    async def test_incomplete_keeps_partial_text_and_usage(self, context: Context, streaming: bool) -> None:
        truncated = response(
            message("partial"), status="incomplete", incomplete_details={"reason": "max_output_tokens"}
        )
        model = (
            streaming_config([
                text_delta("partial"),
                {"type": "response.incomplete", "sequence_number": 2, "response": truncated},
            ])
            if streaming
            else config(truncated)
        )
        result = await ask_client(model.create(), context)
        assert (result.finish_reason, result.response_id, result.model, result.provider) == (
            "incomplete",
            "resp_1",
            "gpt-5",
            "openai",
        )
        assert result == ModelResponse(
            ModelMessage("partial"),
            response_force=True,
            usage=Usage(
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                thinking_tokens=0,
            ),
        )

    @pytest.mark.parametrize("reported", [False, True])
    async def test_failed_response_raises_and_records_usage(
        self, context: Context, streaming: bool, reported: bool
    ) -> None:
        failed = response(status="failed", error={"code": "server_error", "message": "boom"})
        if not reported:
            failed.pop("usage")
        model = (
            streaming_config([{"type": "response.failed", "sequence_number": 1, "response": failed}])
            if streaming
            else config(failed)
        )
        with pytest.raises(APIError, match="boom") as caught:
            await ask_client(model.create(), context)
        error = caught.value
        assert (error.code, error.request.method, error.request.url.path) == ("server_error", "POST", "/v1/responses")
        history = list(await context.stream.history.get_events())
        if not reported:
            assert history == []
            return
        [event] = history
        assert isinstance(event, UsageEvent)
        assert (event.provider, event.model, event.finish_reason) == ("openai", "gpt-5", "failed")
        assert event.usage == Usage(
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            thinking_tokens=0,
        )

    async def test_failed_response_does_not_become_an_agent_reply(self, streaming: bool) -> None:
        failed = response(status="failed", error={"code": "server_error", "message": "boom"})
        model = (
            streaming_config([{"type": "response.failed", "sequence_number": 1, "response": failed}])
            if streaming
            else config(failed)
        )
        with pytest.raises(APIError, match="boom"):
            await Agent("agent", config=model).ask("go")

    async def test_incomplete_response_does_not_execute_tools(self, streaming: bool) -> None:
        call = {
            "id": "fc_1",
            "type": "function_call",
            "call_id": "call_1",
            "name": "record",
            "arguments": '{"value":"hi"}',
            "status": "completed",
        }
        incomplete = response(
            message("partial"), call, status="incomplete", incomplete_details={"reason": "max_output_tokens"}
        )
        events = [
            text_delta("partial"),
            {"type": "response.output_item.done", "sequence_number": 2, "output_index": 1, "item": call},
            {"type": "response.incomplete", "sequence_number": 3, "response": incomplete},
        ]
        model = streaming_config(events) if streaming else config(incomplete)
        reply = await Agent("agent", config=model, tools=[record]).ask("go")
        result = reply.response
        assert (result.finish_reason, reply.body) == ("incomplete", "partial")
        assert result.response_force


@pytest.mark.asyncio
async def test_flat_stream_error_preserves_code_message_and_parameter(context: Context) -> None:
    error = {"code": "server_error", "message": "boom", "param": "input"}
    model = streaming_config([{"type": "error", "sequence_number": 1, **error}])
    with pytest.raises(APIError, match="boom") as caught:
        await ask_client(model.create(), context)
    exc = caught.value
    assert exc.body == error
    assert list(await context.stream.history.get_events()) == []
