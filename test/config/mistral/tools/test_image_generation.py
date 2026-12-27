# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx2
import pytest
from dirty_equals import IsPartialDict
from mistralai.client.models import (
    ChatCompletionChoice,
    CompletionResponseStreamChoice,
    DeltaMessage,
    FunctionCall,
    ToolCall,
)
from mistralai.client.models import ImageGenerationTool as MistralImageGenerationTool

from ag2 import Context, ToolResult, tool
from ag2.config import MistralConfig
from ag2.config.mistral.mappers import server_tool_name, server_tool_result, tool_to_api
from ag2.events import (
    BinaryResult,
    BinaryType,
    BuiltinToolCallEvent,
    BuiltinToolResultEvent,
    ModelMessage,
    ModelMessageChunk,
    ToolCallEvent,
    ToolCallsEvent,
    UrlInput,
)
from ag2.tools import ImageGenerationTool
from test.config._helpers import search_docs
from test.config.mistral._helpers import Exchange, complete, completion, stream


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool",
    [ImageGenerationTool(), ImageGenerationTool(size="1024x1024", quality="high", output_format="png")],
    ids=["defaults", "ignores-unsupported-options"],
)
async def test_image_generation_has_no_parameters(context: Context, tool: ImageGenerationTool) -> None:
    [schema] = await tool.schemas(context)

    assert tool_to_api(schema) == MistralImageGenerationTool()


@pytest.mark.parametrize(("name", "expected"), [("generate_image", "image_generation"), ("other", "other")])
def test_server_tool_name(name: str, expected: str) -> None:
    assert server_tool_name(name) == expected


@pytest.mark.parametrize("text", ["something went wrong", '{"status":"pending"}', '{"url":42}'])
def test_result_without_image_is_plain_text(text: str) -> None:
    assert server_tool_result(text) == ToolResult(text)


def _image_response(streaming: bool, result: str, *, pending: bool = False) -> httpx2.Response:
    calls = [ToolCall(id="gen_1", function=FunctionCall(name="generate_image", arguments='{"prompt":"a red circle"}'))]
    if pending:
        calls.append(ToolCall(id="tc_1", index=1, function=FunctionCall(name="search_docs", arguments='{"query":"x"}')))
    turns = [
        DeltaMessage(content="", tool_calls=calls),
        DeltaMessage(content=result, tool_call_id="gen_1"),
        DeltaMessage(content="Here it is."),
    ]
    if streaming:
        return stream(
            CompletionResponseStreamChoice(index=0, delta=turns[0], finish_reason=None),
            CompletionResponseStreamChoice(index=0, delta=turns[1], finish_reason=None),
            CompletionResponseStreamChoice(index=0, delta=turns[2], finish_reason="tool_calls" if pending else "stop"),
        )
    return completion(ChatCompletionChoice(index=0, messages=turns, finish_reason="tool_calls" if pending else "stop"))


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
class TestServerExecutedTools:
    @pytest.mark.parametrize(
        ("status", "content_type", "media_type", "filename"),
        [
            (200, "image/jpeg; charset=binary", "image/jpeg", "generated.jpg"),
            (200, "application/octet-stream", "image/png", "generated.png"),
            (403, "text/plain", None, None),
            (None, "", None, None),
        ],
        ids=["declared-type", "url-suffix", "expired-url", "connection-error"],
    )
    async def test_generated_image(
        self,
        context: Context,
        mistral_config: MistralConfig,
        exchange: Exchange,
        streaming: bool,
        status: int | None,
        content_type: str,
        media_type: str | None,
        filename: str | None,
    ) -> None:
        url = "https://images.test/generated.png?expires=123"
        exchange.responses.extend([
            _image_response(streaming, json.dumps({"url": url})),
            httpx2.ConnectError("image host unreachable")
            if status is None
            else httpx2.Response(status, content=b"image bytes", headers={"content-type": content_type}),
        ])
        tools = await ImageGenerationTool().schemas(context)

        response, events = await complete(mistral_config.copy(streaming=streaming), context, tools=tools)

        [chat, download] = exchange.requests
        assert json.loads(chat.content) == IsPartialDict({"tools": [{"type": "image_generation"}], "stream": streaming})
        assert (download.method, str(download.url)) == ("GET", url)
        assert response.message == ModelMessage("Here it is.")
        assert response.finish_reason == "stop"
        assert response.tool_calls == ToolCallsEvent([])
        if filename:
            [image] = response.files
            assert image == BinaryResult(
                b"image bytes", metadata={"media_type": media_type, "url": url, "filename": filename}
            )
            assert image.name == filename
        else:
            assert response.files == []
        assert events == [
            ModelMessageChunk("Here it is.") if streaming else ModelMessage("Here it is."),
            BuiltinToolCallEvent(id="gen_1", name="image_generation", arguments='{"prompt":"a red circle"}'),
            BuiltinToolResultEvent(
                parent_id="gen_1", name="image_generation", result=ToolResult(UrlInput(url, kind=BinaryType.IMAGE))
            ),
            *([ModelMessage("Here it is.")] if streaming else []),
        ]

    async def test_only_calls_without_results_are_dispatched(
        self, context: Context, mistral_config: MistralConfig, exchange: Exchange, streaming: bool
    ) -> None:
        exchange.responses.append(_image_response(streaming, "generation failed", pending=True))
        tools = [*await ImageGenerationTool().schemas(context), *await tool(search_docs).schemas(context)]

        response, events = await complete(mistral_config.copy(streaming=streaming), context, tools=tools)

        assert response.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="tc_1", name="search_docs", arguments='{"query":"x"}')
        ])
        assert response.finish_reason == "tool_calls"
        assert response.message == ModelMessage("Here it is.")
        assert response.files == []
        assert (
            BuiltinToolResultEvent(parent_id="gen_1", name="image_generation", result=ToolResult("generation failed"))
            in events
        )
        assert len(exchange.requests) == 1
