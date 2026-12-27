# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping
from typing import Literal, get_args, get_origin

import pytest
from dirty_equals import IsPartialDict
from fast_depends.library.serializer import SerializerProto
from openai.types.responses import (
    ResponseCodeInterpreterToolCall,
    ResponseFileSearchToolCall,
    ResponseFunctionToolCall,
    ResponseFunctionWebSearch,
    ResponseReasoningItem,
)
from openai.types.responses.response_code_interpreter_tool_call import OutputImage, OutputLogs
from openai.types.responses.response_file_search_tool_call import Result as FileSearchResult
from openai.types.responses.response_function_web_search import (
    ActionFind,
    ActionOpenPage,
    ActionSearch,
    ActionSearchSource,
)
from openai.types.responses.response_output_item import ImageGenerationCall
from openai.types.responses.response_reasoning_item import Summary

from ag2 import Context
from ag2.config.openai.events import OpenAIReasoningEvent, OpenAIServerToolCallEvent, OpenAIServerToolResultEvent
from ag2.config.openai.mappers import events_to_responses_input
from ag2.events import (
    BaseEvent,
    BinaryInput,
    BinaryResult,
    BinaryType,
    Input,
    ModelMessage,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResult,
    UrlInput,
)
from ag2.policies import ConversationPolicy, SlidingWindowPolicy
from ag2.tools.builtin.code_execution import CODE_EXECUTION_TOOL_NAME
from ag2.tools.builtin.file_search import FILE_SEARCH_TOOL_NAME
from ag2.tools.builtin.image_generation import IMAGE_GENERATION_TOOL_NAME
from ag2.tools.builtin.web_search import WEB_SEARCH_TOOL_NAME

from ._helpers import ask_client, config, message, response, streaming_config, text_delta


async def _process(
    context: Context, *items: Mapping[str, object], streaming: bool, text: str | None = None
) -> tuple[ModelResponse, list[BaseEvent]]:
    output = [*items, message(text)] if text is not None else list(items)
    payload = response(*output)
    if streaming:
        events: list[dict[str, object]] = [
            {"type": "response.output_item.done", "sequence_number": i + 1, "output_index": i, "item": item}
            for i, item in enumerate(items)
        ]
        if text is not None:
            events.append({**text_delta(text, len(events) + 1), "output_index": len(items)})
        events.append({"type": "response.completed", "sequence_number": len(events) + 1, "response": payload})
        model = streaming_config(events)
    else:
        model = config(payload)
    result = await ask_client(model.create(), context)
    return result, list(await context.stream.history.get_events())


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_mixed_output_separates_hosted_calls_from_functions(context: Context, streaming: bool) -> None:
    web = ResponseFunctionWebSearch(
        id="ws_1", action=ActionSearch(type="search", query="bitcoin"), status="completed", type="web_search_call"
    )
    code = ResponseCodeInterpreterToolCall(
        id="ci_1", code="print(1)", status="completed", type="code_interpreter_call", outputs=None, container_id="c_1"
    )
    image = ImageGenerationCall(
        id="ig_1", status="completed", type="image_generation_call", result="YWJj", output_format="png"
    )
    user_tool = ResponseFunctionToolCall(
        id="id_1", call_id="call_1", name="multiply", arguments='{"a": 2, "b": 3}', type="function_call"
    )
    result, events = await _process(
        context,
        web.model_dump(),
        code.model_dump(),
        image.model_dump(),
        user_tool.model_dump(),
        streaming=streaming,
        text="Done.",
    )
    assert result.message == ModelMessage("Done.")
    assert result.tool_calls == ToolCallsEvent([
        ToolCallEvent(id="call_1", name="multiply", arguments='{"a": 2, "b": 3}')
    ])
    metadata = image.model_dump(exclude={"result", "status", "type"})
    assert result.files == [BinaryResult(b"abc", metadata=metadata)]
    assert events == [
        OpenAIServerToolCallEvent(
            id="ws_1", name=WEB_SEARCH_TOOL_NAME, arguments=web.action.model_dump_json(), item=web
        ),
        OpenAIServerToolResultEvent(
            parent_id="ws_1",
            name=WEB_SEARCH_TOOL_NAME,
            result=ToolResult(metadata={"action_type": "search", "status": "completed"}),
        ),
        OpenAIServerToolCallEvent(
            id="ci_1", name=CODE_EXECUTION_TOOL_NAME, arguments=json.dumps({"code": "print(1)"}), item=code
        ),
        OpenAIServerToolResultEvent(
            parent_id="ci_1",
            name=CODE_EXECUTION_TOOL_NAME,
            result=ToolResult(metadata={"container_id": "c_1", "status": "completed"}),
        ),
        OpenAIServerToolCallEvent(id="ig_1", name=IMAGE_GENERATION_TOOL_NAME, arguments="", item=image),
        OpenAIServerToolResultEvent(
            parent_id="ig_1",
            name=IMAGE_GENERATION_TOOL_NAME,
            result=ToolResult(BinaryInput(b"abc", media_type="image/png", kind=BinaryType.IMAGE), metadata=metadata),
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_image_without_a_result_never_emits_a_file_or_tool_call(context: Context, streaming: bool) -> None:
    image = ImageGenerationCall(id="ig_1", status="failed", type="image_generation_call", result=None)
    reply, events = await _process(context, image.model_dump(), streaming=streaming)
    assert reply.files == []
    assert not reply.tool_calls
    assert events == []


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
class TestReasoning:
    @pytest.mark.parametrize("summaries", [[], ["step one", "step two"]], ids=["encrypted-only", "multiple-summaries"])
    async def test_persists_each_summary_but_replays_item_once(
        self, context: Context, serializer: SerializerProto, streaming: bool, summaries: list[str]
    ) -> None:
        item = ResponseReasoningItem(
            id="rs_1",
            type="reasoning",
            encrypted_content="encrypted",
            summary=[Summary(type="summary_text", text=text) for text in summaries],
        )
        _, events = await _process(context, item.model_dump(), streaming=streaming)
        assert events == [OpenAIReasoningEvent(text, item=item) for text in summaries or [""]]
        assert events_to_responses_input(events, serializer) == [item.model_dump(exclude_none=True, mode="json")]

    @pytest.mark.parametrize("policy", [ConversationPolicy(), SlidingWindowPolicy(max_events=2)])
    async def test_policy_never_orphans_a_hosted_call(
        self,
        context: Context,
        serializer: SerializerProto,
        streaming: bool,
        policy: ConversationPolicy | SlidingWindowPolicy,
    ) -> None:
        # Trimming inside this group would send an orphan web_search_call, rejected on the next turn.
        reasoning = ResponseReasoningItem(
            id="rs_1", type="reasoning", summary=[Summary(type="summary_text", text="Looking up bitcoin price")]
        )
        web = ResponseFunctionWebSearch(
            id="ws_1", action=ActionSearch(type="search", query="bitcoin"), status="completed", type="web_search_call"
        )
        _, events = await _process(context, reasoning.model_dump(), web.model_dump(), streaming=streaming)
        expected = [item.model_dump(exclude_none=True, mode="json") for item in (reasoning, web)]
        assert events_to_responses_input(events, serializer) == expected
        _, filtered = await policy.apply([], events, context)
        assert events_to_responses_input(filtered, serializer) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (
            ActionSearch(
                type="search",
                query="bitcoin",
                queries=["bitcoin price", "btc usd"],
                sources=[
                    ActionSearchSource(type="url", url="https://a.example"),
                    ActionSearchSource(type="url", url="https://b.example"),
                ],
            ),
            ToolResult(
                UrlInput("https://a.example", kind=BinaryType.BINARY),
                UrlInput("https://b.example", kind=BinaryType.BINARY),
                metadata={"action_type": "search", "status": "completed", "queries": ["bitcoin price", "btc usd"]},
            ),
        ),
        (
            ActionOpenPage(type="open_page", url="https://example.com"),
            ToolResult(
                UrlInput("https://example.com", kind=BinaryType.BINARY),
                metadata={"action_type": "open_page", "status": "completed"},
            ),
        ),
        (
            ActionOpenPage(type="open_page", url=None),
            ToolResult(metadata={"action_type": "open_page", "status": "completed"}),
        ),
        (
            ActionFind(type="find_in_page", url="https://example.com", pattern="needle"),
            ToolResult(
                UrlInput("https://example.com", kind=BinaryType.BINARY),
                metadata={"action_type": "find_in_page", "pattern": "needle", "status": "completed"},
            ),
        ),
    ],
    ids=["search", "open-page", "open-page-without-url", "find"],
)
async def test_web_action_results(
    context: Context, action: ActionSearch | ActionOpenPage | ActionFind, expected: ToolResult
) -> None:
    web = ResponseFunctionWebSearch(id="ws_1", action=action, status="completed", type="web_search_call")
    _, events = await _process(context, web.model_dump(), streaming=False)
    assert events == [
        OpenAIServerToolCallEvent(id="ws_1", name=WEB_SEARCH_TOOL_NAME, arguments=action.model_dump_json(), item=web),
        OpenAIServerToolResultEvent(parent_id="ws_1", name=WEB_SEARCH_TOOL_NAME, result=expected),
    ]


@pytest.mark.asyncio
async def test_web_search_omits_synthetic_sources_with_null_url(context: Context) -> None:
    # The API sometimes sends null despite the SDK declaring a required string.
    web = {
        "id": "ws_3",
        "type": "web_search_call",
        "status": "completed",
        "action": {"type": "search", "query": "bitcoin", "sources": [{"type": "url", "url": None}]},
    }
    _, events = await _process(context, web, streaming=False)
    call, result = events
    assert isinstance(call, OpenAIServerToolCallEvent)
    assert json.loads(call.arguments) == IsPartialDict({"query": "bitcoin", "sources": [{"type": "url", "url": None}]})
    assert result == OpenAIServerToolResultEvent(
        parent_id="ws_3",
        name=WEB_SEARCH_TOOL_NAME,
        result=ToolResult(metadata={"action_type": "search", "status": "completed"}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "outputs", "expected"),
    [
        ("print('hi')", [OutputLogs(type="logs", logs="hi\n")], [TextInput("hi\n")]),
        (
            "plot()",
            [OutputImage(type="image", url="https://example.com/x.png")],
            [UrlInput("https://example.com/x.png", kind=BinaryType.IMAGE)],
        ),
        (None, None, []),
    ],
    ids=["logs", "image", "failed"],
)
async def test_code_interpreter_outputs(
    context: Context, code: str | None, outputs: list[OutputImage | OutputLogs] | None, expected: list[Input]
) -> None:
    item = ResponseCodeInterpreterToolCall(
        id="ci_1",
        code=code,
        container_id="c_1",
        outputs=outputs,
        status="completed" if code else "failed",
        type="code_interpreter_call",
    )
    _, events = await _process(context, item.model_dump(), streaming=False)
    assert events == [
        OpenAIServerToolCallEvent(
            id="ci_1", name=CODE_EXECUTION_TOOL_NAME, arguments=json.dumps({"code": code}) if code else "{}", item=item
        ),
        OpenAIServerToolResultEvent(
            parent_id="ci_1",
            name=CODE_EXECUTION_TOOL_NAME,
            result=ToolResult(parts=expected, metadata={"container_id": "c_1", "status": item.status}),
        ),
    ]


def _image_formats() -> dict[str, str]:
    return {
        "png": "image/png",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "gif": "image/gif",
        "svg": "image/svg+xml",
    }


def test_image_cases_cover_all_sdk_formats() -> None:
    annotation = ImageGenerationCall.model_fields["output_format"].annotation
    formats = {value for member in get_args(annotation) if get_origin(member) is Literal for value in get_args(member)}
    assert formats == set(_image_formats())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output_format", "media_type"),
    [*_image_formats().items(), (None, "image/png"), ("avif", "application/octet-stream")],
)
async def test_image_result_and_file_share_bytes_and_metadata(
    context: Context, output_format: str | None, media_type: str
) -> None:
    # Unknown future formats must still round-trip their bytes and metadata.
    image = {
        "id": "ig_1",
        "type": "image_generation_call",
        "status": "completed",
        "result": "YWJj",
        "output_format": output_format,
    }
    reply, events = await _process(context, image, streaming=False)
    call, result = events
    assert isinstance(call, OpenAIServerToolCallEvent)
    assert isinstance(call.item, ImageGenerationCall)
    assert (call.id, call.name, call.arguments) == ("ig_1", IMAGE_GENERATION_TOOL_NAME, "")
    assert isinstance(result, OpenAIServerToolResultEvent)
    assert (result.parent_id, result.name) == ("ig_1", IMAGE_GENERATION_TOOL_NAME)
    output = result.result
    [part] = output.parts
    assert isinstance(part, BinaryInput)
    assert part == BinaryInput(b"abc", media_type=media_type, kind=BinaryType.IMAGE)
    [file] = reply.files
    assert file.data is part.data
    assert file.metadata == output.metadata == IsPartialDict({"id": "ig_1", "output_format": output_format})
    assert {"result", "status", "type"}.isdisjoint(file.metadata)


@pytest.mark.asyncio
async def test_file_search_without_included_results(context: Context) -> None:
    item = ResponseFileSearchToolCall(id="fs1", type="file_search_call", status="completed", queries=["docs"])
    _, events = await _process(context, item.model_dump(), streaming=False)
    assert events == [
        OpenAIServerToolCallEvent(
            id="fs1", name=FILE_SEARCH_TOOL_NAME, arguments=json.dumps({"queries": ["docs"]}), item=item
        ),
        OpenAIServerToolResultEvent(
            parent_id="fs1", name=FILE_SEARCH_TOOL_NAME, result=ToolResult(metadata={"status": "completed"})
        ),
    ]


@pytest.mark.asyncio
async def test_file_search_emits_only_available_text_but_all_result_metadata(context: Context) -> None:
    item = ResponseFileSearchToolCall(
        id="fs1",
        type="file_search_call",
        status="completed",
        queries=["deep research"],
        results=[
            FileSearchResult(file_id="file-1", filename="doc.md", score=0.9, text="chunk text"),
            FileSearchResult(file_id="file-2", filename="empty.md", score=0.1, text=None),
        ],
    )
    _, events = await _process(context, item.model_dump(), streaming=False)
    assert events == [
        OpenAIServerToolCallEvent(
            id="fs1", name=FILE_SEARCH_TOOL_NAME, arguments=json.dumps({"queries": ["deep research"]}), item=item
        ),
        OpenAIServerToolResultEvent(
            parent_id="fs1",
            name=FILE_SEARCH_TOOL_NAME,
            result=ToolResult(
                TextInput("chunk text"),
                metadata={
                    "status": "completed",
                    "results": [
                        {"file_id": "file-1", "filename": "doc.md", "score": 0.9},
                        {"file_id": "file-2", "filename": "empty.md", "score": 0.1},
                    ],
                },
            ),
        ),
    ]
