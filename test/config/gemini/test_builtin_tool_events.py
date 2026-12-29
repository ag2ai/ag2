# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from google.genai import types

from ag2 import Context, ToolResult
from ag2.config.gemini.events import GeminiServerToolCallEvent, GeminiServerToolResultEvent
from ag2.events import BinaryType, ModelMessage, ModelResponse, TextInput, UrlInput

from ._helpers import GeminiAPI, candidate, generate


def test_text_part_is_not_code_or_result() -> None:
    part = types.Part(text="hello")
    assert GeminiServerToolCallEvent.from_executable_code(part) is None
    assert GeminiServerToolResultEvent.from_code_execution_result(part, parent_id="x") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("language", "output", "expected"),
    [
        (types.Language.PYTHON, "42\n", ToolResult(TextInput("42\n"), metadata={"outcome": "OUTCOME_OK"})),
        (None, "", ToolResult(metadata={"outcome": "OUTCOME_OK"})),
    ],
)
async def test_code_execution_pairs_results_across_parts(
    api: GeminiAPI,
    context: Context,
    streaming: bool,
    language: types.Language | None,
    output: str,
    expected: ToolResult,
) -> None:
    code = types.Part(executable_code=types.ExecutableCode(code="print(42)", language=language))
    result = types.Part(
        code_execution_result=types.CodeExecutionResult(outcome=types.Outcome.OUTCOME_OK, output=output)
    )
    # Neither a leading orphan nor a second result may be attached to a completed call.
    api.reply_parts(result, code, result, result, streaming=streaming)

    response = await generate(api.config.copy(streaming=streaming), context)

    assert response == ModelResponse()
    call, observed = await context.stream.history.get_events()
    assert isinstance(call, GeminiServerToolCallEvent) and call.id
    assert call == GeminiServerToolCallEvent(
        id=call.id,
        name="code_execution",
        arguments=json.dumps({"code": "print(42)", "language": "PYTHON" if language else ""}),
        part=code,
    )
    assert isinstance(observed, GeminiServerToolResultEvent)
    assert (observed.parent_id, observed.name, observed.result) == (call.id, "code_execution", expected)
    assert observed.part == result


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("grounding", "name", "queries", "result"),
    [
        pytest.param(types.GroundingMetadata(), "web_fetch", [], ToolResult(), id="url-context"),
        pytest.param(
            types.GroundingMetadata(web_search_queries=["bitcoin price"]),
            "web_search",
            ["bitcoin price"],
            ToolResult(),
            id="search-without-chunks",
        ),
        pytest.param(
            types.GroundingMetadata(
                web_search_queries=["q"],
                grounding_chunks=[
                    types.GroundingChunk(web=types.GroundingChunkWeb(uri="https://x", title="X", domain="x.com")),
                    types.GroundingChunk(web=types.GroundingChunkWeb(uri="https://y", title="Y", domain="y.com")),
                ],
            ),
            "web_search",
            ["q"],
            ToolResult(
                UrlInput("https://x", kind=BinaryType.BINARY, metadata={"title": "X", "domain": "x.com"}),
                UrlInput("https://y", kind=BinaryType.BINARY, metadata={"title": "Y", "domain": "y.com"}),
                metadata={"queries": ["q"]},
            ),
            id="search-urls",
        ),
        pytest.param(
            types.GroundingMetadata(
                grounding_chunks=[
                    types.GroundingChunk(
                        maps=types.GroundingChunkMaps(uri="https://maps/x", title="Cafe", place_id="p1")
                    )
                ]
            ),
            "google_maps",
            [],
            ToolResult(
                UrlInput("https://maps/x", kind=BinaryType.BINARY, metadata={"title": "Cafe", "place_id": "p1"}),
                metadata={"queries": []},
            ),
            id="maps",
        ),
        pytest.param(
            types.GroundingMetadata(
                web_search_queries=["coffee"],
                grounding_chunks=[
                    types.GroundingChunk(
                        maps=types.GroundingChunkMaps(uri="https://maps/x", title="Cafe", place_id="p1")
                    )
                ],
            ),
            "google_maps",
            ["coffee"],
            ToolResult(
                UrlInput("https://maps/x", kind=BinaryType.BINARY, metadata={"title": "Cafe", "place_id": "p1"}),
                metadata={"queries": ["coffee"]},
            ),
            id="maps-before-web-search",
        ),
        pytest.param(
            types.GroundingMetadata(
                grounding_chunks=[
                    types.GroundingChunk(
                        retrieved_context=types.GroundingChunkRetrievedContext(
                            uri="https://doc/1", title="Doc", file_search_store="projects/p/fileSearchStores/s"
                        )
                    )
                ]
            ),
            "file_search",
            [],
            ToolResult(
                UrlInput(
                    "https://doc/1",
                    kind=BinaryType.BINARY,
                    metadata={"title": "Doc", "file_search_store": "projects/p/fileSearchStores/s"},
                ),
                metadata={"queries": []},
            ),
            id="file-url",
        ),
        pytest.param(
            types.GroundingMetadata(
                retrieval_queries=["hot cache"],
                grounding_chunks=[
                    types.GroundingChunk(
                        retrieved_context=types.GroundingChunkRetrievedContext(text="Dragonfly", title="Handbook")
                    )
                ],
            ),
            "file_search",
            ["hot cache"],
            ToolResult(
                TextInput(
                    "Dragonfly",
                    metadata={
                        "title": "Handbook",
                        "uri": None,
                        "document_name": None,
                        "file_search_store": None,
                        "page_number": None,
                    },
                ),
                metadata={"queries": ["hot cache"]},
            ),
            id="file-retrieval-only",
        ),
        pytest.param(
            types.GroundingMetadata(
                web_search_queries=["storage"],
                retrieval_queries=["hot cache"],
                grounding_chunks=[
                    types.GroundingChunk(
                        retrieved_context=types.GroundingChunkRetrievedContext(
                            text="Dragonfly, not Redis.",
                            title="Handbook",
                            file_search_store="projects/p/fileSearchStores/s",
                            page_number=3,
                        )
                    )
                ],
            ),
            "file_search",
            ["storage", "hot cache"],
            ToolResult(
                TextInput(
                    "Dragonfly, not Redis.",
                    metadata={
                        "title": "Handbook",
                        "uri": None,
                        "document_name": None,
                        "file_search_store": "projects/p/fileSearchStores/s",
                        "page_number": 3,
                    },
                ),
                metadata={"queries": ["storage", "hot cache"]},
            ),
            id="file-text-before-web-search",
        ),
    ],
)
async def test_only_final_grounding_produces_a_call_and_result(
    api: GeminiAPI,
    context: Context,
    streaming: bool,
    grounding: types.GroundingMetadata,
    name: str,
    queries: list[str],
    result: ToolResult,
) -> None:
    if streaming:
        api.reply(
            candidate(types.Part(text="an"), grounding=types.GroundingMetadata(web_search_queries=["interim"])),
            candidate(types.Part(text="swer"), grounding=grounding),
            streaming=True,
        )
    else:
        api.reply(candidate(types.Part(text="answer"), grounding=grounding))

    response = await generate(api.config.copy(streaming=streaming), context)

    assert response == ModelResponse(ModelMessage("answer"))
    call, observed = await context.stream.history.get_events()
    assert isinstance(call, GeminiServerToolCallEvent) and call.id
    assert call == GeminiServerToolCallEvent(
        id=call.id, name=name, arguments=json.dumps({"queries": queries}), grounding_metadata=grounding
    )
    assert isinstance(observed, GeminiServerToolResultEvent)
    assert (observed.parent_id, observed.name, observed.result) == (call.id, name, result)
    assert observed.grounding_metadata == grounding
