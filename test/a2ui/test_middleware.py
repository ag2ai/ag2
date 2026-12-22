# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, MemoryStream
from ag2.a2ui import A2UIMessageEvent, A2UIValidationFailedEvent
from ag2.a2ui._types import CreateSurfaceMessage
from ag2.a2ui.middleware import A2UIExtractionMiddleware, A2UIValidationMiddleware
from ag2.a2ui.parser import A2UIResponseParser
from ag2.events import ModelMessage, ModelResponse, ToolCallEvent, ToolCallsEvent
from ag2.middleware.base import MiddlewareFactory
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import A2UI_RESPONSE, CATALOG, validating_parser

VALID_RESPONSE_JSONL = (
    "Here is your UI.\n<a2ui-json>\n"
    '{"version": "v0.9", "createSurface": {"surfaceId": "s1", '
    '"catalogId": "https://a2ui.org/specification/v0_9/catalogs/basic/catalog.json"}}\n'
    '{"version": "v0.9", "deleteSurface": {"surfaceId": "s1"}}\n'
    "</a2ui-json>"
)

INVALID_RESPONSE_MISSING_CATALOG = (
    'Here.\n<a2ui-json>\n[{"version": "v0.9", "createSurface": {"surfaceId": "s1"}}]\n</a2ui-json>'
)
INVALID_RESPONSE_BROKEN_JSON = "Text.\n<a2ui-json>\n{not valid json}\n</a2ui-json>"

SURFACE_MESSAGE: CreateSurfaceMessage = {
    "version": "v0.9",
    "createSurface": {
        "surfaceId": "s1",
        "catalogId": CATALOG,
    },
}


@pytest.fixture(params=["validation", "extraction"])
def middleware(request: pytest.FixtureRequest) -> MiddlewareFactory:
    if request.param == "validation":
        return A2UIValidationMiddleware(validating_parser("v0.9"), max_retries=2)
    return A2UIExtractionMiddleware(A2UIResponseParser("v0.9"))


@pytest.mark.asyncio
class TestA2UIPublication:
    async def test_valid_response_emits_events_and_strips_prose(self, middleware: MiddlewareFactory) -> None:
        agent = Agent("ui", config=TestConfig(A2UI_RESPONSE), middleware=[middleware])

        # A2UI events are transient, so retain them explicitly for inspection.
        reply = await agent.ask("Show UI", stream=MemoryStream(persist_all=True))

        assert reply.body == "Here is your UI."
        assert await reply.history.where(A2UIMessageEvent).all() == [A2UIMessageEvent(SURFACE_MESSAGE)]

    async def test_tool_call_response_still_emits_a2ui(self, middleware: MiddlewareFactory) -> None:
        response = ModelResponse(
            message=ModelMessage(A2UI_RESPONSE),
            tool_calls=ToolCallsEvent([ToolCallEvent(name="ping", arguments="{}")]),
        )
        agent = Agent("ui", config=TestConfig(response, "Done."), middleware=[middleware])
        ran: list[str] = []

        @agent.tool
        def ping() -> str:
            ran.append("ping")
            return "pong"

        reply = await agent.ask("Show UI", stream=MemoryStream(persist_all=True))

        assert ran == ["ping"]
        assert reply.body == "Done."
        assert await reply.history.where(A2UIMessageEvent).all() == [A2UIMessageEvent(SURFACE_MESSAGE)]

    @pytest.mark.parametrize("metadata", [{}, {"trace_id": "abc", "provider": "x"}])
    async def test_preserves_original_metadata(self, middleware: MiddlewareFactory, metadata: dict[str, str]) -> None:
        message = ModelMessage(A2UI_RESPONSE, metadata=metadata.copy())
        agent = Agent("ui", config=TestConfig(ModelResponse(message)), middleware=[middleware])

        reply = await agent.ask("Show UI")

        assert reply.response.message == ModelMessage("Here is your UI.", metadata=metadata)

    async def test_response_without_a_message_does_not_invent_prose(self, middleware: MiddlewareFactory) -> None:
        agent = Agent("ui", config=TestConfig(ModelResponse(message=None)), middleware=[middleware])

        reply = await agent.ask("Show UI", stream=MemoryStream(persist_all=True))

        assert reply.response.message is None
        assert await reply.history.where(A2UIMessageEvent).all() == []


@pytest.mark.asyncio
class TestA2UIValidationMiddleware:
    async def test_jsonl_inside_tag_emits_one_event_per_message(self) -> None:
        middleware = A2UIValidationMiddleware(validating_parser("v0.9"), max_retries=2)
        agent = Agent("ui", config=TestConfig(VALID_RESPONSE_JSONL), middleware=[middleware])

        reply = await agent.ask("Show UI", stream=MemoryStream(persist_all=True))

        assert reply.body == "Here is your UI."
        assert await reply.history.where(A2UIMessageEvent).all() == [
            A2UIMessageEvent(SURFACE_MESSAGE),
            A2UIMessageEvent({"version": "v0.9", "deleteSurface": {"surfaceId": "s1"}}),
        ]

    async def test_plain_text_bypasses_validation(self) -> None:
        middleware = A2UIValidationMiddleware(validating_parser("v0.9"), max_retries=2)
        agent = Agent("ui", config=TestConfig("Just plain text."), middleware=[middleware])

        reply = await agent.ask("Hi", stream=MemoryStream(persist_all=True))

        assert reply.body == "Just plain text."
        assert await reply.history.where(A2UIMessageEvent).all() == []

    @pytest.mark.parametrize("invalid", [INVALID_RESPONSE_MISSING_CATALOG, INVALID_RESPONSE_BROKEN_JSON])
    async def test_retry_replays_bad_response_and_only_publishes_success(self, invalid: str) -> None:
        config = TrackingConfig(TestConfig(invalid, A2UI_RESPONSE))
        middleware = A2UIValidationMiddleware(validating_parser("v0.9"), max_retries=1)
        agent = Agent("ui", config=config, middleware=[middleware])

        reply = await agent.ask("Show UI", stream=MemoryStream(persist_all=True))

        assert reply.body == "Here is your UI."
        assert await reply.history.where(A2UIMessageEvent).all() == [A2UIMessageEvent(SURFACE_MESSAGE)]
        assert await reply.history.where(A2UIValidationFailedEvent).all() == []
        _, retry = config.calls
        # Provider mappers would silently drop a bare ModelMessage from the retry.
        assert ModelResponse(ModelMessage(invalid)) in retry.messages

    @pytest.mark.parametrize("retries", [1, 2])
    async def test_retry_exhausted_returns_prose_and_reports_failure(self, retries: int) -> None:
        config = TrackingConfig(TestConfig(*[INVALID_RESPONSE_MISSING_CATALOG] * (retries + 1)))
        middleware = A2UIValidationMiddleware(validating_parser("v0.9"), max_retries=retries)
        agent = Agent("ui", config=config, middleware=[middleware])

        reply = await agent.ask("Show UI", stream=MemoryStream(persist_all=True))

        assert reply.body == "Here."
        assert await reply.history.where(A2UIMessageEvent).all() == []
        assert len(config.calls) == retries + 1
        [failure] = await reply.history.where(A2UIValidationFailedEvent).all()
        assert failure.attempts == retries + 1
        assert failure.errors


@pytest.mark.asyncio
class TestA2UIExtractionMiddleware:
    async def test_invalid_response_published_unvalidated_when_disabled(self) -> None:
        config = TrackingConfig(TestConfig(INVALID_RESPONSE_MISSING_CATALOG))
        agent = Agent("ui", config=config, middleware=[A2UIExtractionMiddleware(A2UIResponseParser("v0.9"))])

        reply = await agent.ask("Show UI", stream=MemoryStream(persist_all=True))

        assert reply.body == "Here."
        assert len(config.calls) == 1
        assert await reply.history.where(A2UIMessageEvent).all() == [
            A2UIMessageEvent({"version": "v0.9", "createSurface": {"surfaceId": "s1"}}),
        ]

    async def test_broken_json_when_disabled_degrades_to_prose(self) -> None:
        agent = Agent(
            "ui",
            config=TestConfig(INVALID_RESPONSE_BROKEN_JSON),
            middleware=[A2UIExtractionMiddleware(A2UIResponseParser("v0.9"))],
        )

        reply = await agent.ask("Show UI", stream=MemoryStream(persist_all=True))

        assert reply.body == "Text."
        assert await reply.history.where(A2UIMessageEvent).all() == []
