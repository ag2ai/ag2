# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from enum import Enum, IntEnum
from typing import Annotated

import httpx2
import pytest
import pytest_asyncio
from dirty_equals import IsPartialDict
from typesafe_sdk import (
    Answer,
    BoxAnswer,
    BoxCoordinates,
    ChoiceAnswer,
    NoulAnswer,
    RetryPolicy,
    ScoreAnswer,
    SystemOneResponse,
    TypeSafeAPIError,
    TypeSafeAuthenticationError,
    TypeSafeRateLimitError,
)
from typesafe_sdk import Usage as TypeSafeUsage

from ag2 import Agent, AudioInput, ImageInput, MemoryStream, ResponseSchema
from ag2.config import ModelProvider, TypeSafeConfig
from ag2.config.typesafe import BoundingBox, TypeSafeClient
from ag2.events import ModelMessage, ModelMessageChunk, ModelResponse, Usage
from ag2.exceptions import FilesAPIUnsupportedError, UnsupportedInputError, UnsupportedToolError
from ag2.response import Question
from test.config._helpers import echo


class Department(Enum):
    BILLING = "billing"
    TECHNICAL = "technical"


class Severity(IntEnum):
    LOW = 0
    """Cosmetic."""
    HIGH = 1
    """Outage."""


@dataclass
class Triage:
    is_spam: Annotated[bool, Question("Is this message spam?")]
    department: Annotated[Department, Question("Which team should handle this ticket?")]
    severity: Annotated[Severity, Question("How severe is this?")]


@dataclass
class JevAPI:
    answers: dict[str, Answer] = field(default_factory=dict)
    status: int = 200
    requests: list[httpx2.Request] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx2.Response(self.status, json={"detail": "Request rejected"})
        response = SystemOneResponse(
            model="jev-2026-09-15", answers=self.answers, usage=TypeSafeUsage(input_tokens=30, output_tokens=0)
        )
        return httpx2.Response(200, json=response.model_dump(mode="json"))

    @property
    def request(self) -> httpx2.Request:
        [request] = self.requests
        return request


@pytest.fixture
def api() -> JevAPI:
    return JevAPI()


@pytest_asyncio.fixture
async def config(api: JevAPI) -> AsyncGenerator[TypeSafeConfig]:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(api.handle)) as client:
        yield TypeSafeConfig(api_key="test-key", http_client=client)


class TestTypeSafeConfig:
    def test_copy_overrides_without_mutating_original(self) -> None:
        original = TypeSafeConfig(boolean_threshold=0.8)

        copy = original.copy(model="jev-2026-09-15")

        assert copy == TypeSafeConfig(model="jev-2026-09-15", boolean_threshold=0.8)
        assert original == TypeSafeConfig(model="jev-latest", boolean_threshold=0.8)

    def test_create_does_not_need_api_key(self) -> None:
        config = TypeSafeConfig()

        assert config.provider is ModelProvider.TYPESAFE
        assert isinstance(config.create(), TypeSafeClient)

    def test_no_files_api(self) -> None:
        with pytest.raises(FilesAPIUnsupportedError, match="TypeSafeConfig does not support Files API"):
            TypeSafeConfig().create_files_client()


@pytest.mark.asyncio
class TestTypeSafeAgent:
    async def test_routes_with_enum_schema(self, api: JevAPI, config: TypeSafeConfig) -> None:
        api.answers = {
            "answer": ChoiceAnswer(
                choice="technical", confidence=0.93, probabilities={"billing": 0.07, "technical": 0.93}
            )
        }
        router = Agent(
            "router", prompt="Which team should handle this ticket?", config=config, response_schema=Department
        )
        ticket = "Help! My webhook integration has been down for 3 days."

        reply = await router.ask(ticket)

        assert await reply.content() is Department.TECHNICAL
        assert reply.response.metadata == {
            "choice": "technical",
            "confidence": 0.93,
            "probabilities": {"billing": 0.07, "technical": 0.93},
        }
        assert json.loads(api.request.content) == {
            "model": "jev-latest",
            "state": [{"role": "user", "content": ticket}],
            "questions": {
                "answer": {
                    "type": "choice",
                    "instructions": "Which team should handle this ticket?",
                    "criteria": {"billing": None, "technical": None},
                }
            },
        }

    async def test_bool_schema_with_custom_connection_options(self, api: JevAPI, config: TypeSafeConfig) -> None:
        api.answers = {"answer": NoulAnswer(noul=0.8)}
        guard = Agent(
            "guard",
            config=config.copy(base_url="https://jev.test", headers={"x-trace": "t1"}, timeout=9),
            response_schema=ResponseSchema(bool, description="Is the customer asking for a refund?"),
        )
        ticket = "You billed me twice. I want that money back."

        reply = await guard.ask(ticket)

        assert await reply.content() is True
        assert reply.response.usage == Usage(prompt_tokens=30, completion_tokens=0, total_tokens=30)
        request = api.request
        assert (request.method, request.url) == ("POST", httpx2.URL("https://jev.test/v1/systemone"))
        assert dict(request.headers) == IsPartialDict({"authorization": "Bearer test-key", "x-trace": "t1"})
        assert request.extensions == IsPartialDict({"timeout": httpx2.Timeout(9).as_dict()})
        assert json.loads(request.content) == {
            "model": "jev-latest",
            "state": [{"role": "user", "content": ticket}],
            "questions": {"answer": {"type": "noul", "instructions": "Is the customer asking for a refund?"}},
        }

    async def test_options_and_history_across_turns(self, api: JevAPI, config: TypeSafeConfig) -> None:
        api.answers = {"answer": NoulAnswer(noul=0.8)}
        guard = Agent(
            "guard",
            config=config.copy(
                model="jev-custom",
                boolean_threshold=0.9,
                criteria={"true": "Billing issue"},
            ),
            response_schema=ResponseSchema(bool, embed=False),
        )
        stream = MemoryStream(persist_all=True)

        first = await guard.ask("Invoice?", stream=stream)
        api.answers = {"answer": NoulAnswer(noul=0.95)}
        second = await first.ask("I was charged twice.")

        assert await first.content() is False
        assert await second.content() is True
        first_message = ModelMessage("false", metadata={"noul": 0.8})
        second_message = ModelMessage("true", metadata={"noul": 0.95})
        events = await stream.history.get_events()
        assert [e for e in events if isinstance(e, (ModelMessage, ModelMessageChunk))] == [
            first_message,
            second_message,
        ]
        response = second.response
        assert response == ModelResponse(
            second_message, usage=Usage(prompt_tokens=30, completion_tokens=0, total_tokens=30)
        )
        assert (response.model, response.provider) == ("jev-2026-09-15", "typesafe")
        first_request, second_request = api.requests
        options = {
            "model": "jev-custom",
            "questions": {"answer": {"type": "noul", "criteria": {"true": "Billing issue", "false": None}}},
        }
        initial = {"role": "user", "content": "Invoice?"}
        assert json.loads(first_request.content) == {**options, "state": [initial]}
        assert json.loads(second_request.content) == {
            **options,
            "state": [
                initial,
                {"role": "assistant", "content": "false"},
                {"role": "user", "content": "I was charged twice."},
            ],
        }

    async def test_scores_with_int_enum_schema(self, api: JevAPI, config: TypeSafeConfig) -> None:
        api.answers = {
            "answer": ScoreAnswer(
                score=0.7, confidence=0.6, legend={0: "Cosmetic.", 1: "Outage."}, probabilities={0: 0.3, 1: 0.7}
            )
        }
        grader = Agent("grader", prompt="How severe is this incident?", config=config, response_schema=Severity)
        ticket = "Customers can see each other's invoices."

        reply = await grader.ask(ticket)

        assert await reply.content() is Severity.HIGH
        assert json.loads(api.request.content) == {
            "model": "jev-latest",
            "state": [{"role": "user", "content": ticket}],
            "questions": {
                "answer": {
                    "type": "score",
                    "instructions": "How severe is this incident?",
                    "criteria": ["Cosmetic.", "Outage."],
                }
            },
        }

    @pytest.mark.parametrize(
        "answer, expected",
        [
            (
                BoxAnswer(box=BoxCoordinates(top=0.1, bottom=0.4, left=0.6, right=0.85), confidence=0.9),
                BoundingBox(top=0.1, bottom=0.4, left=0.6, right=0.85),
            ),
            (
                BoxAnswer(box=BoxCoordinates(top=-0.01, bottom=0.4, left=0.6, right=1.02), confidence=None),
                BoundingBox(top=0, bottom=0.4, left=0.6, right=1),
            ),
        ],
        ids=["inside-image", "clamped-to-image"],
    )
    async def test_locates_object_in_uploaded_image(
        self, api: JevAPI, config: TypeSafeConfig, answer: BoxAnswer, expected: BoundingBox
    ) -> None:
        api.answers = {"answer": answer}
        finder = Agent("finder", prompt="The red square", config=config, response_schema=ResponseSchema(BoundingBox))
        image = b"\x89PNG\r\n\x1a\n"

        reply = await finder.ask("Where is it?", ImageInput(data=image, media_type="image/png"))

        assert await reply.content() == expected
        assert reply.response.metadata == {"box": answer.box.model_dump(), "confidence": answer.confidence}
        request = api.request
        content_type = request.headers["content-type"]
        assert content_type.startswith("multipart/form-data;")
        multipart = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {content_type}\r\n\r\n".encode() + request.content
        )
        payload, upload = multipart.iter_parts()
        assert payload.get_param("name", header="content-disposition") == "request"
        data = payload.get_payload(decode=True)
        assert isinstance(data, bytes)
        part_name = upload.get_param("name", header="content-disposition")
        assert isinstance(part_name, str) and part_name
        assert upload.get_payload(decode=True) == image
        body = json.loads(data)
        [reference] = body["assets"]
        assert body == {
            "model": "jev-latest",
            "state": [{"role": "user", "content": ["Where is it?", reference]}],
            "questions": {"answer": {"type": "box", "instructions": "The red square"}},
            "assets": {reference: {"type": "image", "part": part_name}},
        }

    async def test_asks_every_field_of_a_class_in_one_request(self, api: JevAPI, config: TypeSafeConfig) -> None:
        api.answers = {
            "is_spam": NoulAnswer(noul=0.04),
            "department": ChoiceAnswer(choice="billing", confidence=0.74, probabilities={"billing": 0.8}),
            "severity": ScoreAnswer(
                score=0.9, confidence=0.6, legend={0: "Cosmetic.", 1: "Outage."}, probabilities={0: 0.1, 1: 0.9}
            ),
        }
        triage = Agent("triage", prompt="You triage support tickets.", config=config, response_schema=Triage)
        ticket = "I was charged twice for my order."

        reply = await triage.ask(ticket)

        assert await reply.content() == Triage(is_spam=False, department=Department.BILLING, severity=Severity.HIGH)
        assert reply.response.metadata == {
            "is_spam": {"noul": 0.04},
            "department": {"choice": "billing", "confidence": 0.74, "probabilities": {"billing": 0.8}},
            "severity": {
                "score": 0.9,
                "confidence": 0.6,
                "legend": {0: "Cosmetic.", 1: "Outage."},
                "probabilities": {0: 0.1, 1: 0.9},
            },
        }
        assert json.loads(api.request.content) == {
            "model": "jev-latest",
            "state": [{"role": "user", "content": ticket}],
            "questions": {
                "is_spam": {
                    "type": "noul",
                    "instructions": "You triage support tickets.\n\nIs this message spam?",
                },
                "department": {
                    "type": "choice",
                    "instructions": "You triage support tickets.\n\nWhich team should handle this ticket?",
                    "criteria": {"billing": None, "technical": None},
                },
                "severity": {
                    "type": "score",
                    "instructions": "You triage support tickets.\n\nHow severe is this?",
                    "criteria": ["Cosmetic.", "Outage."],
                },
            },
        }


@pytest.mark.asyncio
class TestTypeSafeErrors:
    async def test_box_needs_an_image(self, api: JevAPI, config: TypeSafeConfig) -> None:
        finder = Agent("finder", prompt="The red square", config=config, response_schema=ResponseSchema(BoundingBox))

        with pytest.raises(ValueError, match="needs an image"):
            await finder.ask("Where is it?")

        assert api.requests == []

    async def test_non_image_media_is_rejected(self, api: JevAPI, config: TypeSafeConfig) -> None:
        finder = Agent("finder", prompt="The red square", config=config, response_schema=ResponseSchema(BoundingBox))

        with pytest.raises(UnsupportedInputError, match="`BinaryInput`.*`typesafe`"):
            await finder.ask("Where is it?", AudioInput(data=b"abc", media_type="audio/wav"))

        assert api.requests == []

    async def test_tools_are_rejected(self, api: JevAPI, config: TypeSafeConfig) -> None:
        router = Agent("router", config=config, response_schema=Department, tools=[echo])

        with pytest.raises(UnsupportedToolError, match="`function`.*`typesafe`"):
            await router.ask("Where is order 42?")

        assert api.requests == []

    async def test_criteria_apply_only_to_a_single_question(self, api: JevAPI, config: TypeSafeConfig) -> None:
        triage = Agent(
            "triage",
            prompt="You triage support tickets.",
            config=config.copy(criteria={"billing": "Money."}),
            response_schema=Triage,
        )

        with pytest.raises(ValueError, match="single-question"):
            await triage.ask("I was charged twice for my order.")

        assert api.requests == []

    async def test_missing_answer_is_an_error(self, api: JevAPI, config: TypeSafeConfig) -> None:
        api.answers = {"other": NoulAnswer(noul=0.5)}
        router = Agent(
            "router", prompt="Which team should handle this ticket?", config=config, response_schema=Department
        )

        with pytest.raises(ValueError, match="no answer for question 'answer'"):
            await router.ask("My payouts are failing.")

        assert len(api.requests) == 1

    @pytest.mark.parametrize(
        "status, error, retries",
        [(401, TypeSafeAuthenticationError, 0), (429, TypeSafeRateLimitError, 1)],
    )
    async def test_api_errors_propagate_after_configured_retries(
        self, api: JevAPI, config: TypeSafeConfig, status: int, error: type[TypeSafeAPIError], retries: int
    ) -> None:
        api.status = status
        router = Agent(
            "router",
            prompt="Which team should handle this ticket?",
            config=config.copy(retry=RetryPolicy(max_retries=retries, backoff_initial=0)),
            response_schema=Department,
        )

        with pytest.raises(error):
            await router.ask("My payouts are failing.")

        assert len(api.requests) == retries + 1
