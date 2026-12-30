# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from dataclasses import dataclass, make_dataclass
from enum import Enum, IntEnum
from typing import Annotated

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, DataInput, ImageInput, ResponseSchema
from ag2.config import OpenAIDecisionsConfig
from ag2.config.config import ModelProvider
from ag2.config.openai import DecisionRefusedError, OpenAIDecisionsClient, UnsupportedResponseSchemaError
from ag2.events import Usage
from ag2.exceptions import FilesAPIUnsupportedError, UnsupportedToolError
from ag2.response import Question
from ag2.tools import tool

from ._helpers import MockAPI, decision_payload


class Department(Enum):
    """Which department should handle this complaint?"""

    BILLING = "billing"
    """Payments, invoices, and refunds."""
    TECHNICAL = "technical"
    """Problems using the product."""


class Urgency(IntEnum):
    LOW = 0
    HIGH = 1


@dataclass
class Triage:
    is_spam: Annotated[bool, Question("Is this message spam?")]
    department: Department
    urgency: Annotated[Urgency, Question("How urgent is this ticket?")]


def _triage_answers() -> list[dict[str, object]]:
    return [
        {"type": "predicate", "name": "is_spam", "probability": 0.03},
        {
            "type": "choice",
            "name": "department",
            "choice": "billing",
            "confidence": 0.74,
            "probabilities": [{"value": "billing", "probability": 0.8}, {"value": "technical", "probability": 0.2}],
        },
        {
            "type": "score",
            "name": "urgency",
            "score": 0.2,
            "confidence": 0.8,
            "probabilities": [
                {"value": 0, "label": "Low", "probability": 0.8},
                {"value": 1, "label": "High", "probability": 0.2},
            ],
        },
    ]


@tool
def lookup(order_id: str) -> str:
    return order_id


def _decision_api(*answers: Mapping[str, object]) -> MockAPI:
    return MockAPI(httpx2.Response(200, json=decision_payload(*answers)))


def test_defaults() -> None:
    config = OpenAIDecisionsConfig()

    assert (config.model, config.boolean_threshold, config.provider) == ("gpt-6-luna", 0.5, ModelProvider.OPENAI)
    assert isinstance(config.copy(api_key="k").create(), OpenAIDecisionsClient)


def test_copy_overrides_without_mutating_original() -> None:
    config = OpenAIDecisionsConfig(boolean_threshold=0.8)

    copy = config.copy(model="gpt-6-luna-2026-10-01")

    assert (copy.model, copy.boolean_threshold) == ("gpt-6-luna-2026-10-01", 0.8)
    assert config.model == "gpt-6-luna"


def test_no_files_api() -> None:
    with pytest.raises(FilesAPIUnsupportedError, match="OpenAIDecisionsConfig"):
        OpenAIDecisionsConfig().create_files_client()


@pytest.mark.asyncio
async def test_agent_routes_with_enum_schema() -> None:
    api = _decision_api({
        "type": "choice",
        "name": "answer",
        "choice": "billing",
        "confidence": 0.93,
        "probabilities": [{"value": "billing", "probability": 0.95}, {"value": "technical", "probability": 0.05}],
    })
    router = Agent(
        "router",
        prompt="You route customer complaints.",
        config=OpenAIDecisionsConfig(api_key="test-key", http_client=api.client(), safety_identifier="user-1"),
        response_schema=Department,
    )

    reply = await router.ask("I was charged twice for my order.")

    assert await reply.content() is Department.BILLING
    result = reply.response
    assert (result.model, result.provider) == ("gpt-6-luna", "openai-decisions")
    assert result.metadata == {
        "choice": "billing",
        "confidence": 0.93,
        "probabilities": [{"value": "billing", "probability": 0.95}, {"value": "technical", "probability": 0.05}],
    }
    assert result.usage == Usage(
        prompt_tokens=30,
        completion_tokens=0,
        total_tokens=30,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        thinking_tokens=0,
    )

    [request] = api.requests
    assert (request.method, request.url.path) == ("POST", "/v1/decisions")
    assert api.body == IsPartialDict({
        "model": "gpt-6-luna",
        "safety_identifier": "user-1",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "I was charged twice for my order."}],
            }
        ],
        "questions": [
            {
                "type": "choice",
                "name": "answer",
                "instructions": "You route customer complaints.\n\nWhich department should handle this complaint?",
                "choices": [
                    {"value": "billing", "description": "Payments, invoices, and refunds."},
                    {"value": "technical", "description": "Problems using the product."},
                ],
            }
        ],
    })


@pytest.mark.asyncio
@pytest.mark.parametrize(("threshold", "expected"), [(0.5, True), (0.92, True), (0.95, False)])
async def test_agent_answers_yes_no_with_bool_schema(threshold: float, expected: bool) -> None:
    api = _decision_api({"type": "predicate", "name": "answer", "probability": 0.92})
    guard = Agent(
        "guard",
        config=OpenAIDecisionsConfig(
            api_key="test-key",
            http_client=api.client(),
            boolean_threshold=threshold,
        ),
        response_schema=ResponseSchema(bool, description="Is the customer asking for a refund?"),
    )

    reply = await guard.ask("You billed me twice. I want that money back.")

    assert await reply.content() is expected
    result = reply.response
    assert result.metadata == {"probability": 0.92}
    body = api.body
    assert "safety_identifier" not in body
    assert body == IsPartialDict({
        "questions": [{"type": "predicate", "name": "answer", "instructions": "Is the customer asking for a refund?"}]
    })


@pytest.mark.asyncio
async def test_question_instructions_inputs_follow_the_prompt_on_the_wire() -> None:
    api = _decision_api({"type": "predicate", "name": "answer", "probability": 0.92})
    guard = Agent(
        "guard",
        prompt="Is the customer asking for a refund?",
        config=OpenAIDecisionsConfig(
            api_key="test-key",
            http_client=api.client(),
            question_instructions=[
                ImageInput(data=b"hi", media_type="image/png"),
                DataInput({"tenant": "acme"}),
            ],
        ),
        response_schema=ResponseSchema(bool, description="Is this a refund request?"),
    )

    reply = await guard.ask("You billed me twice. I want that money back.")

    assert await reply.content() is True
    assert api.body == IsPartialDict({
        "questions": [
            {
                "type": "predicate",
                "name": "answer",
                "instructions": [
                    {"type": "input_text", "text": "Is the customer asking for a refund?"},
                    {"type": "input_image", "image_url": "data:image/png;base64,aGk="},
                    {"type": "input_text", "text": '{"tenant":"acme"}'},
                    # The schema description still reaches the model, as a trailing text part.
                    {"type": "input_text", "text": "Is this a refund request?"},
                ],
            }
        ]
    })


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("instructions", "expected"),
    [
        ("", "Is the sky blue?"),
        ([], "Is the sky blue?"),
        ("Answer for a clear day.", "Is the sky blue?\n\nAnswer for a clear day."),
    ],
)
async def test_question_instructions_follow_the_prompt(instructions: str | list[str], expected: str) -> None:
    api = _decision_api({"type": "predicate", "name": "answer", "probability": 0.9})
    guard = Agent(
        "guard",
        prompt="Is the sky blue?",
        config=OpenAIDecisionsConfig(
            api_key="test-key",
            http_client=api.client(),
            question_instructions=instructions,
        ),
        response_schema=ResponseSchema(bool),
    )

    reply = await guard.ask("go")
    assert await reply.content() is True
    assert api.body == IsPartialDict({"questions": [{"type": "predicate", "name": "answer", "instructions": expected}]})


@pytest.mark.asyncio
async def test_refusal_raises() -> None:
    api = _decision_api({"type": "refusal", "name": "answer"})
    guard = Agent(
        "guard",
        config=OpenAIDecisionsConfig(api_key="test-key", http_client=api.client()),
        response_schema=ResponseSchema(bool, description="Is this harmful?"),
    )

    with pytest.raises(DecisionRefusedError):
        await guard.ask("...")


@pytest.mark.asyncio
async def test_tools_are_rejected_before_the_request() -> None:
    api = MockAPI()
    agent = Agent(
        "router",
        prompt="Route it.",
        config=OpenAIDecisionsConfig(api_key="test-key", http_client=api.client()),
        response_schema=Department,
        tools=[lookup],
    )

    with pytest.raises(UnsupportedToolError, match="openai-decisions"):
        await agent.ask("hi")
    assert api.requests == []


@pytest.mark.asyncio
async def test_agent_asks_every_field_of_a_class_in_one_request() -> None:
    api = _decision_api(*_triage_answers())
    triage = Agent(
        "triage",
        prompt="You triage support tickets.",
        config=OpenAIDecisionsConfig(api_key="test-key", http_client=api.client()),
        response_schema=Triage,
    )

    reply = await triage.ask("I was charged twice for my order.")

    assert await reply.content() == Triage(is_spam=False, department=Department.BILLING, urgency=Urgency.LOW)
    result = reply.response
    assert result.metadata == {
        "is_spam": {"probability": 0.03},
        "department": {
            "choice": "billing",
            "confidence": 0.74,
            "probabilities": [{"value": "billing", "probability": 0.8}, {"value": "technical", "probability": 0.2}],
        },
        "urgency": {
            "score": 0.2,
            "confidence": 0.8,
            "probabilities": [
                {"value": 0, "label": "Low", "probability": 0.8},
                {"value": 1, "label": "High", "probability": 0.2},
            ],
        },
    }
    assert api.body == IsPartialDict({
        "questions": [
            {
                "type": "predicate",
                "name": "is_spam",
                "instructions": "You triage support tickets.\n\nIs this message spam?",
            },
            {
                "type": "choice",
                "name": "department",
                "instructions": "You triage support tickets.\n\nWhich department should handle this complaint?",
                "choices": [
                    {"value": "billing", "description": "Payments, invoices, and refunds."},
                    {"value": "technical", "description": "Problems using the product."},
                ],
            },
            {
                "type": "score",
                "name": "urgency",
                "instructions": "You triage support tickets.\n\nHow urgent is this ticket?",
                "levels": [{"label": "Low"}, {"label": "High"}],
            },
        ]
    })


@pytest.mark.asyncio
async def test_missing_field_identifies_unanswered_question() -> None:
    is_spam, _, urgency = _triage_answers()
    api = _decision_api(urgency, is_spam)
    async with api.client() as http:
        triage = Agent(
            "triage", config=OpenAIDecisionsConfig(api_key="test-key", http_client=http), response_schema=Triage
        )
        with pytest.raises(ValueError, match="no answer for question 'department'"):
            await triage.ask("I was charged twice for my order.")
    assert len(api.requests) == 1


@pytest.mark.asyncio
async def test_refusal_of_one_field_fails_the_whole_reply() -> None:
    is_spam, department, _ = _triage_answers()
    api = _decision_api(is_spam, department, {"type": "refusal", "name": "urgency"})
    triage = Agent(
        "triage",
        prompt="You triage support tickets.",
        config=OpenAIDecisionsConfig(api_key="test-key", http_client=api.client()),
        response_schema=Triage,
    )

    with pytest.raises(DecisionRefusedError) as refused:
        await triage.ask("I was charged twice for my order.")

    assert refused.value.name == "urgency"


@pytest.mark.asyncio
async def test_option_descriptions_apply_only_to_a_single_question() -> None:
    api = MockAPI()
    triage = Agent(
        "triage",
        prompt="You triage support tickets.",
        config=OpenAIDecisionsConfig(
            api_key="test-key",
            http_client=api.client(),
            descriptions={"billing": "Money."},
        ),
        response_schema=Triage,
    )

    with pytest.raises(ValueError, match="single-question"):
        await triage.ask("I was charged twice for my order.")

    assert api.requests == []


@pytest.mark.asyncio
async def test_more_fields_than_one_request_takes_are_rejected() -> None:
    api = MockAPI()
    checklist = make_dataclass("Checklist", [(f"q{i}", Annotated[bool, Question(f"Check {i}?")]) for i in range(401)])
    agent = Agent(
        "checklist",
        config=OpenAIDecisionsConfig(api_key="test-key", http_client=api.client()),
        response_schema=checklist,
    )

    with pytest.raises(UnsupportedResponseSchemaError, match="at most 400 questions"):
        await agent.ask("I was charged twice for my order.")

    assert api.requests == []
