# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from enum import Enum, IntEnum
from typing import TypeVar

import pytest
from fast_depends.pydantic import PydanticSerializer
from typesafe_sdk import (
    Box,
    BoxAnswer,
    BoxCoordinates,
    Choice,
    ChoiceAnswer,
    Noul,
    NoulAnswer,
    Score,
    ScoreAnswer,
)
from typesafe_sdk import Usage as TypeSafeUsage

from ag2.compact import CompactionSummary
from ag2.config.typesafe.mappers import (
    BoundingBox,
    UnsupportedResponseSchemaError,
    answer_metadata,
    answer_to_content,
    convert_state,
    normalize_usage,
    response_proto_to_question,
)
from ag2.events import (
    BaseEvent,
    DataInput,
    FileIdInput,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
)
from ag2.exceptions import UnsupportedInputError
from ag2.response import PromptedSchema, ResponseProto, ResponseSchema

T = TypeVar("T")


class Department(Enum):
    """Which team should handle this ticket?"""

    BILLING = "billing"
    """Payments, invoicing, refunds."""
    TECHNICAL = "technical"


class Severity(IntEnum):
    LOW = 0
    """Cosmetic."""
    MEDIUM = 1
    """Degraded."""
    HIGH = 2
    """Outage."""


class Undocumented(IntEnum):
    LOW = 0
    HIGH = 1


class OneBased(IntEnum):
    LOW = 1
    """Cosmetic."""
    HIGH = 2
    """Outage."""


@pytest.mark.parametrize(
    "instructions, criteria, expected",
    [
        ("Is this about billing?", None, Noul(instructions="Is this about billing?")),
        (
            None,
            {"true": "Billing issue", "false": "Anything else"},
            Noul(criteria={"true": "Billing issue", "false": "Anything else"}),
        ),
        (None, {"true": "Billing issue"}, Noul(criteria={"true": "Billing issue", "false": None})),
        (None, {"false": "Anything else"}, Noul(criteria={"true": None, "false": "Anything else"})),
        ("Triage.", {"true": "Billing issue"}, Noul(instructions="Triage.", criteria={"true": "Billing issue"})),
        ("Triage.", {"false": "Anything else"}, Noul(instructions="Triage.", criteria={"false": "Anything else"})),
    ],
    ids=["prompt", "both", "true-only", "false-only", "prompt-and-true", "prompt-and-false"],
)
def test_bool_maps_to_noul(instructions: str | None, criteria: dict[str, str] | None, expected: Noul) -> None:
    assert response_proto_to_question(ResponseSchema(bool), instructions=instructions, criteria=criteria) == expected


def test_bool_needs_a_question() -> None:
    with pytest.raises(ValueError, match="yes/no question needs asking"):
        response_proto_to_question(ResponseSchema(bool), instructions=None)


def test_explicit_description_is_the_question() -> None:
    schema = ResponseSchema(bool, description="Was 'good' mentioned?")

    assert response_proto_to_question(schema, instructions="You read chat messages.") == Noul(
        instructions="You read chat messages.\n\nWas 'good' mentioned?"
    )


def test_bool_threshold() -> None:
    schema = ResponseSchema(bool)
    answer = NoulAnswer(type="noul", noul=0.6)

    assert json.loads(answer_to_content(schema, answer)) == {"data": True}
    assert json.loads(answer_to_content(schema, answer, boolean_threshold=0.6)) == {"data": True}
    assert json.loads(answer_to_content(schema, answer, boolean_threshold=0.7)) == {"data": False}


def test_unembedded_bool_returns_bare_json() -> None:
    assert answer_to_content(ResponseSchema(bool, embed=False), NoulAnswer(type="noul", noul=0.2)) == "false"


def test_probability_float_maps_to_raw_noul() -> None:
    schema = ResponseSchema.from_schema(
        {"type": "number", "minimum": 0, "maximum": 1}, name="p", description="How likely is churn?"
    )

    assert response_proto_to_question(schema, instructions=None) == Noul(instructions="How likely is churn?")
    assert answer_to_content(schema, NoulAnswer(type="noul", noul=0.25)) == "0.25"


def test_string_literal_maps_to_choice() -> None:
    schema = ResponseSchema.from_schema({"enum": ["calm", "angry"], "type": "string"}, name="tone")

    question = response_proto_to_question(schema, instructions=None, criteria={"angry": "Hostile or upset"})

    assert question == Choice(criteria={"calm": None, "angry": "Hostile or upset"})


@pytest.mark.parametrize("embed", [True, False], ids=["embedded", "unembedded"])
@pytest.mark.parametrize(
    "instructions, expected_instructions",
    [
        (None, "Which team should handle this ticket?"),
        ("You triage support tickets.", "You triage support tickets.\n\nWhich team should handle this ticket?"),
    ],
    ids=["without-prompt", "with-prompt"],
)
def test_enum_maps_to_choice(embed: bool, instructions: str | None, expected_instructions: str) -> None:
    schema = ResponseSchema(Department, embed=embed)
    answer = ChoiceAnswer(
        type="choice", choice="technical", confidence=0.9, probabilities={"billing": 0.1, "technical": 0.9}
    )

    assert response_proto_to_question(schema, instructions=instructions) == Choice(
        instructions=expected_instructions,
        criteria={"billing": "Payments, invoicing, refunds.", "technical": None},
    )
    assert json.loads(answer_to_content(schema, answer)) == ({"data": "technical"} if embed else "technical")


def test_int_enum_maps_to_score_and_snaps_to_nearest_level() -> None:
    schema = ResponseSchema(Severity)
    answer = ScoreAnswer(
        type="score",
        score=1.6,
        confidence=0.7,
        legend={0: "Cosmetic.", 1: "Degraded.", 2: "Outage"},
        probabilities={0: 0.1, 1: 0.2, 2: 0.7},
    )

    assert response_proto_to_question(schema, instructions=None, criteria={"2": "Outage"}) == Score(
        criteria=["Cosmetic.", "Degraded.", "Outage"]
    )
    assert json.loads(answer_to_content(schema, answer)) == {"data": 2}


@pytest.mark.parametrize(
    "schema, criteria",
    [
        pytest.param(ResponseSchema(Undocumented), None, id="undocumented"),
        pytest.param(ResponseSchema(OneBased), None, id="not-from-zero"),
        pytest.param(
            ResponseSchema.from_schema({"enum": list(range(11)), "type": "integer"}, name="big"),
            {str(i): f"level {i}" for i in range(11)},
            id="11-levels",
        ),
    ],
)
def test_invalid_rubrics_are_rejected(schema: ResponseProto[T], criteria: dict[str, str] | None) -> None:
    with pytest.raises(UnsupportedResponseSchemaError, match="2-10 levels numbered from 0"):
        response_proto_to_question(schema, instructions=None, criteria=criteria)


def test_enum_without_source_has_undescribed_options() -> None:
    tone = Enum("tone", {"CALM": "calm", "ANGRY": "angry"})

    question = response_proto_to_question(ResponseSchema(tone), instructions="What is the tone?")

    assert question == Choice(instructions="What is the tone?", criteria={"calm": None, "angry": None})


def test_undocumented_rubric_accepts_criteria() -> None:
    question = response_proto_to_question(
        ResponseSchema(Undocumented), instructions=None, criteria={"0": "Cosmetic.", "1": "Outage."}
    )

    assert question == Score(criteria=["Cosmetic.", "Outage."])


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(None, id="no schema"),
        pytest.param(ResponseSchema(str), id="str"),
        pytest.param(ResponseSchema(int), id="int"),
        pytest.param(PromptedSchema(Department), id="prompted"),
        pytest.param(ResponseSchema.from_schema({"enum": [True], "type": "boolean"}, name="yes"), id="Literal[True]"),
    ],
)
def test_non_decision_schemas_are_rejected(schema: ResponseProto[T] | None) -> None:
    with pytest.raises(UnsupportedResponseSchemaError, match="decision-only"):
        response_proto_to_question(schema, instructions=None)


def test_convert_state_serialises_history() -> None:
    state = convert_state(
        [
            ModelRequest([TextInput("I was charged twice.")]),
            ModelResponse(ModelMessage("billing")),
            ModelResponse(),
            ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="lookup", result=ToolResult("paid", "refunded"))]),
            CompactionSummary(summary="The customer was refunded.", event_count=3),
            ModelRequest([DataInput({"order": 42})]),
        ],
        PydanticSerializer(),
    )

    assert state == [
        {"role": "user", "content": "I was charged twice."},
        {"role": "assistant", "content": "billing"},
        {"role": "tool", "content": ["paid", "refunded"]},
        {"role": "user", "content": "[Summary of earlier conversation]\nThe customer was refunded."},
        {"role": "user", "content": {"order": 42}},
    ]


@pytest.mark.parametrize(
    "prompt, description, expected",
    [
        ("The dog", None, Box(instructions="The dog")),
        ("The dog", "Include the leash.", Box(instructions="The dog\n\nInclude the leash.")),
        (None, None, Box()),
    ],
    ids=["prompt", "description-follows-prompt", "ignore-docstring"],
)
def test_bounding_box_instructions(prompt: str | None, description: str | None, expected: Box) -> None:
    schema = ResponseSchema(BoundingBox, description=description)

    assert response_proto_to_question(schema, instructions=prompt) == expected


def test_bounding_box_answer_is_the_schema_json() -> None:
    schema = ResponseSchema(BoundingBox)
    answer = BoxAnswer(box=BoxCoordinates(top=0.2, bottom=0.66, left=0.19, right=0.68), confidence=0.9)

    content = answer_to_content(schema, answer)

    assert BoundingBox.model_validate_json(content) == BoundingBox(top=0.2, bottom=0.66, left=0.19, right=0.68)
    assert answer_metadata(answer) == {
        "box": {"top": 0.2, "bottom": 0.66, "left": 0.19, "right": 0.68},
        "confidence": 0.9,
    }


def test_convert_state_rejects_files() -> None:
    with pytest.raises(UnsupportedInputError, match="FileIdInput"):
        convert_state([ModelRequest([FileIdInput("file_1")])], PydanticSerializer())


def test_answer_metadata() -> None:
    answer = ChoiceAnswer(type="choice", choice="calm", confidence=0.8, probabilities={"calm": 0.8, "angry": 0.2})

    assert answer_metadata(answer) == {
        "choice": "calm",
        "confidence": 0.8,
        "probabilities": {"calm": 0.8, "angry": 0.2},
    }


@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            TypeSafeUsage(input_tokens=12, output_tokens=3),
            Usage(prompt_tokens=12, completion_tokens=3, total_tokens=15),
        ),
        (
            TypeSafeUsage(input_tokens=12, output_tokens=0),
            Usage(prompt_tokens=12, completion_tokens=0, total_tokens=12),
        ),
        (TypeSafeUsage(input_tokens=12), Usage(prompt_tokens=12, total_tokens=12)),
        (TypeSafeUsage(output_tokens=0), Usage(completion_tokens=0, total_tokens=0)),
        (TypeSafeUsage(), Usage()),
    ],
    ids=["both", "zero-output", "input-only", "zero-only", "unreported"],
)
def test_normalize_usage(raw: TypeSafeUsage, expected: Usage) -> None:
    assert normalize_usage(raw) == expected


def test_final_tool_history_replays_each_result_once(final_turn_history: list[BaseEvent]) -> None:
    """A ``final=True`` turn replays both results of its batch exactly once."""
    assert convert_state(final_turn_history, PydanticSerializer()) == [
        {"role": "user", "content": "first turn"},
        {"role": "tool", "content": "sent"},
        {"role": "tool", "content": "lookup result"},
        {"role": "assistant", "content": "sent"},
        {"role": "user", "content": "second turn"},
        {"role": "assistant", "content": "second reply"},
    ]
