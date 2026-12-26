# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping
from enum import Enum, IntEnum

import pytest
from dirty_equals import IsPartialDict
from fast_depends.library.serializer import SerializerProto
from openai.types import Decision
from openai.types.shared_params import DecisionInputJSON

from ag2.compact import CompactionSummary
from ag2.config.openai.decisions_mappers import (
    DecisionRefusedError,
    UnsupportedResponseSchemaError,
    answers_to_reply,
    convert_input,
    find_answer,
    normalize_usage,
    response_proto_to_questions,
)
from ag2.events import (
    BinaryInput,
    BinaryType,
    DataInput,
    FileIdInput,
    Input,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
    UrlInput,
    Usage,
)
from ag2.exceptions import UnsupportedInputError
from ag2.response import PromptedSchema, ResponseSchema
from ag2.response.schema import RawSchema

from ._helpers import decision_payload


class Department(Enum):
    """Which team should handle this ticket?"""

    BILLING = "billing"
    """Payments, invoicing, refunds."""
    TECHNICAL = "technical"
    """Bugs, outages, integrations."""


class Severity(IntEnum):
    COSMETIC = 0
    """Appearance only."""
    WORKAROUND_AVAILABLE = 1
    FULLY_BLOCKED = 2
    """No way to finish the task."""


class Gapped(IntEnum):
    LOW = 1
    HIGH = 2


def _decision(*answers: Mapping[str, object]) -> Decision:
    return Decision.model_validate(decision_payload(*answers, cached_tokens=4))


def _probability_schema() -> RawSchema:
    return ResponseSchema.from_schema(
        {"type": "number", "minimum": 0, "maximum": 1}, name="churn", description="How likely is churn?"
    )


class TestQuestion:
    @pytest.mark.parametrize("embed", [True, False], ids=["embedded", "unembedded"])
    @pytest.mark.parametrize(
        "instructions, expected_instructions",
        [
            (None, "Which team should handle this ticket?"),
            ("You triage tickets.", "You triage tickets.\n\nWhich team should handle this ticket?"),
        ],
        ids=["without-prompt", "with-prompt"],
    )
    def test_enum_is_a_choice_described_by_member_docstrings(
        self, serializer: SerializerProto, embed: bool, instructions: str | None, expected_instructions: str
    ) -> None:
        [question] = response_proto_to_questions(
            ResponseSchema(Department, embed=embed), instructions=instructions, serializer=serializer
        )

        assert question == {
            "type": "choice",
            "name": "answer",
            "instructions": expected_instructions,
            "choices": [
                {"value": "billing", "description": "Payments, invoicing, refunds."},
                {"value": "technical", "description": "Bugs, outages, integrations."},
            ],
        }

    def test_descriptions_outrank_docstrings(self, serializer: SerializerProto) -> None:
        [question] = response_proto_to_questions(
            ResponseSchema(Department),
            instructions=None,
            descriptions={"billing": "Money."},
            serializer=serializer,
        )

        assert question == IsPartialDict({
            "choices": [
                {"value": "billing", "description": "Money."},
                {"value": "technical", "description": "Bugs, outages, integrations."},
            ]
        })

    def test_inputs_become_parts_with_the_question_as_a_trailing_text_part(self, serializer: SerializerProto) -> None:
        [question] = response_proto_to_questions(
            ResponseSchema(Department),
            instructions=[
                "You triage tickets.",
                BinaryInput(b"hi", media_type="image/png", kind=BinaryType.IMAGE, vendor_metadata={"detail": "high"}),
                DataInput({"tenant": "acme"}),
            ],
            serializer=serializer,
        )

        assert question == {
            "type": "choice",
            "name": "answer",
            "instructions": [
                {"type": "input_text", "text": "You triage tickets."},
                {"type": "input_image", "image_url": "data:image/png;base64,aGk=", "detail": "high"},
                {"type": "input_text", "text": '{"tenant":"acme"}'},
                {"type": "input_text", "text": "Which team should handle this ticket?"},
            ],
            "choices": [
                {"value": "billing", "description": "Payments, invoicing, refunds."},
                {"value": "technical", "description": "Bugs, outages, integrations."},
            ],
        }

    def test_sdk_parts_pass_through_next_to_inputs(self, serializer: SerializerProto) -> None:
        [question] = response_proto_to_questions(
            ResponseSchema(bool, description="Is it?"),
            instructions=[
                DecisionInputJSON(type="input_json", data=dict[str, object | None](tenant="acme")),
                BinaryInput(b"hi", media_type="image/png", kind=BinaryType.IMAGE),
            ],
            serializer=serializer,
        )

        assert question["instructions"] == [
            {"type": "input_json", "data": {"tenant": "acme"}},
            {"type": "input_image", "image_url": "data:image/png;base64,aGk="},
            {"type": "input_text", "text": "Is it?"},
        ]

    def test_hosted_image_url_is_allowed_in_instructions(self, serializer: SerializerProto) -> None:
        [question] = response_proto_to_questions(
            ResponseSchema(bool, description="Is it?"),
            instructions=[UrlInput("https://x.test/y.png", kind=BinaryType.IMAGE)],
            serializer=serializer,
        )

        assert question["instructions"] == [
            {"type": "input_image", "image_url": "https://x.test/y.png"},
            {"type": "input_text", "text": "Is it?"},
        ]

    def test_unsupported_input_in_instructions_is_refused(self, serializer: SerializerProto) -> None:
        with pytest.raises(UnsupportedInputError):
            response_proto_to_questions(
                ResponseSchema(bool),
                instructions=[UrlInput("https://x.test/y.pdf", kind=BinaryType.DOCUMENT)],
                serializer=serializer,
            )

    def test_empty_inputs_without_a_question_are_refused(self, serializer: SerializerProto) -> None:
        with pytest.raises(ValueError, match="needs a question"):
            response_proto_to_questions(ResponseSchema(bool), instructions=[], serializer=serializer)

    def test_int_enum_is_a_score_labelled_by_member_names(self, serializer: SerializerProto) -> None:
        [question] = response_proto_to_questions(
            ResponseSchema(Severity, description="How severe is this issue?"),
            instructions=None,
            serializer=serializer,
        )

        assert question == {
            "type": "score",
            "name": "answer",
            "instructions": "How severe is this issue?",
            "levels": [
                {"label": "Cosmetic", "description": "Appearance only."},
                {"label": "Workaround available"},
                {"label": "Fully blocked", "description": "No way to finish the task."},
            ],
        }

    def test_score_levels_must_start_at_zero(self, serializer: SerializerProto) -> None:
        with pytest.raises(UnsupportedResponseSchemaError, match="numbered from 0"):
            response_proto_to_questions(
                ResponseSchema(Gapped, description="How bad?"), instructions=None, serializer=serializer
            )

    @pytest.mark.parametrize(
        "schema",
        [ResponseSchema(bool, description="Is this a refund request?"), _probability_schema()],
        ids=["bool", "probability"],
    )
    def test_bool_and_probability_are_predicates(
        self, serializer: SerializerProto, schema: ResponseSchema[bool] | RawSchema
    ) -> None:
        [question] = response_proto_to_questions(schema, instructions=None, serializer=serializer)

        assert question == {"type": "predicate", "name": "answer", "instructions": schema.description}

    @pytest.mark.parametrize("embed", [True, False], ids=["embedded", "unembedded"])
    def test_bool_docstring_is_not_a_question(self, serializer: SerializerProto, embed: bool) -> None:
        with pytest.raises(ValueError, match="needs a question"):
            response_proto_to_questions(ResponseSchema(bool, embed=embed), instructions=None, serializer=serializer)

    @pytest.mark.parametrize(
        "schema",
        [None, ResponseSchema(str), ResponseSchema(int), PromptedSchema(Department)],
        ids=["none", "str", "int", "prompted"],
    )
    def test_non_decision_schemas_are_rejected(
        self,
        serializer: SerializerProto,
        schema: ResponseSchema[str] | ResponseSchema[int] | PromptedSchema[Department] | None,
    ) -> None:
        with pytest.raises(UnsupportedResponseSchemaError):
            response_proto_to_questions(schema, instructions="Decide.", serializer=serializer)


class TestInput:
    def test_conversation_is_user_messages(self, serializer: SerializerProto) -> None:
        messages = [
            CompactionSummary(summary="Earlier, the user asked about pricing.", event_count=2),
            ModelRequest([TextInput("Charged twice."), DataInput({"order": 7})]),
            ModelResponse(message=ModelMessage("Sorry to hear that.")),
            ToolResultsEvent(results=[ToolResultEvent(parent_id="c1", name="lookup", result=ToolResult("paid"))]),
        ]

        assert convert_input(messages, serializer) == [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "[Summary of earlier conversation]\nEarlier, the user asked about pricing.",
                    }
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Charged twice."},
                    {"type": "input_text", "text": '{"order":7}'},
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "[Assistant]\nSorry to hear that."}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "[Tool result]"}, {"type": "input_text", "text": "paid"}],
            },
        ]

    def test_empty_assistant_turn_is_skipped(self, serializer: SerializerProto) -> None:
        assert convert_input([ModelResponse(message=ModelMessage(""))], serializer) == []

    def test_images_become_data_urls(self, serializer: SerializerProto) -> None:
        image = BinaryInput(
            b"\x89PNG", media_type="image/png", kind=BinaryType.IMAGE, vendor_metadata={"detail": "low"}
        )
        inline = UrlInput("data:image/png;base64,AAAA", kind=BinaryType.IMAGE)

        [message] = convert_input([ModelRequest([image, inline])], serializer)

        assert message["content"] == [
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw==", "detail": "low"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
        ]

    @pytest.mark.parametrize(
        "part",
        [
            UrlInput("https://example.com/a.png", kind=BinaryType.IMAGE),
            FileIdInput("file_1"),
            BinaryInput(b"%PDF", media_type="application/pdf", kind=BinaryType.DOCUMENT),
        ],
        ids=["hosted-url", "file-id", "document"],
    )
    def test_unsupported_parts_are_rejected(self, serializer: SerializerProto, part: Input) -> None:
        with pytest.raises(UnsupportedInputError, match="openai-decisions"):
            convert_input([ModelRequest([part])], serializer)


class TestAnswer:
    def test_bool_applies_threshold(self) -> None:
        decision = _decision({"type": "predicate", "name": "answer", "probability": 0.7})
        schema = ResponseSchema(bool, description="Refund?")

        assert answers_to_reply(schema, decision) == ('{"data": true}', {"probability": 0.7})
        assert answers_to_reply(schema, decision, boolean_threshold=0.8) == ('{"data": false}', {"probability": 0.7})

    def test_probability_is_raw(self) -> None:
        decision = _decision({"type": "predicate", "name": "answer", "probability": 0.25})

        assert answers_to_reply(_probability_schema(), decision) == ("0.25", {"probability": 0.25})

    def test_score_snaps_to_nearest_level(self) -> None:
        decision = _decision({
            "type": "score",
            "name": "answer",
            "score": 1.6,
            "confidence": 0.5,
            "probabilities": [
                {"value": 0, "label": "Cosmetic", "probability": 0.1},
                {"value": 1, "label": "Workaround available", "probability": 0.2},
                {"value": 2, "label": "Fully blocked", "probability": 0.7},
            ],
        })

        content, metadata = answers_to_reply(ResponseSchema(Severity), decision)

        assert json.loads(content) == {"data": 2}
        assert metadata == IsPartialDict({"score": 1.6})

    def test_refusal_raises(self) -> None:
        with pytest.raises(DecisionRefusedError, match="'answer'"):
            find_answer(_decision({"type": "refusal", "name": "answer"}))

    def test_missing_answer_among_several_raises(self) -> None:
        decision = _decision(
            {"type": "predicate", "name": "other", "probability": 0.1},
            {"type": "predicate", "name": "another", "probability": 0.2},
        )

        with pytest.raises(ValueError, match="no answer"):
            find_answer(decision)

    def test_unnamed_single_answer_is_used(self) -> None:
        decision = _decision({"type": "choice", "choice": "billing", "confidence": 1, "probabilities": []})

        assert answers_to_reply(ResponseSchema(Department), decision) == (
            '{"data": "billing"}',
            {"choice": "billing", "confidence": 1.0, "probabilities": []},
        )

    def test_usage(self) -> None:
        assert normalize_usage(_decision().usage) == Usage(
            prompt_tokens=30,
            completion_tokens=0,
            total_tokens=30,
            cache_read_input_tokens=4,
            cache_creation_input_tokens=0,
            thinking_tokens=0,
        )
