# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict
from mistralai.client.models import AssistantMessage, ChatCompletionChoice
from pydantic import BaseModel

from ag2 import Context
from ag2.config import MistralConfig
from ag2.config.mistral.mappers import response_proto_to_format
from ag2.response import PromptedSchema, ResponseSchema
from test.config.mistral._helpers import Exchange, complete, completion


class Verdict(BaseModel):
    """A verdict."""

    answer: str
    score: int


class Review(BaseModel):
    verdict: Verdict


def test_no_schema_returns_none() -> None:
    assert response_proto_to_format(None) is None


def test_nested_objects_get_additional_properties_false() -> None:
    result = response_proto_to_format(ResponseSchema(Review))

    assert result is not None
    assert result.model_dump(by_alias=True) == IsPartialDict({
        "json_schema": IsPartialDict({
            "schema": IsPartialDict({
                "additionalProperties": False,
                "$defs": {"Verdict": IsPartialDict({"type": "object", "additionalProperties": False})},
            }),
        }),
    })


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf", "allOf"])
def test_strict_object_items_in_composite_schema(keyword: str) -> None:
    schema = ResponseSchema.from_schema({"type": "array", "items": {keyword: [{"type": "object"}]}}, name="results")

    result = response_proto_to_format(schema)

    assert result is not None
    assert result.model_dump(by_alias=True) == IsPartialDict({
        "json_schema": IsPartialDict({
            "schema": {"type": "array", "items": {keyword: [{"type": "object", "additionalProperties": False}]}},
        }),
    })
    assert schema.json_schema == {"type": "array", "items": {keyword: [{"type": "object"}]}}


@pytest.mark.asyncio
class TestStructuredOutput:
    async def test_native_schema_on_the_wire(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context
    ) -> None:
        schema = ResponseSchema(Verdict)
        message = AssistantMessage(content='{"answer":"yes","score":9}')
        exchange.responses.append(completion(ChatCompletionChoice(index=0, message=message, finish_reason="stop")))

        response, _ = await complete(mistral_config, context, response_schema=schema)

        [request] = exchange.requests
        assert json.loads(request.content) == IsPartialDict({
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "Verdict",
                    "description": "A verdict.",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "answer": {"title": "Answer", "type": "string"},
                            "score": {"title": "Score", "type": "integer"},
                        },
                        "required": ["answer", "score"],
                    },
                },
            },
        })
        assert response.content is not None
        assert await schema.validate(response.content, context) == Verdict(answer="yes", score=9)

    async def test_prompted_schema_appends_instructions_instead_of_native_format(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context
    ) -> None:
        context.prompt.append("Be brief.")
        schema = PromptedSchema(Verdict)
        exchange.responses.append(completion())

        await complete(mistral_config, context, response_schema=schema)

        [request] = exchange.requests
        assert json.loads(request.content) == {
            "model": "mistral-small-latest",
            "stream": False,
            "messages": [
                {"role": "system", "content": f"Be brief.\n{schema.system_prompt}"},
                {"role": "user", "content": "hello"},
            ],
        }
        assert context.prompt == ["Be brief."]
