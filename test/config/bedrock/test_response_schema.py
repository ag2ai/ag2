# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Bedrock structured output uses the Converse outputConfig (native) mechanism."""

import pytest
from dirty_equals import IsJson, IsPartialDict
from pydantic import BaseModel

from ag2 import Agent, Context
from ag2.response import PromptedSchema, ResponseSchema
from test.config.bedrock._helpers import FakeBedrock, ask, make_converse_response, text_stream


class Verdict(BaseModel):
    answer: str
    confidence: float


class Nested(BaseModel):
    verdict: Verdict
    tags: list[str | None]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_plain_schema_sends_output_config(bedrock: FakeBedrock, streaming: bool) -> None:
    expected = Verdict(answer="yes", confidence=0.8)
    bedrock.response = make_converse_response([{"text": expected.model_dump_json()}])
    bedrock.stream_events = text_stream(expected.model_dump_json())
    agent = Agent("judge", config=bedrock.config(streaming=streaming), response_schema=Verdict)

    reply = await agent.ask("hello")

    assert await reply.content() == expected
    assert bedrock.body == {
        "messages": [{"role": "user", "content": [{"text": "hello"}]}],
        "outputConfig": {
            "textFormat": {
                "type": "json_schema",
                "structure": {
                    "jsonSchema": {
                        "name": "Verdict",
                        # Converse expects the schema serialized as a string
                        "schema": IsJson({
                            "type": "object",
                            "properties": {
                                "answer": {"title": "Answer", "type": "string"},
                                "confidence": {"title": "Confidence", "type": "number"},
                            },
                            "required": ["answer", "confidence"],
                            "additionalProperties": False,
                        }),
                    },
                },
            },
        },
    }


@pytest.mark.asyncio
async def test_nested_schema_closes_every_object(bedrock: FakeBedrock, context: Context) -> None:
    await ask(bedrock.config(), context, response_schema=ResponseSchema(Nested, description="A tagged verdict."))

    assert bedrock.body == IsPartialDict({
        "outputConfig": {
            "textFormat": {
                "type": "json_schema",
                "structure": {
                    "jsonSchema": {
                        "name": "Nested",
                        "description": "A tagged verdict.",
                        "schema": IsJson(
                            IsPartialDict({
                                "additionalProperties": False,
                                "$defs": {"Verdict": IsPartialDict({"additionalProperties": False})},
                                "properties": {
                                    "verdict": {"$ref": "#/$defs/Verdict"},
                                    "tags": {
                                        "title": "Tags",
                                        "type": "array",
                                        "items": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                    },
                                },
                            })
                        ),
                    },
                },
            },
        },
    })


@pytest.mark.asyncio
async def test_prompted_schema_goes_to_system_prompt(bedrock: FakeBedrock, context: Context) -> None:
    schema = PromptedSchema(Verdict)
    context.prompt.append("Judge carefully.")

    await ask(bedrock.config(), context, response_schema=schema)

    assert bedrock.body == {
        "messages": [{"role": "user", "content": [{"text": "hello"}]}],
        "system": [{"text": f"Judge carefully.\n{schema.system_prompt}"}],
    }
