# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict
from pydantic import BaseModel
from zai.types.chat.chat_completion import CompletionMessage

from ag2 import Context
from ag2.config import ZAIConfig
from ag2.config.zai.mappers import response_proto_to_format, schema_instruction
from ag2.response import PromptedSchema, ResponseProto, ResponseSchema
from test.config.zai._helpers import Exchange, complete, completion


class Verdict(BaseModel):
    answer: str
    confidence: float


class Nested(BaseModel):
    verdict: Verdict | None
    tags: list[str]


@pytest.mark.parametrize(
    "schema",
    [
        None,
        ResponseSchema(str),
        PromptedSchema(ResponseSchema.from_schema(Verdict.model_json_schema(), name="Verdict")),
    ],
    ids=["absent", "plain-text", "prompted"],
)
def test_no_native_format_or_duplicate_instruction(schema: ResponseProto[str] | None) -> None:
    assert response_proto_to_format(schema) is None
    assert schema_instruction(schema) is None


def test_schema_instruction_closes_nested_objects() -> None:
    schema = ResponseSchema.from_schema(Nested.model_json_schema(), name="Nested")
    instruction = schema_instruction(schema)

    assert instruction is not None
    _, body, _ = instruction.split("```")
    assert json.loads(body.removeprefix("json")) == {
        "title": "Nested",
        "$defs": {"Verdict": {**Verdict.model_json_schema(), "additionalProperties": False}},
        "type": "object",
        "properties": {
            "verdict": {"anyOf": [{"$ref": "#/$defs/Verdict"}, {"type": "null"}]},
            "tags": {"items": {"type": "string"}, "title": "Tags", "type": "array"},
        },
        "required": ["verdict", "tags"],
        "additionalProperties": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("prompted", [False, True], ids=["native-json-mode", "custom-prompt"])
async def test_schema_in_request_and_reply(
    zai_config: ZAIConfig, exchange: Exchange, context: Context, prompted: bool
) -> None:
    context.prompt.append("You are helpful.")
    schema = (
        PromptedSchema(Verdict, prompt_template="Use this schema: {schema}") if prompted else ResponseSchema(Verdict)
    )
    answer = '{"answer":"yes","confidence":0.9}'
    exchange.responses.append(completion(CompletionMessage(role="assistant", content=answer)))

    response = await complete(zai_config, context, response_schema=schema)

    assert response.content == answer
    assert await schema.validate(response.content, context) == Verdict(answer="yes", confidence=0.9)
    [request] = exchange.requests
    if prompted:
        instruction = schema.system_prompt
        assert instruction is not None and '"answer"' in instruction
    else:
        assert schema.json_schema is not None
        expected = json.dumps({**schema.json_schema, "additionalProperties": False}, indent=2)
        instruction = (
            "You must respond with valid JSON that conforms to the following JSON schema:\n"
            f"```json\n{expected}\n```\n"
            "Respond with only the JSON object — no markdown code fences, no commentary."
        )
    assert json.loads(request.content) == IsPartialDict({
        "response_format": None if prompted else {"type": "json_object"},
        "messages": [
            {"role": "system", "content": f"You are helpful.\n{instruction}"},
            {"role": "user", "content": "hello"},
        ],
    })
    assert context.prompt == ["You are helpful."]
