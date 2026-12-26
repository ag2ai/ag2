# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass
from typing import Annotated, TypeVar

import pytest
from dirty_equals import IsPartialDict
from google.genai import types
from pydantic import BaseModel, Field

from ag2 import Agent, ResponseSchema
from ag2.config.gemini.mappers import response_proto_to_config
from ag2.response import PromptedSchema, ResponseProto

from ._helpers import GeminiAPI, candidate


@dataclass
class User:
    name: str
    age: int


class Item(BaseModel):
    name: str
    price: float


class Bounded(BaseModel):
    value: Annotated[int, Field(ge=0, le=100)]


T = TypeVar("T")


async def _check_schema(
    api: GeminiAPI, schema: ResponseProto[T], body: str, expected: T, json_schema: dict[str, object]
) -> None:
    api.reply(candidate(types.Part(text=body)))
    agent = Agent("schema", config=api.config, response_schema=schema)
    reply = await agent.ask("Answer")
    assert await reply.content() == expected
    [request] = api.requests
    assert json.loads(request.content) == IsPartialDict({
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": json_schema,
        }
    })


def test_no_schema_omits_native_config() -> None:
    assert response_proto_to_config(None) == {}
    assert response_proto_to_config(ResponseSchema(str)) == {}


@pytest.mark.asyncio
class TestResponseSchema:
    @pytest.mark.parametrize(
        ("schema", "value", "inner"),
        [
            (ResponseSchema(int, name="IntSchema"), 4, {"type": "integer"}),
            (ResponseSchema(float, name="FloatSchema"), 2.5, {"type": "number"}),
            (ResponseSchema(bool, name="BoolSchema"), True, {"type": "boolean"}),
            (
                ResponseSchema(int | str, name="IntOrStr"),
                "answer",
                {"anyOf": [{"type": "integer"}, {"type": "string"}]},
            ),
        ],
        ids=["int", "float", "bool", "union"],
    )
    async def test_embedded_value(
        self, api: GeminiAPI, schema: ResponseSchema[T], value: T, inner: dict[str, object]
    ) -> None:
        await _check_schema(
            api,
            schema,
            json.dumps({"data": value}),
            value,
            {
                "type": "object",
                "title": "ResponseSchema",
                "required": ["data"],
                "properties": {
                    "data": {"description": 'Response with a one-field JSON `"{"data":...}"`', "title": "Data", **inner}
                },
            },
        )

    async def test_dataclass(self, api: GeminiAPI) -> None:
        await _check_schema(
            api,
            ResponseSchema(User),
            '{"name":"Lee","age":30}',
            User("Lee", 30),
            {
                "type": "object",
                "required": ["name", "age"],
                "properties": {"name": {"title": "Name", "type": "string"}, "age": {"title": "Age", "type": "integer"}},
            },
        )

    async def test_pydantic_model(self, api: GeminiAPI) -> None:
        await _check_schema(
            api,
            ResponseSchema(Item),
            '{"name":"pen","price":1.25}',
            Item(name="pen", price=1.25),
            {
                "type": "object",
                "required": ["name", "price"],
                "properties": {
                    "name": {"title": "Name", "type": "string"},
                    "price": {"title": "Price", "type": "number"},
                },
            },
        )

    async def test_field_constraints(self, api: GeminiAPI) -> None:
        await _check_schema(
            api,
            ResponseSchema(Bounded),
            '{"value":42}',
            Bounded(value=42),
            {
                "type": "object",
                "required": ["value"],
                "properties": {"value": {"title": "Value", "type": "integer", "minimum": 0, "maximum": 100}},
            },
        )

    async def test_prompted_schema_appends_instructions_instead_of_native_config(self, api: GeminiAPI) -> None:
        api.reply(candidate(types.Part(text='{"value":42}')))
        agent = Agent(
            "schema",
            config=api.config,
            prompt="Answer.",
            response_schema=PromptedSchema(Bounded, prompt_template="Return JSON."),
        )
        reply = await agent.ask("Hello")
        assert await reply.content() == Bounded(value=42)
        [request] = api.requests
        assert json.loads(request.content) == IsPartialDict({
            "systemInstruction": {"parts": [{"text": "Answer.\nReturn JSON."}], "role": "user"},
            "generationConfig": {},
        })
