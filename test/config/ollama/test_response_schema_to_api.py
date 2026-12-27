# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass
from typing import Annotated, TypeVar

import pytest
from dirty_equals import IsPartialDict
from pydantic import BaseModel, Field

from ag2 import Context
from ag2.config import OllamaConfig
from ag2.config.ollama.mappers import response_proto_to_format
from ag2.response import PromptedSchema, ResponseSchema
from test.config.ollama._helpers import FakeOllama, ask, make_chunk

T = TypeVar("T")


@dataclass
class User:
    name: str
    age: int


class Item(BaseModel):
    name: str
    price: float


class Bounded(BaseModel):
    value: Annotated[int, Field(ge=0, le=100)]


@pytest.mark.parametrize("schema", [None, ResponseSchema(str)], ids=["unspecified", "plain-text"])
def test_no_format_for_plain_text(schema: ResponseSchema[str] | None) -> None:
    assert response_proto_to_format(schema) is None


@pytest.mark.asyncio
class TestStructuredOutput:
    @pytest.mark.parametrize(
        ("schema", "inner", "value"),
        [
            pytest.param(ResponseSchema(int, name="IntSchema"), {"type": "integer"}, 2, id="int"),
            pytest.param(ResponseSchema(float, name="FloatSchema"), {"type": "number"}, 0.75, id="float"),
            pytest.param(ResponseSchema(bool, name="BoolSchema"), {"type": "boolean"}, True, id="bool"),
            pytest.param(
                ResponseSchema(int | str, name="IntOrStr"),
                {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                "ok",
                id="union",
            ),
        ],
    )
    async def test_embedded_format(
        self,
        ollama: FakeOllama,
        ollama_config: OllamaConfig,
        context: Context,
        schema: ResponseSchema[T],
        inner: dict[str, object],
        value: T,
    ) -> None:
        ollama.chunks = [make_chunk(content=json.dumps({"data": value}), done=True)]

        result, _ = await ask(ollama_config, context, response_schema=schema)

        assert json.loads(ollama.request.content) == IsPartialDict({
            "format": {
                "type": "object",
                "title": "ResponseSchema",
                "properties": {
                    "data": {
                        "description": 'Response with a one-field JSON `"{"data":...}"`',
                        "title": "Data",
                        **inner,
                    }
                },
                "required": ["data"],
            }
        })
        assert result.content is not None
        assert await schema.validate(result.content, context) == value

    @pytest.mark.parametrize(
        ("schema", "properties", "reply", "expected"),
        [
            pytest.param(
                ResponseSchema(User),
                {"name": {"title": "Name", "type": "string"}, "age": {"title": "Age", "type": "integer"}},
                '{"name":"Pat","age":35}',
                User("Pat", 35),
                id="dataclass",
            ),
            pytest.param(
                ResponseSchema(Item),
                {"name": {"title": "Name", "type": "string"}, "price": {"title": "Price", "type": "number"}},
                '{"name":"apple","price":0.75}',
                Item(name="apple", price=0.75),
                id="pydantic",
            ),
            pytest.param(
                ResponseSchema(Bounded),
                {"value": {"title": "Value", "type": "integer", "minimum": 0, "maximum": 100}},
                '{"value":82}',
                Bounded(value=82),
                id="constraints",
            ),
        ],
    )
    async def test_object_format(
        self,
        ollama: FakeOllama,
        ollama_config: OllamaConfig,
        context: Context,
        schema: ResponseSchema[T],
        properties: dict[str, object],
        reply: str,
        expected: T,
    ) -> None:
        ollama.chunks = [make_chunk(content=reply, done=True)]

        result, _ = await ask(ollama_config, context, response_schema=schema)

        assert json.loads(ollama.request.content) == IsPartialDict({
            "messages": [{"role": "user", "content": "hello"}],
            "format": {"type": "object", "properties": properties, "required": list(properties)},
        })
        assert result.content is not None
        assert await schema.validate(result.content, context) == expected

    async def test_prompted_schema_appends_instructions_instead_of_format(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context
    ) -> None:
        schema = PromptedSchema(Bounded)
        context.prompt.append("Be brief.")
        ollama.chunks = [make_chunk(content='{"value":8}', done=True)]

        result, _ = await ask(ollama_config, context, response_schema=schema)

        assert json.loads(ollama.request.content) == {
            "model": "m1",
            "stream": False,
            "tools": [],
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "system", "content": schema.system_prompt},
                {"role": "user", "content": "hello"},
            ],
        }
        assert context.prompt == ["Be brief."]
        assert result.content is not None
        assert await schema.validate(result.content, context) == Bounded(value=8)
