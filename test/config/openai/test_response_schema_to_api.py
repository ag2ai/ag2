# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Annotated, TypeVar

import httpx2
import pytest
from dirty_equals import IsPartialDict
from pydantic import BaseModel, Field

from ag2 import Context
from ag2.config import OpenAICompletionsConfig, OpenAIResponsesConfig
from ag2.config.openai.mappers import response_proto_to_schema, response_proto_to_text_config
from ag2.events import ModelMessage
from ag2.response import PromptedSchema, ResponseProto, ResponseSchema

from ._helpers import MockAPI, ask_client, chat_config, completion, message, response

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


class Inner(BaseModel):
    text: str
    options: list[str] = Field(default_factory=list)


class Outer(BaseModel):
    title: str = ""
    items: list[Inner] = Field(default_factory=list)


def _embedded(inner: dict[str, object]) -> dict[str, object]:
    return {
        "properties": {
            "data": {"description": 'Response with a one-field JSON `"{"data":...}"`', "title": "Data", **inner}
        },
        "required": ["data"],
        "title": "ResponseSchema",
        "type": "object",
        "additionalProperties": False,
    }


async def _check_formats(
    context: Context,
    schema: ResponseProto[T],
    *,
    name: str,
    expected: dict[str, object] | IsPartialDict,
    description: str | None = None,
) -> None:
    # The same strict schema travels inside different envelopes on the two endpoints.
    fields: dict[str, object] = {"name": name, "strict": True, "schema": expected}
    if description is not None:
        fields["description"] = description
    api = MockAPI(httpx2.Response(200, json=completion()), httpx2.Response(200, json=response(message("ok"))))
    async with api.client() as http:
        chat = OpenAICompletionsConfig(model="gpt-5", api_key="test", http_client=http)
        responses = OpenAIResponsesConfig(model="gpt-5", api_key="test", http_client=http)
        for model in (chat, responses):
            result = await ask_client(model.create(), context, response_schema=schema)
            assert result.message == ModelMessage("ok")
    assert api.bodies == [
        IsPartialDict({"response_format": {"type": "json_schema", "json_schema": fields}}),
        IsPartialDict({"text": {"format": {"type": "json_schema", **fields}}}),
    ]


def test_none_returns_none() -> None:
    assert response_proto_to_schema(None) is None
    assert response_proto_to_text_config(None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [True, False])
async def test_prompted_schema_appends_instructions_instead_of_native_format(context: Context, chat: bool) -> None:
    context.prompt.append("Answer briefly.")
    schema = PromptedSchema(int, prompt_template="Return JSON.")
    api = MockAPI(httpx2.Response(200, json=completion() if chat else response(message("ok"))))
    model = chat_config(api) if chat else OpenAIResponsesConfig(model="gpt-5", api_key="test", http_client=api.client())
    await ask_client(model.create(), context, response_schema=schema)
    prompt = "Answer briefly.\nReturn JSON."
    assert context.prompt == ["Answer briefly."]
    if chat:
        assert api.body == IsPartialDict({
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": "go"}]
        })
        assert "response_format" not in api.body
    else:
        assert api.body == IsPartialDict({"instructions": prompt})
        assert "text" not in api.body


@pytest.mark.asyncio
class TestStrictSchema:
    @pytest.mark.parametrize("description", [None, "A measurement"])
    @pytest.mark.parametrize(
        ("primitive", "name", "kind"),
        [(int, "IntSchema", "integer"), (float, "FloatSchema", "number"), (bool, "BoolSchema", "boolean")],
    )
    async def test_primitives(
        self,
        context: Context,
        primitive: type[int] | type[float] | type[bool],
        name: str,
        kind: str,
        description: str | None,
    ) -> None:
        await _check_formats(
            context,
            ResponseSchema(primitive, name=name, description=description),
            name=name,
            description=description,
            expected=_embedded({"type": kind}),
        )

    async def test_union(self, context: Context) -> None:
        await _check_formats(
            context,
            ResponseSchema(int | str, name="IntOrStr", description="An ID or its label"),
            name="IntOrStr",
            description="An ID or its label",
            expected=_embedded({"anyOf": [{"type": "integer"}, {"type": "string"}]}),
        )

    async def test_tuple(self, context: Context) -> None:
        await _check_formats(
            context,
            ResponseSchema((int, float), name="Number", description="A number"),
            name="Number",
            description="A number",
            expected=_embedded({"anyOf": [{"type": "integer"}, {"type": "number"}]}),
        )

    async def test_dataclass_with_description(self, context: Context) -> None:
        await _check_formats(
            context,
            ResponseSchema(User, description="Custom desc"),
            name="User",
            description="Custom desc",
            expected={
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "age"],
                "properties": {"name": {"title": "Name", "type": "string"}, "age": {"title": "Age", "type": "integer"}},
            },
        )

    async def test_explicit_name_without_description(self, context: Context) -> None:
        await _check_formats(
            context,
            ResponseSchema(Item, name="CustomName"),
            name="CustomName",
            expected={
                "type": "object",
                "title": "Item",
                "additionalProperties": False,
                "required": ["name", "price"],
                "properties": {
                    "name": {"title": "Name", "type": "string"},
                    "price": {"title": "Price", "type": "number"},
                },
            },
        )

    async def test_field_constraints(self, context: Context) -> None:
        await _check_formats(
            context,
            ResponseSchema(Bounded),
            name="Bounded",
            expected={
                "type": "object",
                "additionalProperties": False,
                "required": ["value"],
                "properties": {"value": {"title": "Value", "type": "integer", "minimum": 0, "maximum": 100}},
            },
        )

    async def test_nested_defaults_are_required_and_objects_closed(self, context: Context) -> None:
        await _check_formats(
            context,
            ResponseSchema(Outer),
            name="Outer",
            expected=IsPartialDict({
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "items"],
                "$defs": {
                    "Inner": IsPartialDict({
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["text", "options"],
                    })
                },
                "properties": IsPartialDict({
                    "items": IsPartialDict({"type": "array", "items": {"$ref": "#/$defs/Inner"}})
                }),
            }),
        )

    async def test_raw_object(self, context: Context) -> None:
        raw = {"type": "object", "properties": {"x": {"type": "integer"}}}
        schema = ResponseSchema.from_schema(raw, name="Custom", description="A custom schema")
        await _check_formats(
            context,
            schema,
            name="Custom",
            description="A custom schema",
            expected={**raw, "additionalProperties": False, "required": ["x"]},
        )
        assert raw == {"type": "object", "properties": {"x": {"type": "integer"}}}

    async def test_raw_primitive_stays_open(self, context: Context) -> None:
        await _check_formats(
            context,
            ResponseSchema.from_schema({"type": "string"}, name="Simple"),
            name="Simple",
            expected={"type": "string"},
        )
