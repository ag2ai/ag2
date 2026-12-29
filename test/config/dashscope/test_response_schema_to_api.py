# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass
from typing import Annotated, TypeVar

import pytest
from dirty_equals import IsPartialDict
from pydantic import BaseModel, Field

from ag2 import Agent
from ag2.config.dashscope.mappers import response_proto_to_format
from ag2.response import PromptedSchema, ResponseProto, ResponseSchema
from test.config.dashscope._helpers import payload, serve

T = TypeVar("T")


@dataclass
class User:
    """The structured response."""

    name: str
    age: int


class Item(BaseModel):
    name: str
    price: float
    quantity: Annotated[int, Field(ge=0, le=100)]


def _embedded_data_schema(inner: dict[str, object]) -> dict[str, object]:
    return {
        "properties": {
            "data": {
                "description": 'Response with a one-field JSON `"{"data":...}"`',
                "title": "Data",
                **inner,
            }
        },
        "required": ["data"],
        "title": "ResponseSchema",
        "type": "object",
    }


async def _check_native_schema(
    schema: ResponseProto[T], raw: str, expected: T, expected_schema: dict[str, object]
) -> None:
    async with serve(payload(raw)) as server:
        agent = Agent("extract", config=server.config(), response_schema=schema)
        reply = await agent.ask("Extract")

    assert await reply.content() == expected
    assert server.requests == [
        {
            "model": "qwen-vl-max",
            "input": {"messages": [{"role": "user", "content": "Extract"}]},
            "parameters": {
                "result_format": "message",
                "response_format": {"type": "json_schema", "json_schema": expected_schema},
            },
        }
    ]


@pytest.mark.asyncio
class TestNativeSchema:
    @pytest.mark.parametrize("description", [None, "A measurement"])
    @pytest.mark.parametrize(
        ("type_", "name", "kind", "value"),
        [
            pytest.param(int, "IntSchema", "integer", 7, id="int"),
            pytest.param(float, "FloatSchema", "number", 2.5, id="float"),
            pytest.param(bool, "BoolSchema", "boolean", True, id="bool"),
        ],
    )
    async def test_embedded_primitive(
        self,
        type_: type[int | float | bool],
        name: str,
        kind: str,
        value: int | float | bool,
        description: str | None,
    ) -> None:
        await _check_native_schema(
            ResponseSchema(type_, name=name, description=description),
            json.dumps({"data": value}),
            value,
            {
                "schema": _embedded_data_schema({"type": kind}),
                "name": name,
                **({"description": description} if description is not None else {}),
            },
        )

    async def test_embedded_union(self) -> None:
        await _check_native_schema(
            ResponseSchema(int | str, name="IntOrStr", description="An integer or a string"),
            '{"data": "code"}',
            "code",
            {
                "name": "IntOrStr",
                "description": "An integer or a string",
                "schema": _embedded_data_schema({"anyOf": [{"type": "integer"}, {"type": "string"}]}),
            },
        )

    @pytest.mark.parametrize("description", [None, "Custom description"])
    async def test_dataclass_description(self, description: str | None) -> None:
        await _check_native_schema(
            ResponseSchema(User, description=description),
            '{"name": "Sam", "age": 31}',
            User(name="Sam", age=31),
            {
                "name": "User",
                "description": description or "The structured response.",
                "schema": IsPartialDict({
                    "type": "object",
                    "properties": {
                        "name": {"title": "Name", "type": "string"},
                        "age": {"title": "Age", "type": "integer"},
                    },
                    "required": ["name", "age"],
                }),
            },
        )

    async def test_model_preserves_constraints_without_adding_a_description(self) -> None:
        await _check_native_schema(
            ResponseSchema(Item),
            '{"name": "Apple", "price": 1.5, "quantity": 2}',
            Item(name="Apple", price=1.5, quantity=2),
            {
                "name": "Item",
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"title": "Name", "type": "string"},
                        "price": {"title": "Price", "type": "number"},
                        "quantity": {"title": "Quantity", "type": "integer", "minimum": 0, "maximum": 100},
                    },
                    "required": ["name", "price", "quantity"],
                },
            },
        )


@pytest.mark.asyncio
async def test_prompted_schema_appends_instructions_instead_of_response_format() -> None:
    schema = PromptedSchema(int)
    async with serve(payload('{"data": 3}')) as server:
        agent = Agent("extract", config=server.config(), prompt="Be precise.", response_schema=schema)
        reply = await agent.ask("Count")

    assert await reply.content() == 3
    assert server.requests == [
        {
            "model": "qwen-vl-max",
            "input": {
                "messages": [
                    {"role": "system", "content": "Be precise."},
                    {"role": "system", "content": schema.system_prompt},
                    {"role": "user", "content": "Count"},
                ]
            },
            "parameters": {"result_format": "message"},
        }
    ]


def test_response_proto_to_format_none_returns_none() -> None:
    assert response_proto_to_format(None) is None


def test_raw_schema_from_schema_maps_correctly() -> None:
    raw = ResponseSchema.from_schema(
        {"type": "object", "properties": {"x": {"type": "integer"}}},
        name="Custom",
        description="A custom schema",
    )

    assert response_proto_to_format(raw) == {
        "type": "json_schema",
        "json_schema": {
            "schema": {"type": "object", "properties": {"x": {"type": "integer"}}},
            "name": "Custom",
            "description": "A custom schema",
        },
    }
