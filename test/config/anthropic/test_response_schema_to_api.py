# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Annotated

import pytest
from dirty_equals import IsPartialDict
from pydantic import BaseModel, Field

from ag2.config.anthropic.mappers import response_proto_to_output_config
from ag2.response import PromptedSchema, ResponseSchema
from ag2.response.schema import RawSchema


@dataclass
class User:
    name: str
    age: int


class Item(BaseModel):
    name: str
    price: float
    quantity: Annotated[int, Field(ge=0, le=100)]


class Order(BaseModel):
    items: list[Item]


def test_absent_or_prompted_schema_omits_output_config() -> None:
    assert response_proto_to_output_config(None) is None
    assert response_proto_to_output_config(PromptedSchema(int)) is None


@pytest.mark.parametrize(
    "schema,inner",
    [
        pytest.param(ResponseSchema(int, name="IntSchema"), {"type": "integer"}, id="int"),
        pytest.param(ResponseSchema(float, name="FloatSchema"), {"type": "number"}, id="float"),
        pytest.param(ResponseSchema(bool, name="BoolSchema"), {"type": "boolean"}, id="bool"),
        pytest.param(
            ResponseSchema(int | str, name="IntOrStr"), {"anyOf": [{"type": "integer"}, {"type": "string"}]}, id="union"
        ),
        pytest.param(
            ResponseSchema((int, float), name="Number"),
            {"anyOf": [{"type": "integer"}, {"type": "number"}]},
            id="tuple",
        ),
    ],
)
def test_embedded_data_schema(schema: ResponseSchema[object], inner: dict[str, object]) -> None:
    assert response_proto_to_output_config(schema) == {
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "title": "ResponseSchema",
                "additionalProperties": False,
                "required": ["data"],
                "properties": {
                    "data": {
                        "description": 'Response with a one-field JSON `"{"data":...}"`',
                        "title": "Data",
                        **inner,
                    }
                },
            },
        }
    }


@pytest.mark.parametrize("description", [None, "A registered user."])
def test_dataclass_description_is_not_a_format_option(description: str | None) -> None:
    schema = ResponseSchema(User, description=description)
    assert response_proto_to_output_config(schema) == {
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "required": ["name", "age"],
                "additionalProperties": False,
                "properties": {"name": {"title": "Name", "type": "string"}, "age": {"title": "Age", "type": "integer"}},
            },
        }
    }


def test_nested_models_retain_constraints_and_close_each_definition() -> None:
    assert response_proto_to_output_config(ResponseSchema(Order)) == {
        "format": {
            "type": "json_schema",
            "schema": IsPartialDict({
                "type": "object",
                "additionalProperties": False,
                "properties": {"items": IsPartialDict({"type": "array", "items": {"$ref": "#/$defs/Item"}})},
                "$defs": {
                    "Item": IsPartialDict({
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "name": IsPartialDict({"type": "string"}),
                            "price": IsPartialDict({"type": "number"}),
                            "quantity": IsPartialDict({"type": "integer", "minimum": 0, "maximum": 100}),
                        },
                    })
                },
            }),
        }
    }


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf", "allOf"])
def test_closes_objects_inside_raw_schema_combinations_without_mutating_the_source(keyword: str) -> None:
    inner = {"type": "object", "properties": {"x": {"type": "integer"}}}
    schema = RawSchema(
        {"type": "array", "items": {keyword: [inner, {"type": "string"}]}}, name="Custom", description="A custom schema"
    )
    assert response_proto_to_output_config(schema) == {
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "array",
                "items": {keyword: [{**inner, "additionalProperties": False}, {"type": "string"}]},
            },
        }
    }
    assert "additionalProperties" not in inner


def test_raw_primitive_is_not_wrapped() -> None:
    assert response_proto_to_output_config(RawSchema({"type": "string"}, name="Simple")) == {
        "format": {"type": "json_schema", "schema": {"type": "string"}},
    }
