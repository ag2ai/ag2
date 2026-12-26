# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass

import pytest
from dirty_equals import IsPartialDict
from xai_sdk.proto import chat_pb2

from ag2.config.xai.mappers import response_proto_to_format
from ag2.response import ResponseSchema


@dataclass
class Address:
    city: str


@dataclass
class User:
    name: str
    age: int
    addresses: list[Address | None]


@pytest.mark.parametrize("schema", [None, ResponseSchema(str)], ids=["missing", "plain-text"])
def test_no_response_format(schema: ResponseSchema[str] | None) -> None:
    assert response_proto_to_format(schema) is None


@pytest.mark.parametrize(
    ("type_", "expected_inner"),
    [
        pytest.param(int, "integer", id="int"),
        pytest.param(float, "number", id="float"),
        pytest.param(bool, "boolean", id="bool"),
    ],
)
def test_primitive_schemas_wrap_into_data_field(type_: type, expected_inner: str) -> None:
    schema = ResponseSchema(type_, name="Num")

    result = response_proto_to_format(schema)

    assert isinstance(result, chat_pb2.ResponseFormat)
    assert result.format_type == chat_pb2.FORMAT_TYPE_JSON_SCHEMA

    assert json.loads(result.schema) == IsPartialDict({
        "type": "object",
        "properties": IsPartialDict({"data": IsPartialDict({"type": expected_inner})}),
        "required": ["data"],
        "additionalProperties": False,
    })


def test_dataclass_schema_is_strict_at_each_object() -> None:
    result = response_proto_to_format(ResponseSchema(User))

    assert result is not None
    assert result.format_type == chat_pb2.FORMAT_TYPE_JSON_SCHEMA
    assert json.loads(result.schema) == IsPartialDict({
        "type": "object",
        "properties": {
            "name": IsPartialDict({"type": "string"}),
            "age": IsPartialDict({"type": "integer"}),
            "addresses": IsPartialDict({
                "type": "array",
                "items": {"anyOf": [{"$ref": "#/$defs/Address"}, {"type": "null"}]},
            }),
        },
        "required": ["name", "age", "addresses"],
        "additionalProperties": False,
        "$defs": {
            "Address": IsPartialDict({
                "type": "object",
                "properties": {"city": IsPartialDict({"type": "string"})},
                "required": ["city"],
                "additionalProperties": False,
            }),
        },
    })
