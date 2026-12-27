# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated, Any, Generic, Never, TypeVar

import pytest
from dirty_equals import IsPartialDict
from pydantic import BaseModel, Field

from ag2 import Agent, Context, DataInput, Inject, ToolResult, Toolkit, tool
from ag2.events import Input
from ag2.tools.builtin import ToolSearchTool
from ag2.tools.types import FunctionToolSchema


class Customer(BaseModel):
    name: str = Field(serialization_alias="displayName")


def test_infers_result_separately_from_public_parameters() -> None:
    @tool
    def lookup(index: int, names: Annotated[list[str], Inject()]) -> Customer:
        return Customer(name=names[index])

    definition = lookup.schema.function
    assert set(definition.parameters["properties"]) == {"index"}
    assert definition.output_schema == IsPartialDict({
        "type": "object",
        "properties": {"displayName": IsPartialDict({"type": "string"})},
        "required": ["displayName"],
    })


def test_unknown_result_does_not_prevent_registration() -> None:
    class Opaque:
        pass

    @tool
    def unsupported() -> Opaque:
        return Opaque()

    @tool
    def unannotated():
        return 42

    assert unsupported.schema.function.output_schema is None
    assert unannotated.schema.function.output_schema is None


class ForbidInference:
    @classmethod
    def __get_pydantic_json_schema__(cls, schema: Any, handler: Any) -> Never:
        pytest.fail("The result serializer should not be asked for a schema")


def test_result_wrappers_skip_inference() -> None:
    T = TypeVar("T")

    class TypedData(DataInput, Generic[T]):
        pass

    @tool
    def message() -> Annotated[Input, ForbidInference]:
        return DataInput(42)

    @tool
    def data() -> "Annotated[DataInput, ForbidInference]":
        return DataInput(42)

    @tool
    def result() -> Annotated[ToolResult, ForbidInference]:
        return ToolResult(42)

    @tool
    def typed_data() -> Annotated[TypedData[int], ForbidInference]:
        return TypedData(42)

    for wrapper in (message, data, result, typed_data):
        assert wrapper.schema.function.output_schema is None


def test_inference_reuses_the_resolved_return_annotation() -> None:
    calls = 0

    def metadata() -> Any:
        nonlocal calls
        calls += 1
        return Field(ge=0)

    @tool
    def count() -> "Annotated[int, metadata()]":
        return 42

    assert count.schema.function.output_schema == {"type": "integer", "minimum": 0}
    assert calls == 1


@pytest.mark.parametrize("schema", [None, {}, {"title": "Count", "type": "integer"}])
def test_explicit_schema_bypasses_serializer(schema: dict[str, Any] | None) -> None:
    def count() -> Annotated[int, ForbidInference]:
        return 42

    expected = schema.copy() if schema is not None else None
    for decorate in (tool, Agent("test").tool, Toolkit().tool):
        assert decorate(output_schema=schema)(count).schema.function.output_schema == expected


def test_input_normalization_preserves_shared_output_schema() -> None:
    shape = {"title": "Record", "type": "object"}

    @tool(schema=shape, output_schema=shape)
    def echo(**record: str) -> dict[str, str]:
        return record

    assert echo.schema.function.parameters == {"type": "object"}
    assert echo.schema.function.output_schema == {"title": "Record", "type": "object"}


def test_manual_schema_describes_data_input_payload() -> None:
    @tool(output_schema={"type": "integer"})
    def data() -> DataInput:
        return DataInput(42)

    assert data.schema.function.output_schema == {"type": "integer"}


@pytest.mark.asyncio
async def test_deferred_toolkit_preserves_copied_output_schema(context: Context) -> None:
    @tool
    def count() -> int:
        return 42

    catalog = Toolkit() | Toolkit(count)
    count.schema.function.output_schema = None
    _, deferred = await ToolSearchTool(catalog).schemas(context)
    assert isinstance(deferred, FunctionToolSchema)
    assert deferred.defer_loading
    assert deferred.function.output_schema == {"type": "integer"}
