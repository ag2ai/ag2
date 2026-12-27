# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated, Any

import pytest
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
    assert definition.output_schema is not None
    assert definition.output_schema["type"] == "object"
    assert definition.output_schema["properties"]["displayName"]["type"] == "string"
    assert definition.output_schema["required"] == ["displayName"]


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


@pytest.fixture
def forbid_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(self: Any) -> None:
        pytest.fail("The result serializer should not be asked for a schema")

    serializer = tool(lambda: 0).model.serializer
    assert serializer is not None
    monkeypatch.setattr(type(serializer), "get_response_schema", fail_if_called)


def test_result_wrappers_skip_inference(forbid_inference: None) -> None:
    @tool
    def message() -> Input:
        return DataInput(42)

    @tool
    def data() -> "DataInput":
        return DataInput(42)

    @tool
    def result() -> ToolResult:
        return ToolResult(42)

    for wrapper in (message, data, result):
        assert wrapper.schema.function.output_schema is None


@pytest.mark.parametrize("schema", [None, {}, {"title": "Count", "type": "integer"}])
def test_explicit_schema_bypasses_serializer(schema: dict[str, Any] | None, forbid_inference: None) -> None:
    def count() -> int:
        return 42

    for decorate in (tool, Agent("test").tool, Toolkit().tool):
        assert decorate(output_schema=schema)(count).schema.function.output_schema == schema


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
