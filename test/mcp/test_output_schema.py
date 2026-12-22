# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated

import pytest
from dirty_equals import IsPartialDict
from mcp.types import CallToolResult, TextContent
from pydantic import (
    AliasChoices,
    AliasGenerator,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    GetJsonSchemaHandler,
    Json,
    RootModel,
    computed_field,
    field_serializer,
    model_serializer,
    with_config,
)
from pydantic.alias_generators import to_camel, to_pascal
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema
from typing_extensions import TypedDict

from ag2 import Agent
from ag2.events import ModelRequest
from ag2.mcp import MCPFunctionTool, MCPServer, build_ask_tool, mcp_tool
from ag2.mcp.testing import connect, connect_modern
from ag2.response import PromptedSchema, ResponseSchema, response_schema
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import Connector, greeter, tool_named


class AliasedItem(BaseModel):
    item_id: str = Field(alias="itemId")


class ValidationAliasItem(BaseModel):
    item_id: str = Field(validation_alias="inputId")


class SerializationAliasItem(BaseModel):
    item_id: str = Field(serialization_alias="outputId")


class SplitAliasesItem(BaseModel):
    item_id: str = Field(validation_alias="inputId", serialization_alias="outputId")


class ChoiceAliasItem(BaseModel):
    item_id: str = Field(validation_alias=AliasChoices("itemId", "item_id"))


class PathAliasItem(BaseModel):
    item_id: str = Field(validation_alias=AliasPath("payload", "itemId"))


class ConfiguredItem(SplitAliasesItem):
    model_config = ConfigDict(serialize_by_alias=True)


class GeneratedAliasesItem(BaseModel):
    model_config = ConfigDict(
        alias_generator=AliasGenerator(validation_alias=to_camel, serialization_alias=to_pascal),
        serialize_by_alias=True,
    )
    item_id: str


class NestedItems(BaseModel):
    items: list[AliasedItem]


class ItemMap(RootModel[dict[str, AliasedItem]]):
    pass


class RecursiveItem(AliasedItem):
    children: list["RecursiveItem"] = Field(default_factory=list)


class ItemTree(BaseModel):
    root: RecursiveItem


class DefaultParent(BaseModel):
    child: ConfiguredItem
    label: str = Field(serialization_alias="wireLabel")


class AliasedParent(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    child: AliasedItem = Field(alias="entry")
    configured: ConfiguredItem


@dataclass
class DataclassItem:
    item_id: str = Field(alias="itemId")


class TypedDictItem(TypedDict):
    item_id: Annotated[str, Field(alias="itemId")]


@with_config(ConfigDict(serialize_by_alias=False))
@dataclass
class ConfiguredDataclassItem(DataclassItem):
    pass


@with_config(ConfigDict(serialize_by_alias=False))
class ConfiguredTypedDictItem(TypedDictItem):
    pass


class NestedContainers(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    dataclass_item: DataclassItem
    typed_dict_item: TypedDictItem
    configured_dataclass: ConfiguredDataclassItem
    configured_typed_dict: ConfiguredTypedDictItem


class JsonPayload(BaseModel):
    payload: Json[dict[str, int]]


class SerializedFields(BaseModel):
    value: int
    hidden: str = Field(exclude=True)

    @field_serializer("value")
    def stringify(self, value: int) -> str:
        return str(value)

    @computed_field(alias="doubleValue")
    def doubled(self) -> int:
        return self.value * 2


class SerializedModel(BaseModel):
    name: str

    @model_serializer
    def summarize(self) -> dict[str, str]:
        return {"summary": self.name}


async def check_output(
    connector: Connector,
    model: type[BaseModel],
    report: MCPFunctionTool,
    data: Mapping[str, object],
    expected: Mapping[str, object],
) -> JsonSchemaValue:
    """The agent and the annotated tool must advertise and return the same serialized shape."""
    response = ResponseSchema(model)
    validation_schema = deepcopy(response.json_schema)
    agent = Agent("reporter", config=TestConfig(json.dumps(data)), response_schema=response)
    async with connector(MCPServer(agent, tools=[report], sessions=False)) as session:
        tools = await session.list_tools()
        ask = await session.call_tool("ask", {"message": "report"})
        direct = await session.call_tool("report", {})

    schema = tool_named(tools, "ask").output_schema
    assert schema is not None
    assert tool_named(tools, "report").output_schema == schema
    assert not ask.is_error and not direct.is_error
    assert ask.structured_content == direct.structured_content == expected
    assert response.json_schema == validation_schema
    return schema


@pytest.mark.asyncio
@pytest.mark.parametrize("connector", [connect, connect_modern], ids=["handshake", "modern"])
class TestModelOutputSchema:
    async def test_validation_alias(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> ValidationAliasItem:
            return ValidationAliasItem.model_validate({"inputId": "a"})

        await check_output(connector, ValidationAliasItem, report, {"inputId": "a"}, {"item_id": "a"})

    async def test_serialization_alias_off_by_default(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> SerializationAliasItem:
            return SerializationAliasItem(item_id="a")

        await check_output(connector, SerializationAliasItem, report, {"item_id": "a"}, {"item_id": "a"})

    async def test_split_aliases(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> SplitAliasesItem:
            return SplitAliasesItem.model_validate({"inputId": "a"})

        await check_output(connector, SplitAliasesItem, report, {"inputId": "a"}, {"item_id": "a"})

    async def test_alias_choices(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> ChoiceAliasItem:
            return ChoiceAliasItem.model_validate({"itemId": "a"})

        await check_output(connector, ChoiceAliasItem, report, {"itemId": "a"}, {"item_id": "a"})

    async def test_alias_path(self, connector: Connector) -> None:
        data = {"payload": {"itemId": "a"}}

        @mcp_tool
        def report() -> PathAliasItem:
            return PathAliasItem.model_validate(data)

        await check_output(connector, PathAliasItem, report, data, {"item_id": "a"})

    async def test_serialize_by_alias(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> ConfiguredItem:
            return ConfiguredItem.model_validate({"inputId": "a"})

        await check_output(connector, ConfiguredItem, report, {"inputId": "a"}, {"outputId": "a"})

    async def test_alias_generator(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> GeneratedAliasesItem:
            return GeneratedAliasesItem.model_validate({"itemId": "a"})

        await check_output(connector, GeneratedAliasesItem, report, {"itemId": "a"}, {"ItemId": "a"})

    async def test_nested_list(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> NestedItems:
            return NestedItems(items=[AliasedItem(itemId="a")])

        await check_output(connector, NestedItems, report, {"items": [{"itemId": "a"}]}, {"items": [{"item_id": "a"}]})

    async def test_root_mapping(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> ItemMap:
            return ItemMap({"a": AliasedItem(itemId="a")})

        await check_output(connector, ItemMap, report, {"a": {"itemId": "a"}}, {"a": {"item_id": "a"}})

    async def test_recursive_reference(self, connector: Connector) -> None:
        data = {"root": {"itemId": "a", "children": [{"itemId": "b"}]}}
        expected = {"root": {"item_id": "a", "children": [{"item_id": "b", "children": []}]}}

        @mcp_tool
        def report() -> ItemTree:
            return ItemTree.model_validate(data)

        await check_output(connector, ItemTree, report, data, expected)

    async def test_child_enables_aliases(self, connector: Connector) -> None:
        data = {"child": {"inputId": "a"}, "label": "group"}
        expected = {"child": {"outputId": "a"}, "label": "group"}

        @mcp_tool
        def report() -> DefaultParent:
            return DefaultParent.model_validate(data)

        await check_output(connector, DefaultParent, report, data, expected)

    async def test_child_keeps_field_names(self, connector: Connector) -> None:
        data = {"entry": {"itemId": "a"}, "configured": {"inputId": "b"}}
        expected = {"entry": {"item_id": "a"}, "configured": {"outputId": "b"}}

        @mcp_tool
        def report() -> AliasedParent:
            return AliasedParent.model_validate(data)

        await check_output(connector, AliasedParent, report, data, expected)

    async def test_nested_dataclasses_and_typed_dicts(self, connector: Connector) -> None:
        data = {
            "dataclass_item": {"itemId": "a"},
            "typed_dict_item": {"itemId": "b"},
            "configured_dataclass": {"itemId": "c"},
            "configured_typed_dict": {"itemId": "d"},
        }

        @mcp_tool
        def report() -> NestedContainers:
            return NestedContainers.model_validate(data)

        expected = {**data, "configured_dataclass": {"item_id": "c"}}
        await check_output(connector, NestedContainers, report, data, expected)

    async def test_json_field(self, connector: Connector) -> None:
        data = {"payload": '{"count": 3}'}

        @mcp_tool
        def report() -> JsonPayload:
            return JsonPayload.model_validate(data)

        await check_output(connector, JsonPayload, report, data, {"payload": {"count": 3}})

    async def test_serialized_excluded_and_computed_fields(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> SerializedFields:
            return SerializedFields(value=7, hidden="private")

        await check_output(
            connector, SerializedFields, report, {"value": 7, "hidden": "private"}, {"value": "7", "doubled": 14}
        )

    async def test_model_serializer(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> SerializedModel:
            return SerializedModel(name="a")

        await check_output(connector, SerializedModel, report, {"name": "a"}, {"summary": "a"})

    @pytest.mark.parametrize("serialize_by_alias", [False, True])
    async def test_required_nullable_fields_remain_present(
        self,
        connector: Connector,
        serialize_by_alias: bool,
    ) -> None:
        class NullableReport(BaseModel):
            model_config = ConfigDict(serialize_by_alias=serialize_by_alias)
            value: int | None = Field(validation_alias="inputValue", serialization_alias="outputValue")

        input_data = {"inputValue": None}

        @mcp_tool
        def report() -> NullableReport:
            return NullableReport.model_validate(input_data)

        output_key = "outputValue" if serialize_by_alias else "value"
        schema = await check_output(connector, NullableReport, report, input_data, {output_key: None})
        assert schema == IsPartialDict({
            "properties": {output_key: IsPartialDict({"anyOf": [{"type": "integer"}, {"type": "null"}]})},
            "required": [output_key],
        })

    async def test_alias_schema_describes_output_keys(self, connector: Connector) -> None:
        @mcp_tool
        def report() -> AliasedItem:
            return AliasedItem(itemId="a")

        schema = await check_output(connector, AliasedItem, report, {"itemId": "a"}, {"item_id": "a"})
        assert schema == {
            "type": "object",
            "properties": {"item_id": {"title": "Item Id", "type": "string"}},
            "required": ["item_id"],
        }
        assert ResponseSchema(AliasedItem).json_schema == IsPartialDict({
            "properties": {"itemId": {"title": "Itemid", "type": "string"}},
            "required": ["itemId"],
        })


@pytest.mark.asyncio
@pytest.mark.parametrize("connector", [connect, connect_modern], ids=["handshake", "modern"])
class TestOutputSchemaCompatibility:
    async def test_serialized_field_names_do_not_relax_llm_validation(self, connector: Connector) -> None:
        config = TrackingConfig(TestConfig('{"item_id": "a"}'))
        agent = Agent("reporter", config=config, response_schema=AliasedItem)

        async with connector(MCPServer(agent, sessions=False)) as session:
            result = await session.call_tool("ask", {"message": "report"})

        assert result.is_error is True
        assert result.structured_content is None
        config.mock.assert_called_once_with(ModelRequest.ensure_request(["report"]))

    async def test_explicit_schema_takes_precedence_over_the_return_annotation(self, connector: Connector) -> None:
        declared = {"type": "object", "properties": {"item_id": {"const": "a"}}, "required": ["item_id"]}

        @mcp_tool(output_schema=declared)
        def report() -> AliasedItem:
            return AliasedItem(itemId="a")

        async with connector(MCPServer(greeter(), tools=[report])) as session:
            listed = tool_named(await session.list_tools(), "report")
            result = await session.call_tool("report", {})

        assert listed.output_schema == declared
        assert result.structured_content == {"item_id": "a"}

    async def test_explicit_output_schema_and_manual_result_are_untouched(self, connector: Connector) -> None:
        declared = {
            "type": "object",
            "properties": {"manualId": {"type": "string", "const": "a"}},
            "required": ["manualId"],
            "additionalProperties": False,
        }
        expected = CallToolResult(
            content=[TextContent(type="text", text="custom text")],
            structuredContent={"manualId": "a"},
            _meta={"custom/key": "kept"},
        )

        @mcp_tool(output_schema=declared)
        def report() -> CallToolResult:
            return expected

        async with connector(MCPServer(greeter(), tools=[report])) as session:
            listed = tool_named(await session.list_tools(), "report")
            result = await session.call_tool("report", {})

        assert listed.output_schema == declared
        assert result.content == expected.content
        assert result.structured_content == expected.structured_content
        assert result.meta == IsPartialDict({"custom/key": "kept"})
        assert result.is_error is False

    async def test_custom_response_proto_keeps_its_declared_schema(self, connector: Connector) -> None:
        declared = {
            "type": "object",
            "properties": {"customId": {"type": "string"}},
            "required": ["customId"],
            "description": "A user-owned response contract.",
        }

        @response_schema(schema=declared, embed=False)
        def parse(content: dict[str, str]) -> dict[str, str]:
            return content

        agent = Agent("reporter", config=TestConfig('{"customId": "a"}'), response_schema=parse)
        async with connector(MCPServer(agent, sessions=False)) as session:
            listed = tool_named(await session.list_tools(), "ask")
            result = await session.call_tool("ask", {"message": "report"})

        assert listed.output_schema == declared
        assert result.is_error is False
        assert result.structured_content == {"customId": "a"}

    async def test_prompted_schema_still_returns_only_text(self, connector: Connector) -> None:
        raw = '{"itemId": "a"}'
        agent = Agent("reporter", config=TestConfig(raw), response_schema=PromptedSchema(AliasedItem))
        async with connector(MCPServer(agent, sessions=False)) as session:
            listed = tool_named(await session.list_tools(), "ask")
            result = await session.call_tool("ask", {"message": "report"})

        assert listed.output_schema is None
        assert result.content == [TextContent(type="text", text=raw)]
        assert result.structured_content is None
        assert result.is_error is False

    async def test_repeated_listings_and_calls_do_not_regenerate_schemas(self, connector: Connector) -> None:
        generated: list[str] = []

        class Report(AliasedItem):
            @classmethod
            def __get_pydantic_json_schema__(
                cls, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
            ) -> JsonSchemaValue:
                generated.append(handler.mode)
                return handler(schema)

        agent = Agent("reporter", config=TestConfig('{"itemId": "a"}'), response_schema=Report)
        server = MCPServer(agent, sessions=False)
        prepared = list(generated)

        async with connector(server) as session:
            for _ in range(2):
                listed = tool_named(await session.list_tools(), "ask")
                result = await session.call_tool("ask", {"message": "report"})
                assert listed.output_schema is not None
                assert result.structured_content == {"item_id": "a"}

        assert generated == prepared
        assert generated.count("serialization") == 1


@pytest.mark.parametrize("explicit_metadata", [False, True])
def test_response_schema_root_metadata_is_preserved(explicit_metadata: bool) -> None:
    class DescribedItem(AliasedItem):
        """An item with presentation metadata."""

    schema = ResponseSchema(
        DescribedItem,
        name="custom" if explicit_metadata else None,
        description="custom description" if explicit_metadata else None,
    )
    expected = {
        "type": "object",
        "properties": {"item_id": {"title": "Item Id", "type": "string"}},
        "required": ["item_id"],
    }
    if explicit_metadata:
        expected.update(title="DescribedItem", description="An item with presentation metadata.")

    listed = build_ask_tool(Agent("reporter"), response_schema=schema)

    assert listed.output_schema == expected


@dataclass
class PlainAliasedDataclass:
    item_id: str = Field(alias="itemId")


@pytest.mark.asyncio
@pytest.mark.parametrize("connector", [connect, connect_modern])
async def test_plain_dataclass_alias_is_dumped_like_its_schema(connector: Connector) -> None:
    # A stdlib dataclass cannot be built from its alias by hand, but the LLM's
    # reply is validated through Pydantic, which does accept it.
    agent = Agent("items", config=TestConfig('{"itemId": "a"}'), response_schema=PlainAliasedDataclass)

    async with connector(MCPServer(agent)) as session:
        result = await session.call_tool("ask", {"message": "report"})

    assert result.structured_content == {"item_id": "a"}


@pytest.mark.asyncio
@pytest.mark.parametrize("connector", [connect, connect_modern])
async def test_typed_tool_plain_dataclass_alias_is_dumped_like_its_schema(connector: Connector) -> None:
    @mcp_tool
    def get_item() -> PlainAliasedDataclass:
        return PlainAliasedDataclass(item_id="a")

    async with connector(MCPServer(Agent("items"), tools=[get_item])) as session:
        result = await session.call_tool("get_item", {})

    assert result.structured_content == {"item_id": "a"}
