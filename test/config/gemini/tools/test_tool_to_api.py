# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from google.genai import types

from ag2 import Context
from ag2.config.gemini.mappers import build_tools
from ag2.tools.final import ClientTool

from .._helpers import get_weather


@pytest.mark.asyncio
async def test_function_tool(context: Context) -> None:
    [schema] = await get_weather.schemas(context)
    assert build_tools([schema]) == [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="get_weather",
                    description="Get the current weather for a city.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {"city": {"title": "City", "type": "string"}},
                        "required": ["city"],
                    },
                )
            ]
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("parameters", [{}, {"type": "null"}])
async def test_parameterless_tool_gets_object_schema(context: Context, parameters: dict[str, str]) -> None:
    tool = ClientTool({
        "type": "function",
        "function": {"name": "list_skills", "description": "List installed skills.", "parameters": parameters},
    })
    [schema] = await tool.schemas(context)
    assert build_tools([schema]) == [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="list_skills",
                    description="List installed skills.",
                    parameters_json_schema={"type": "object", "properties": {}},
                )
            ]
        )
    ]


@pytest.mark.asyncio
async def test_additional_properties_stripped_from_anyof_branches(context: Context) -> None:
    tool = ClientTool({
        "type": "function",
        "function": {
            "name": "emit",
            "description": "Emit some payload.",
            "parameters": {
                "type": "object",
                "properties": {
                    "payload": {"anyOf": [{"type": "object", "additionalProperties": False}, {"type": "null"}]}
                },
                "additionalProperties": False,
            },
        },
    })
    [schema] = await tool.schemas(context)
    assert build_tools([schema]) == [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="emit",
                    description="Emit some payload.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {"payload": {"anyOf": [{"type": "object"}, {"type": "null"}]}},
                    },
                )
            ]
        )
    ]


@pytest.mark.asyncio
async def test_parameter_named_additional_properties_is_preserved(context: Context) -> None:
    tool = ClientTool({
        "type": "function",
        "function": {
            "name": "configure",
            "description": "Configure a schema.",
            "parameters": {
                "type": "object",
                "properties": {"additionalProperties": {"type": "string"}},
                "required": ["additionalProperties"],
                "additionalProperties": False,
            },
        },
        })
            [schema] = await tool.schemas(context)
            assert build_tools([schema]) == [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name="configure",
                            description="Configure a schema.",
                            parameters_json_schema={
                                "type": "object",
                                "properties": {"additionalProperties": {"type": "string"}},
                                "required": ["additionalProperties"],
                            },
                    )
                ]
            )
        ]
