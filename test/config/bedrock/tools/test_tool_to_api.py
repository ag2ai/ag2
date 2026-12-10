# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from ag2.config.bedrock.mappers import _ensure_additional_properties_false, tool_to_api
from ag2.tools.final import FunctionDefinition, FunctionToolSchema
from test.config._helpers import ToolStub, make_parameterless_tool, make_tool


def _tool_with_dict_param() -> ToolStub:
    return ToolStub(
        name="tally",
        schema=FunctionToolSchema(
            function=FunctionDefinition(
                name="tally",
                description="Tally counts by label.",
                parameters={
                    "type": "object",
                    "properties": {
                        "counts": {
                            "type": "object",
                            "additionalProperties": {"type": "integer"},
                            "title": "Counts",
                        },
                        "label": {"type": "string"},
                    },
                    "required": ["counts"],
                },
            )
        ),
    )


def test_tool_to_api() -> None:
    api_tool = tool_to_api(make_tool().schema)

    assert api_tool == {
        "toolSpec": {
            "name": "search_docs",
            "description": "Search documentation by query.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1},
                    },
                    "required": ["query"],
                },
            },
        },
    }


def test_tool_to_api_parameterless() -> None:
    api_tool = tool_to_api(make_parameterless_tool().schema)

    assert api_tool == {
        "toolSpec": {
            "name": "ask_human",
            "description": "Ask the human for input.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                },
            },
        },
    }


def test_tool_to_api_dict_param_gets_additional_properties_false() -> None:
    """A dict[str, int] parameter arrives with additionalProperties as a schema;
    Converse rejects any non-false value, so it must be normalized to False."""
    api_tool = tool_to_api(_tool_with_dict_param().schema)

    assert api_tool == {
        "toolSpec": {
            "name": "tally",
            "description": "Tally counts by label.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "counts": {"type": "object", "additionalProperties": False, "title": "Counts"},
                        "label": {"type": "string"},
                    },
                    "required": ["counts"],
                },
            },
        },
    }


def test_ensure_additional_properties_false_replaces_schema_value() -> None:
    assert _ensure_additional_properties_false({
        "type": "object",
        "properties": {
            "counts": {"type": "object", "additionalProperties": {"type": "integer"}},
            "pair": {"type": "array", "prefixItems": [{"type": "object", "additionalProperties": {"type": "string"}}]},
        },
    }) == {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "counts": {"type": "object", "additionalProperties": False},
            "pair": {
                "type": "array",
                "prefixItems": [{"type": "object", "additionalProperties": False}],
            },
        },
    }
