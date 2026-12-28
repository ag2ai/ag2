# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict
from typing import Annotated

import pytest
from dirty_equals import IsPartialDict
from pydantic import Field, ValidationError

from ag2 import Context, Depends, Inject, tool
from ag2.events import ToolCallEvent, ToolErrorEvent
from ag2.tools.types import FunctionTool


class TestDefaultSchema:
    expected = {
        "function": {
            "description": "Tool description.",
            "name": "my_tool",
            "parameters": {
                "properties": {
                    "a": {"title": "A", "type": "string"},
                    "b": {"title": "B", "type": "integer"},
                },
                "required": ["a", "b"],
                "type": "object",
            },
        },
        "type": "function",
        "defer_loading": False,
    }

    def test_simple_tool(self) -> None:
        @tool
        def my_tool(a: str, b: int) -> str:
            """Tool description."""
            return a * b

        assert asdict(my_tool.schema) == self.expected

    def test_tool_schema_exposes_dependency_inputs_but_not_injected_values(self) -> None:
        def get_dep(b: int) -> int:
            return b

        @tool
        def my_tool(
            a: str,
            depends: Annotated[int, Depends(get_dep)],
            dep: Annotated[str, Inject()],
        ) -> str:
            """Tool description."""
            return dep + a * depends

        assert asdict(my_tool.schema) == self.expected

    @pytest.mark.parametrize("decorated", [False, True], ids=["plain", "decorated"])
    def test_ensure_tool(self, decorated: bool) -> None:
        def my_tool(a: str, b: int) -> str:
            """Tool description."""
            return a * b

        ensured = FunctionTool.ensure_tool(tool(my_tool) if decorated else my_tool)

        assert isinstance(ensured, FunctionTool)
        assert asdict(ensured.schema) == self.expected


def test_override_options() -> None:
    @tool(name="another_name", description="another_description")
    def my_tool(a: str, b: int) -> str:
        """Tool description."""
        return a * b

    assert asdict(my_tool.schema) == {
        "function": IsPartialDict({
            "description": "another_description",
            "name": "another_name",
        }),
        "type": "function",
        "defer_loading": False,
    }


@pytest.mark.asyncio
async def test_option_description_and_minimum(context: Context) -> None:
    @tool
    def my_tool(
        a: Annotated[str, Field(..., description="Just A")],
        b: int = Field(..., description="Just B", ge=1),
    ) -> str:
        """Tool description."""
        return a * b

    ensured = FunctionTool.ensure_tool(my_tool)
    assert isinstance(ensured, FunctionTool)
    assert asdict(ensured.schema) == {
        "function": IsPartialDict({
            "parameters": IsPartialDict({
                "properties": {
                    "a": {"title": "A", "description": "Just A", "type": "string"},
                    "b": {"title": "B", "description": "Just B", "minimum": 1, "type": "integer"},
                }
            }),
        }),
        "type": "function",
        "defer_loading": False,
    }

    result = await ensured(ToolCallEvent("my_tool", arguments='{"a": "text", "b": 0}'), context)
    assert isinstance(result, ToolErrorEvent)
    assert isinstance(result.error, ValidationError)
    assert result.error.errors() == [IsPartialDict({"loc": ("b",), "type": "greater_than_equal"})]


def test_empty_args() -> None:
    @tool
    def my_tool() -> str:
        """Tool description."""
        return "done"

    ensured = FunctionTool.ensure_tool(my_tool)
    assert isinstance(ensured, FunctionTool)
    assert asdict(ensured.schema) == {
        "function": {
            "description": "Tool description.",
            "name": "my_tool",
            "parameters": {"type": "object", "properties": {}},
        },
        "type": "function",
        "defer_loading": False,
    }


def test_explicit_schema_is_preserved() -> None:
    @tool(schema={"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]})
    def my_tool() -> str:
        """Tool description."""
        return "done"

    assert asdict(my_tool.schema) == {
        "function": {
            "description": "Tool description.",
            "name": "my_tool",
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
        },
        "type": "function",
        "defer_loading": False,
    }


def test_explicit_schema_keeps_the_callers_title() -> None:
    explicit = {
        "title": "Shared input schema",
        "type": "object",
        "properties": {"x": {"title": "X", "type": "string"}},
        "required": ["x"],
    }

    @tool(schema=explicit)
    def my_tool(x: str) -> str:
        """Tool description."""
        return x

    assert explicit == {
        "title": "Shared input schema",
        "type": "object",
        "properties": {"x": {"title": "X", "type": "string"}},
        "required": ["x"],
    }
    assert asdict(my_tool.schema) == {
        "function": {
            "description": "Tool description.",
            "name": "my_tool",
            "parameters": {
                "type": "object",
                "properties": {"x": {"title": "X", "type": "string"}},
                "required": ["x"],
            },
        },
        "type": "function",
        "defer_loading": False,
    }


def test_create_dynamic_options() -> None:
    @tool
    def my_tool(a: str | None = None, **kwargs: object) -> str:
        """Tool description."""
        return a or ""

    ensured = FunctionTool.ensure_tool(my_tool)
    assert isinstance(ensured, FunctionTool)
    assert asdict(ensured.schema) == {
        "function": {
            "description": "Tool description.",
            "name": "my_tool",
            "parameters": {
                "properties": {
                    "a": {
                        "title": "A",
                        "default": None,
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                    },
                },
                "type": "object",
                "additionalProperties": True,
            },
        },
        "type": "function",
        "defer_loading": False,
    }


def test_dynamic_options_under_any_name() -> None:
    @tool
    def my_tool(a: str, **extra: object) -> str:
        """Tool description."""
        return a

    ensured = FunctionTool.ensure_tool(my_tool)
    assert isinstance(ensured, FunctionTool)
    assert ensured.schema.function.parameters == {
        "properties": {"a": {"title": "A", "type": "string"}},
        "required": ["a"],
        "type": "object",
        "additionalProperties": True,
    }


def test_explicit_schema_is_kept_for_dynamic_options() -> None:
    @tool(schema={"type": "object", "properties": {"q": {"type": "string"}}})
    def my_tool(**kwargs: object) -> str:
        """Tool description."""
        return str(kwargs["q"])

    ensured = FunctionTool.ensure_tool(my_tool)
    assert isinstance(ensured, FunctionTool)
    assert ensured.schema.function.parameters == {"type": "object", "properties": {"q": {"type": "string"}}}
