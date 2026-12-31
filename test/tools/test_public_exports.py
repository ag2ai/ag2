# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

import ag2.tools
import ag2.tools.toolkits
import ag2.tools.toolkits.mcp_server
import ag2.tools.types
from ag2 import Agent, Context
from ag2.testing import TestConfig
from ag2.tools import Toolkit, tool
from ag2.tools.types import (
    ClientTool,
    FunctionDefinition,
    FunctionParameters,
    FunctionTool,
    FunctionToolSchema,
    Tool,
    ToolSchema,
)


class TestPublicNames:
    def test_every_advertised_name_resolves(self) -> None:
        for module in (ag2.tools, ag2.tools.types):
            assert set(module.__all__) <= set(dir(module))

    def test_abstractions_and_ready_to_use_tools_have_distinct_import_paths(self) -> None:
        abstractions = set(ag2.tools.types.__all__)
        concrete = set(ag2.tools.__all__)
        assert abstractions == {
            "ClientTool",
            "FunctionDefinition",
            "FunctionParameters",
            "FunctionTool",
            "FunctionToolSchema",
            "Tool",
            "ToolSchema",
            "Toolkit",
        }
        assert {"CodeExecutionTool", "ShellTool", "WebSearchTool", "MCPServerTool"} <= concrete
        assert abstractions & concrete == {"Toolkit"}
        assert ag2.tools.types.Toolkit is Toolkit

    def test_mcp_answer_policy_is_protocol_qualified(self) -> None:
        assert "MCPAnswerPolicy" in ag2.tools.__all__
        for module in (ag2.tools, ag2.tools.toolkits, ag2.tools.toolkits.mcp_server):
            assert "AnswerPolicy" not in module.__all__
            assert not hasattr(module, "AnswerPolicy")


@pytest.mark.parametrize("kind", [FunctionTool, ClientTool, Toolkit])
def test_tools_share_a_public_base_class(kind: type[Tool]) -> None:
    """ADR 0002: composites and leaves are interchangeable."""
    assert issubclass(kind, Tool)


@pytest.mark.asyncio
async def test_public_function_types_describe_a_registered_tool(context: Context) -> None:
    def greet() -> str:
        """Say hello."""
        return "Hello"

    toolkit = Toolkit()
    standalone = tool(greet)
    registered = toolkit.tool(greet)
    assert isinstance(standalone, FunctionTool)
    assert isinstance(registered, FunctionTool)
    [schema] = await toolkit.schemas(context)
    assert isinstance(schema, FunctionToolSchema)
    assert isinstance(schema, ToolSchema)
    assert schema.type == "function"
    parameters: FunctionParameters = {"type": "object", "properties": {}}
    assert schema.function == FunctionDefinition(
        name="greet", description="Say hello.", parameters=parameters, output_schema={"type": "string"}
    )
    assert list(await standalone.schemas(context)) == [schema]


def test_agent_as_tool_returns_a_public_tool() -> None:
    child = Agent("child", config=TestConfig("done"))
    assert isinstance(child.as_tool(description="Delegate to the child."), Tool)
