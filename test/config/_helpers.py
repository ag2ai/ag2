# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from typing import Annotated

from pydantic import Field

from ag2 import Agent, Inject, TextInput
from ag2.context import Stream
from ag2.events import BaseEvent, Input, ToolCallEvent
from ag2.middleware import statusbar_middleware
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.builtin import (
    AnthropicBashTool,
    CodeExecutionTool,
    FileSearchTool,
    GoogleMapsTool,
    ImageGenerationTool,
    MCPServerTool,
    MemoryTool,
    RetrievalTool,
    ShellTool,
    SkillsTool,
    ToolSearchTool,
    WebFetchTool,
    WebSearchTool,
    XSearchTool,
)
from ag2.tools.tool import Tool


class EventRecorder:
    def __init__(self) -> None:
        self.events: list[BaseEvent] = []

    async def capture(self, event: BaseEvent) -> None:
        self.events.append(event)


def recording(stream: Stream) -> list[BaseEvent]:
    """Include transient events, which the default history does not persist."""
    recorder = EventRecorder()
    stream.subscribe(recorder.capture)
    return recorder.events


def supplied_parts(parts: Annotated[Sequence[Input], Inject()]) -> Sequence[Input]:
    return parts


def echo() -> str:
    return "tool output"


def search_docs(query: str, limit: Annotated[int, Field(ge=1)] = 5) -> str:
    """Search documentation by query."""
    return f"Found {limit} results for {query}"


def ask_human() -> str:
    """Ask the human for input."""
    return "ok"


def builtin_tools(*, excluding: tuple[type[Tool], ...] = ()) -> list[Tool]:
    tools: list[Tool] = [
        AnthropicBashTool(),
        CodeExecutionTool(),
        FileSearchTool(vector_store_ids=["vs_1"]),
        GoogleMapsTool(),
        ImageGenerationTool(),
        MCPServerTool(server_url="https://mcp.example.com/sse", server_label="example-mcp"),
        MemoryTool(),
        RetrievalTool(knowledge_id="kb_123"),
        ShellTool(),
        SkillsTool("pptx"),
        ToolSearchTool(search_docs),
        WebFetchTool(),
        WebSearchTool(),
        XSearchTool(),
    ]
    return [tool for tool in tools if type(tool) not in excluding]


def tool_id(tool: Tool) -> str:
    return type(tool).__name__


async def status_model_inputs(*parts: Input, persist: bool = False) -> tuple[BaseEvent, ...]:
    """Model input of the call after one tool round, with status supplied as ``parts``."""
    config = TrackingConfig(TestConfig(ToolCallEvent("echo", id="call-1"), "done"))
    agent = Agent(
        "status", config=config, middleware=[statusbar_middleware(supplied_parts, persist=persist)], tools=[echo]
    )
    await agent.ask(TextInput("start"), dependencies={"parts": parts})
    _, follow_up = config.calls
    return follow_up.messages
