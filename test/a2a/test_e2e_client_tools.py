# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

import pytest
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context, MemoryStream
from ag2.a2a.client import A2AClient
from ag2.a2a.testing import make_test_client_factory
from ag2.events import ModelRequest, TextInput, ToolCallEvent, ToolErrorEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig
from ag2.tools import tool

from ._helpers import make_pair


def get_weather(city: str) -> str:
    return f"It is sunny in {city}"


def fetch_weather() -> str:
    raise TimeoutError()


def lookup_weather(city: str) -> dict[str, str | int]:
    return {"city": city, "temp_c": 21}


class IndentedSerializer(PydanticSerializer):
    """Pretty-printed JSON, so its output differs from the default compact JSON."""

    @staticmethod
    def encode(message: Any) -> bytes:
        return json.dumps(message, indent=2).encode()


@pytest.mark.asyncio
class TestE2EClientTools:
    async def test_round_trip_with_local_tool(self) -> None:
        pair = make_pair(
            ToolCallEvent(name="get_weather", arguments='{"city": "Paris"}'),
            after_tool="Weather report ready",
            client_tools=[get_weather],
            streaming=False,
        )

        reply = await pair.client.ask("how is paris?")

        assert reply.response.content == "Weather report ready"

    async def test_server_sees_tool_results_in_history_replay(self) -> None:
        tool_call = ToolCallEvent(name="get_weather", arguments='{"city": "Paris"}')
        pair = make_pair(
            tool_call,
            after_tool="all good",
            client_tools=[get_weather],
            streaming=False,
        )

        await pair.client.ask("paris?")

        pair.tracking.mock.assert_called_with(
            ToolResultsEvent([ToolResultEvent.from_call(tool_call, "It is sunny in Paris")]),
        )

    async def test_client_tool_error_without_message_reaches_server_model(self) -> None:
        tool_call = ToolCallEvent(name="fetch_weather", arguments="{}")
        pair = make_pair(
            tool_call,
            after_tool=TestConfig("Weather unavailable", raise_tool_errors=False),
            client_tools=[fetch_weather],
            streaming=False,
        )

        await pair.client.ask("What's the weather?")

        [tool_results] = pair.tracking.mock.call_args.args
        assert isinstance(tool_results, ToolResultsEvent)
        [result] = tool_results.results
        assert isinstance(result, ToolErrorEvent)
        assert (result.parent_id, result.name, str(result.error)) == (tool_call.id, "fetch_weather", "")

    async def test_structured_client_tool_result_reaches_server_model_as_json(self) -> None:
        tool_call = ToolCallEvent(name="lookup_weather", arguments='{"city": "Paris"}')
        pair = make_pair(
            tool_call,
            after_tool="all good",
            client_tools=[lookup_weather],
            streaming=False,
        )

        await pair.client.ask("paris?")

        pair.tracking.mock.assert_called_with(
            ToolResultsEvent([ToolResultEvent.from_call(tool_call, '{"city":"Paris","temp_c":21}')]),
        )

    async def test_client_tool_result_is_encoded_with_the_supplied_serializer(self) -> None:
        # ``Agent`` hands the client its own serializer, so the client is driven
        # directly to supply one whose output differs from the default.
        tool_call = ToolCallEvent(name="lookup_weather", arguments='{"city": "Paris"}')
        pair = make_pair(tool_call, after_tool="all good", streaming=False)
        client = A2AClient(
            card_url="http://test",
            streaming=False,
            httpx_client_factory=make_test_client_factory(pair.server, url="http://test"),
        )
        context = Context(stream=MemoryStream())
        tools = await tool(lookup_weather).schemas(context)
        serializer = IndentedSerializer()
        request = ModelRequest([TextInput("paris?")])
        results = ToolResultsEvent([ToolResultEvent.from_call(tool_call, lookup_weather("Paris"))])

        asked = await client([request], context, tools=tools, response_schema=None, serializer=serializer)
        answered = await client(
            [request, asked, results], context, tools=tools, response_schema=None, serializer=serializer
        )
        await client(
            [request, asked, results, answered, ModelRequest([TextInput("and tomorrow?")])],
            context,
            tools=tools,
            response_schema=None,
            serializer=serializer,
        )

        sent = ToolResultsEvent([ToolResultEvent.from_call(tool_call, '{\n  "city": "Paris",\n  "temp_c": 21\n}')])
        [_, tool_result_turn, later_turn] = pair.tracking.calls
        assert tool_result_turn.messages[-1] == sent  # from the ``tool-result+json`` Part
        assert sent in later_turn.messages  # from the ``ag2.history+json`` history

    async def test_streaming_tool_round_trip(self) -> None:
        pair = make_pair(
            ToolCallEvent(name="get_weather", arguments='{"city": "Paris"}'),
            after_tool="Done",
            client_tools=[get_weather],
            streaming=True,
        )

        reply = await pair.client.ask("paris?")

        assert reply.response.content == "Done"
