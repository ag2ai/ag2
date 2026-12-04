# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig

from ._helpers import make_pair


def get_weather(city: str) -> str:
    return f"It is sunny in {city}"


def fetch_weather() -> str:
    raise TimeoutError()


def lookup_weather(city: str) -> dict[str, str | int]:
    return {"city": city, "temp_c": 21}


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

    async def test_streaming_tool_round_trip(self) -> None:
        pair = make_pair(
            ToolCallEvent(name="get_weather", arguments='{"city": "Paris"}'),
            after_tool="Done",
            client_tools=[get_weather],
            streaming=True,
        )

        reply = await pair.client.ask("paris?")

        assert reply.response.content == "Done"
