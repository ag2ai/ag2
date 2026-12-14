# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent
from ag2.events import (
    ClientToolHandoff,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.extensions.nlip import NlipConfig, NlipServer
from ag2.extensions.nlip.mappers import build_request_message, parse_request_message
from ag2.extensions.nlip.testing import make_test_client_factory
from ag2.testing import TestConfig, TrackingConfig


def lookup_weather(city: str) -> dict[str, str | int]:
    return {"city": city, "temp_c": 21}


def _make_pair(*events: str, server_url: str = "http://test") -> tuple[NlipServer, Agent, TrackingConfig]:
    tracking = TrackingConfig(TestConfig(*events))
    server_agent = Agent("server-agent", config=tracking)
    server = NlipServer(server_agent)

    factory = make_test_client_factory(server, url=server_url)
    client = Agent(
        "client-agent",
        config=NlipConfig(url=server_url, httpx_client_factory=factory),
    )
    return server, client, tracking


@pytest.mark.asyncio
class TestE2E:
    async def test_mixed_tool_batch_resumes_after_history_round_trip(self) -> None:
        local = ToolCallEvent(name="local")
        remote = ToolCallEvent(name="remote")
        response = ModelResponse(tool_calls=ToolCallsEvent([local, remote]))
        local_result = ToolResultsEvent([ToolResultEvent.from_call(local, "amber")])
        remote_result = ToolResultEvent.from_call(remote, "indigo")
        handoff = ClientToolHandoff(tool_calls=ToolCallsEvent([remote]), response_force=True)
        request = ModelRequest([TextInput("Call both tools")])
        parsed = parse_request_message(
            build_request_message(
                "", history_events=[request, response, local_result, handoff], tool_results=[remote_result]
            )
        )
        model = TrackingConfig(TestConfig("Done."))

        await Agent("server", config=model).resume(*parsed.history_events, ToolResultsEvent(parsed.tool_results))

        [call] = model.calls
        assert call.messages == (request, response, local_result, ToolResultsEvent([remote_result]))

    async def test_single_turn_round_trip(self) -> None:
        _, client, _ = _make_pair("hello world")

        reply = await client.ask("ping")

        assert reply.response.content == "hello world"

    async def test_server_sees_user_input(self) -> None:
        _, client, tracking = _make_pair("ack")

        await client.ask("hello server")

        tracking.mock.assert_called_with(ModelRequest([TextInput("hello server")]))

    async def test_structured_client_tool_result_reaches_server_model_as_json(self) -> None:
        tool_call = ToolCallEvent(name="lookup_weather", arguments='{"city": "Paris"}')
        # NLIP is stateless: each request builds a new model client, so the
        # script must carry over from the tool-call request to the next one.
        tracking = TrackingConfig(TestConfig(tool_call, "all good", persistent=True))
        server = NlipServer(Agent("server-agent", config=tracking))
        client = Agent(
            "client-agent",
            config=NlipConfig(url="http://test", httpx_client_factory=make_test_client_factory(server)),
            tools=[lookup_weather],
        )

        reply = await client.ask("paris?")

        assert reply.response.content == "all good"
        [received] = [m for m in tracking.calls[-1].messages if isinstance(m, ToolResultEvent)]
        assert received.result == ToolResult('{"city":"Paris","temp_c":21}')
