# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import pytest
from nlip_sdk.nlip import NLIP_Factory, NLIP_Message

from ag2 import Agent, Context, ToolResult, tool
from ag2.events import (
    ClientToolHandoff,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.extensions.nlip import NlipConfig, NlipServer
from ag2.extensions.nlip.errors import NlipServerError, RehydratedNlipToolError
from ag2.extensions.nlip.mappers import ParsedNlipRequest, build_request_message, parse_request_message
from ag2.extensions.nlip.testing import make_test_client_factory
from ag2.testing import Gate, TestConfig, TrackingConfig


def remote_config(server: NlipServer) -> NlipConfig:
    return NlipConfig(url="http://test", httpx_client_factory=make_test_client_factory(server))


def show_color(item: str) -> ToolResult:
    """Display an item's color on the client."""
    return ToolResult(f"{item}: indigo", final=True)


@pytest.mark.asyncio
class TestNlipServer:
    async def test_follow_up_replays_the_conversation_but_a_fresh_ask_does_not(self) -> None:
        model = TrackingConfig(TestConfig("hello world", "second", "fresh", persistent=True))
        server = NlipServer(Agent("server", prompt="Answer briefly.", config=model))
        client = Agent("client", config=remote_config(server))

        first = await client.ask("ping")
        second = await first.ask("again")
        fresh = await client.ask("new question")

        assert first.response == ModelResponse(ModelMessage("hello world"))
        assert (first.response.provider, first.response.finish_reason) == ("nlip", "completed")
        assert (second.body, fresh.body) == ("second", "fresh")
        initial = ModelRequest([TextInput("ping")])
        assert [call.messages for call in model.calls] == [
            (initial,),
            (initial, ModelResponse(ModelMessage("hello world")), ModelRequest([TextInput("again")])),
            (ModelRequest([TextInput("new question")]),),
        ]
        assert all(call.prompt == ("Answer briefly.",) for call in model.calls)

    async def test_concurrent_requests_have_independent_contexts(self) -> None:
        gate = Gate()
        model = TrackingConfig(TestConfig(gate, "ok"))
        client = Agent("client", config=remote_config(NlipServer(Agent("server", config=model))))

        async with asyncio.TaskGroup() as group:
            first = group.create_task(client.ask("first", variables={"tenant": "one"}))
            second = group.create_task(client.ask("second", variables={"tenant": "two"}))
            await gate.wait_until_running(2)
            gate.release()

        assert sorted((call.input_texts, call.variables["tenant"]) for call in model.calls) == [
            (("first",), "one"),
            (("second",), "two"),
        ]
        assert dict(first.result().context.variables) == {"tenant": "one"}
        assert dict(second.result().context.variables) == {"tenant": "two"}

    async def test_cancelling_a_request_stops_that_turn_and_leaves_the_server_usable(self) -> None:
        gate = Gate()
        model = TrackingConfig(TestConfig(gate, "ok"))
        server = NlipServer(Agent("server", config=model))
        client = Agent("client", config=remote_config(server))

        async with asyncio.TaskGroup() as group:
            request = group.create_task(client.ask("cancel me"))
            await gate.wait_until_running()
            request.cancel()

        assert request.cancelled()
        assert gate.cancelled
        gate.release()
        reply = await client.ask("try again")
        assert reply.body == "ok"
        assert [call.input_texts for call in model.calls] == [("cancel me",), ("try again",)]

    async def test_plain_sdk_client_can_send_text_and_a_conversation_token(self) -> None:
        model = TrackingConfig(TestConfig("ack"))
        server = NlipServer(Agent("server", config=model))
        request = NLIP_Factory.create_text("hello")
        request.add_text("server")
        request.add_conversation_token("conversation-7")

        async with make_test_client_factory(server)() as client:
            response = await client.post("/nlip/", json=request.to_dict())

        assert response.status_code == 200
        expected = NLIP_Factory.create_text("ack")
        expected.add_conversation_token("conversation-7")
        assert NLIP_Message.model_validate_json(response.content) == expected
        [call] = model.calls
        assert call.messages == (ModelRequest([TextInput("hello server")]),)

    async def test_asgi_lifespan_handshake(self) -> None:
        agent = Agent("server", config=TestConfig("ok"))
        server = NlipServer(agent)
        incoming: asyncio.Queue[dict[str, str]] = asyncio.Queue()
        outgoing: asyncio.Queue[dict[str, str]] = asyncio.Queue()
        incoming.put_nowait({"type": "lifespan.startup"})
        incoming.put_nowait({"type": "lifespan.shutdown"})

        await server({"type": "lifespan"}, incoming.get, outgoing.put)

        assert server.agent is agent
        assert outgoing.get_nowait() == {"type": "lifespan.startup.complete"}
        assert outgoing.get_nowait() == {"type": "lifespan.shutdown.complete"}
        assert outgoing.empty()

    async def test_missing_server_config_reaches_the_client_as_an_http_error(self) -> None:
        client = Agent("client", config=remote_config(NlipServer(Agent("server"))))

        with pytest.raises(NlipServerError) as error:
            await client.ask("ping")

        assert error.value.status_code == 400
        assert json.loads(error.value.body) == {"detail": "Agent.config is not set; cannot serve via NLIP"}


@pytest.mark.asyncio
class TestNlipTools:
    async def test_server_requests_a_tool_that_executes_on_the_client(self, context: Context) -> None:
        display = tool(show_color)
        [schema] = await display.schemas(context)
        call = ToolCallEvent(name="show_color", arguments='{"item": "scarf"}')
        model = TrackingConfig(TestConfig(call))
        server = NlipServer(Agent("server", config=model))
        client = Agent("client", config=remote_config(server), tools=[display])

        reply = await client.ask("show my scarf")

        [turn] = model.calls
        assert turn.messages == (ModelRequest([TextInput("show my scarf")]),)
        assert turn.tools == (schema,)
        assert await reply.history.where(ToolCallEvent).all() == [call]
        [result] = await reply.history.where(ToolResultEvent).all()
        assert type(result) is ToolResultEvent
        assert result == ToolResultEvent.from_call(call, "scarf: indigo")
        assert result.result.final
        assert reply.response == ModelResponse(ModelMessage("scarf: indigo"), response_force=True)

    async def test_server_resumes_from_a_client_tool_failure_instead_of_prompting_again(self) -> None:
        model = TrackingConfig(TestConfig("Try another store.", raise_tool_errors=False))
        server = NlipServer(Agent("server", config=model))
        call = ToolCallEvent(name="lookup", arguments='{"item": "scarf"}')
        request = ModelRequest([TextInput("Is it in stock?")])
        response = ModelResponse(tool_calls=ToolCallsEvent([call]))
        failure = ToolErrorEvent(
            name=call.name, parent_id=call.id, result=ToolResult("Out of ", "stock"), error=ValueError("unavailable")
        )
        message = build_request_message("", history_events=[request, response], tool_results=[failure])

        async with make_test_client_factory(server)() as client:
            reply = await client.post("/nlip/", json=message.to_dict())

        assert reply.status_code == 200
        assert NLIP_Message.model_validate_json(reply.content) == NLIP_Factory.create_text("Try another store.")
        [turn] = model.calls
        assert turn.messages[:-1] == (request, response)
        results = turn.messages[-1]
        assert isinstance(results, ToolResultsEvent)
        [error] = results.results
        assert type(error) is ToolErrorEvent
        assert (error.name, error.parent_id) == (call.name, call.id)
        assert isinstance(error.error, RehydratedNlipToolError)
        assert str(error.error) == "unavailable"
        assert error.result == ToolResult("Out of stock")

    async def test_mixed_tool_batch_resumes_after_history_round_trip(self) -> None:
        local = ToolCallEvent(name="local")
        remote = ToolCallEvent(name="remote")
        response = ModelResponse(tool_calls=ToolCallsEvent([local, remote]))
        local_result = ToolResultsEvent([ToolResultEvent.from_call(local, "amber")])
        remote_result = ToolResultEvent.from_call(remote, "indigo")
        handoff = ClientToolHandoff(tool_calls=ToolCallsEvent([remote]), response_force=True)
        request = ModelRequest([TextInput("Call both tools")])
        message = build_request_message(
            "", history_events=[request, response, local_result, handoff], tool_results=[remote_result]
        )
        parsed = parse_request_message(NLIP_Message.model_validate_json(message.to_json()))
        assert parsed == ParsedNlipRequest(
            history_events=[request, response, local_result], tool_results=[remote_result]
        )
        model = TrackingConfig(TestConfig("Done."))

        reply = await Agent("server", config=model).resume(
            *parsed.history_events, ToolResultsEvent(parsed.tool_results)
        )

        assert reply.body == "Done."
        [call] = model.calls
        assert call.messages == (request, response, local_result, ToolResultsEvent([remote_result]))
