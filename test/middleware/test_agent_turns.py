# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import logging

import pytest

from ag2 import Agent, Context
from ag2.events import BaseEvent, ModelMessage, ModelRequest, ModelResponse, TextInput, ToolCallEvent
from ag2.middleware import AgentTurn, BaseMiddleware, LoggingMiddleware, Middleware
from ag2.testing import TestConfig, TrackingConfig
from test._helpers import lookup


class TagTurn(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, tag: str) -> None:
        super().__init__(event, context)
        self.tag = tag

    async def on_turn(self, call_next: AgentTurn, event: BaseEvent, context: Context) -> ModelResponse:
        assert isinstance(event, ModelRequest)
        request = ModelRequest([*event.parts, TextInput(self.tag)])
        response = await call_next(request, context)
        assert response.content is not None
        return ModelResponse(ModelMessage(response.content + self.tag))


@pytest.mark.asyncio
class TestAgentTurnMiddleware:
    async def test_factory_receives_each_turn_request_once(self) -> None:
        created: list[BaseEvent] = []

        def factory(event: BaseEvent, context: Context) -> BaseMiddleware:
            created.append(event)
            return BaseMiddleware(event, context)

        agent = Agent("test", config=TestConfig("one", "two"), middleware=[factory])
        reply = await agent.ask("first")
        await reply.ask("second")

        assert created == [ModelRequest([TextInput("first")]), ModelRequest([TextInput("second")])]

    async def test_request_and_response_traverse_the_chain_in_opposite_orders(self) -> None:
        config = TrackingConfig(TestConfig("reply"))
        agent = Agent("test", config=config, middleware=[Middleware(TagTurn, tag=tag) for tag in "abc"])
        reply = await agent.ask("question")

        [call] = config.calls
        assert call.input_texts == ("question", "a", "b", "c")
        assert reply.body == "replycba"

    @pytest.mark.parametrize(
        ("existing", "insert", "expected"),
        [("", True, "1"), ("", False, "1"), ("2", True, "12"), ("2", False, "21")],
    )
    async def test_insert_is_outer_and_add_is_inner(self, existing: str, insert: bool, expected: str) -> None:
        config = TrackingConfig(TestConfig("reply"))
        agent = Agent("test", config=config, middleware=[Middleware(TagTurn, tag=tag) for tag in existing])
        register = agent.insert_middleware if insert else agent.add_middleware
        register(Middleware(TagTurn, tag="1"))
        reply = await agent.ask("question")

        [call] = config.calls
        assert call.input_texts == ("question", *expected)
        assert reply.body == "reply" + expected[::-1]


@pytest.mark.asyncio
async def test_logging_brackets_the_model_and_tool_calls_in_a_turn(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("test.turn")
    agent = Agent(
        "test",
        config=TestConfig(ToolCallEvent("lookup"), "done"),
        tools=[lookup],
        middleware=[LoggingMiddleware(logger)],
    )
    with caplog.at_level(logging.INFO, logger=logger.name):
        reply = await agent.ask("Go")

    assert reply.body == "done"
    assert [message.partition(":")[0] for name, _, message in caplog.record_tuples if name == logger.name] == [
        "Agent turn started",
        "LLM call",
        "LLM response",
        "Tool execute",
        "Tool result",
        "LLM call",
        "LLM response",
        "Agent turn finished",
    ]
