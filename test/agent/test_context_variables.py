# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Annotated

import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, Context, Inject, Variable
from ag2.context import strip_reserved_variables
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig


@pytest.mark.asyncio
class TestContextVariables:
    @pytest.mark.parametrize(
        ("configured", "supplied", "expected"),
        [
            ({}, {"name": "caller"}, {"name": "caller"}),
            ({"name": "agent"}, {}, {"name": "agent"}),
            (
                {"name": "agent", "city": "Paris"},
                {"name": "caller", "n": "1"},
                {"name": "caller", "city": "Paris", "n": "1"},
            ),
        ],
    )
    async def test_tool_sees_merged_variables(
        self, configured: dict[str, str], supplied: dict[str, str], expected: dict[str, str]
    ) -> None:
        seen: list[dict[str, object]] = []

        def record(ctx: Context) -> str:
            seen.append(dict(ctx.variables))
            return "ok"

        agent = Agent(
            "test", config=TestConfig(ToolCallEvent(name="record"), "done"), tools=[record], variables=configured
        )

        await agent.ask("Hi!", variables=supplied)

        assert seen == [expected]

    async def test_resolves_parameter_name_alias_and_defaults(self) -> None:
        seen: list[tuple[str, str, str, dict[str, int]]] = []

        def record(
            name: Annotated[str, Variable()],
            alias: Annotated[str, Variable("city")],
            missing: Annotated[str, Variable(default="fallback")],
            counts: Annotated[dict[str, int], Variable(default_factory=dict)],
        ) -> str:
            seen.append((name, alias, missing, counts))
            return "ok"

        agent = Agent(
            "test",
            config=TestConfig(ToolCallEvent(name="record"), "done"),
            tools=[record],
            variables={"name": "Alice", "city": "Paris"},
        )

        await agent.ask("Hi!")

        assert seen == [("Alice", "Paris", "fallback", {})]

    async def test_changes_by_one_tool_reach_the_next(self) -> None:
        def save(ctx: Context) -> str:
            ctx.variables["city"] = "Tokyo"
            return "saved"

        def read(city: Annotated[str, Variable()]) -> str:
            return city

        call = ToolCallEvent(name="read")
        config = TrackingConfig(TestConfig(ToolCallEvent(name="save"), call, "done"))
        agent = Agent("test", config=config, tools=[save, read])

        await agent.ask("Hi!")

        _, _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "Tokyo")])

    async def test_default_factory_runs_once_across_tool_calls(self) -> None:
        created: list[list[int]] = []

        def factory() -> list[int]:
            items = [1]
            created.append(items)
            return items

        def append(items: Annotated[list[int], Variable(default_factory=factory)]) -> str:
            items.append(2)
            return "added"

        def read(items: Annotated[list[int], Variable(default_factory=factory)]) -> str:
            return str(items)

        call = ToolCallEvent(name="read")
        config = TrackingConfig(TestConfig(ToolCallEvent(name="append"), call, "done"))
        agent = Agent("test", config=config, tools=[append, read])

        await agent.ask("Hi!")

        assert created == [[1, 2]]
        _, _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "[1, 2]")])

    @pytest.mark.parametrize("value", ["", 0, False, [], {}], ids=repr)
    async def test_falsy_values_resolve_with_and_without_defaults(self, value: object) -> None:
        seen: list[tuple[object, ...]] = []

        def record(
            var: Annotated[object, Variable("myvar")],
            dep: Annotated[object, Inject("mydep")],
            var_default: Annotated[object, Variable("myvar", default="fallback")],
            dep_default: Annotated[object, Inject("mydep", default="fallback")],
        ) -> str:
            seen.append((var, dep, var_default, dep_default))
            return "ok"

        agent = Agent(
            "test",
            config=TestConfig(ToolCallEvent(name="record"), "done"),
            tools=[record],
            variables={"myvar": value},
            dependencies={"mydep": value},
        )

        reply = await agent.ask("Hi!")

        assert seen == [(value,) * 4]
        assert all(type(actual) is type(value) for actual in seen[0])
        assert dict(reply.context.variables) == IsPartialDict({"myvar": value})
        assert reply.context.dependencies == IsPartialDict({"mydep": value})


class TestReservedVariables:
    """Keys under ``ag:``/``a2a:`` are the framework's own; a peer never authors them."""

    def test_only_reserved_prefixes_are_dropped(self) -> None:
        ordinary = {"city": "Tokyo", "count": 3, "tag:color": "blue", "a2a": "user"}
        payload = {**ordinary, "ag:grant": True, "a2a:tenant": "acme"}

        assert strip_reserved_variables(payload, source="a test") == ordinary

    def test_a_drop_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger="ag2.context"):
            strip_reserved_variables({"ag:grant": True}, source="a hostile peer")

        assert "ag:grant" in caplog.text
        assert "a hostile peer" in caplog.text

    def test_the_outbound_side_drops_quietly(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger="ag2.context"):
            kept = strip_reserved_variables({"ag:grant": True}, source="a response", warn=False)

        assert kept == {}
        assert caplog.text == ""
