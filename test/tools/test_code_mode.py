# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, Never

import pytest
from fast_depends import inject
from pydantic import BaseModel, Field, JsonValue, TypeAdapter, ValidationError

from ag2 import Agent, Context, Depends, Inject, Toolkit, events, tool
from ag2.exceptions import ToolNotFoundError
from ag2.middleware import BaseMiddleware, ToolExecution, ToolResultType, approval_required
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools import CodeModeTool, LocalEnvironment, WebSearchTool
from ag2.tools.builtin import ToolSearchTool
from ag2.tools.code import CodeRunResult
from ag2.tools.sandbox import CallbackSandbox, HostCallback
from ag2.tools.types import ClientTool, FunctionDefinition, FunctionTool, FunctionToolSchema
from test._helpers import ScriptedHuman


class Interpreter:
    """Drive the public callback contract with a scripted program, without executing model code."""

    def __init__(self, program: Callable[[HostCallback], Awaitable[str]], *, exit_code: int = 0) -> None:
        self.exit_code = exit_code
        self.program = program
        self.open_calls: list[str | None] = []
        self.closed = False
        self.calls: list[tuple[str, Sequence[FunctionDefinition]]] = []

    def __deepcopy__(self, memo: dict[int, object]) -> "Interpreter":
        return self

    @asynccontextmanager
    async def open_interpreter(self, context: Context | None = None) -> AsyncGenerator[CallbackSandbox]:
        assert context is not None
        self.open_calls.append(context.tool_call_id)
        try:
            yield self
        finally:
            self.closed = True

    async def run_code_with_callbacks(
        self, code: str, *, functions: Sequence[FunctionDefinition], callback: HostCallback
    ) -> CodeRunResult:
        self.calls.append((code, functions))
        return CodeRunResult(await self.program(callback), self.exit_code)


@dataclass
class Customer:
    id: int


class Order(BaseModel):
    amount: int
    currency: str
    reference: str = ""


def code_call(code: str = "await tools.lookup()") -> events.ToolCallEvent:
    return events.ToolCallEvent("code_mode", arguments=json.dumps({"code": code}))


@pytest.mark.asyncio
class TestCodeModeTool:
    @pytest.mark.parametrize("observe", [False, True], ids=["ask", "run"])
    async def test_orders_stay_out_of_model_history(self, observe: bool) -> None:
        connection = object()
        calls: list[str] = []

        @tool
        def lookup(email: str, db: Annotated[object, Inject()]) -> Customer:
            """Look up a customer."""
            assert db is connection
            calls.append(email)
            return Customer(7)

        @tool
        async def orders(customer_id: int, limit: Annotated[int, Field(ge=1)] = 10) -> list[Order]:
            calls.append(str(customer_id))
            return [
                Order(amount=1200, currency="EUR", reference="hidden-order"),
                Order(amount=300, currency="USD"),
                Order(amount=800, currency="EUR"),
            ][:limit]

        async def program(callback: HostCallback) -> str:
            customer = await callback("lookup", {"email": "alice@example.org"})
            assert customer == {"id": 7}
            rows = await callback("orders", {"customer_id": customer["id"]})
            assert isinstance(rows, list)
            assert all(isinstance(row, dict) for row in rows)
            assert {"amount": 1200, "currency": "EUR", "reference": "hidden-order"} in rows
            parsed = TypeAdapter(list[Order]).validate_python(rows)
            return str(sum(row.amount for row in parsed if row.currency == "EUR"))

        code = """customer = await tools.lookup(email="alice@example.org")
rows = await tools.orders(customer_id=customer["id"])
sum(row["amount"] for row in rows if row["currency"] == "EUR")"""
        outer = code_call(code)
        tracking = TrackingConfig(TestConfig(outer, "done", "continued"))
        environment = Interpreter(program)
        mode = CodeModeTool(environment, tools=[lookup, orders])
        agent = Agent("sales", tools=[mode], config=tracking, dependencies={"db": connection})
        seen: list[events.BaseEvent] = []

        async def capture(event: events.BaseEvent) -> None:
            seen.append(event)

        if observe:
            async with agent.run("Total in EUR") as run:
                run.stream.subscribe(capture)
                reply = await run.result()
            children = [e for e in seen if isinstance(e, events.ToolCallEvent) and e.outer_call_id == outer.id]
            assert [c.name for c in children] == ["lookup", "orders"]
            results = [e for e in seen if isinstance(e, events.ToolResultEvent) and e.outer_call_id == outer.id]
            assert [r.parent_id for r in results] == [c.id for c in children]
            assert "hidden-order" in repr(results)
        else:
            reply = await agent.ask("Total in EUR")

        assert environment.calls == [(code, [lookup.schema.function, orders.schema.function])]
        assert environment.open_calls == [outer.id]
        assert environment.closed
        assert reply.body == "done"
        assert calls == ["alice@example.org", "7"]
        await reply.ask("Continue")
        initial, follow_up, continued = tracking.calls
        [schema] = initial.tools
        assert isinstance(schema, FunctionToolSchema)
        description = schema.function.description
        assert "await tools.method(keyword=value)" in description
        assert "await tools.lookup(" not in description
        assert "tools.lookup(*, email: str)" in description
        assert "Look up a customer." in description
        assert "limit: int = 10" in description
        assert '"minimum": 1' in description
        assert '"id"' in description
        assert "db" not in description
        expected = events.ToolResultEvent.from_call(outer, "2000")
        for request in (follow_up, continued):
            assert [m for m in request.messages if isinstance(m, events.ToolCallEvent)] == [outer]
            assert [m for m in request.messages if isinstance(m, events.ToolResultEvent)] == [expected]
            assert [m for m in request.messages if isinstance(m, events.ToolResultsEvent)] == [
                events.ToolResultsEvent([expected])
            ]

    @pytest.mark.parametrize("description", [None, "Run Python.\n{tools}"])
    async def test_catalog_preserves_field_examples_without_generating_calls(self, description: str | None) -> None:
        @tool
        def lookup(query: Annotated[str, Field(examples=["moon garden", "sun garden"])]) -> str:
            return query

        mode = CodeModeTool(Interpreter(unused_program), tools=[lookup], description=description)
        model = TrackingConfig(TestConfig("done"))
        await Agent("test", tools=[mode], config=model).ask("list tools")

        [request] = model.calls
        [schema] = request.tools
        assert isinstance(schema, FunctionToolSchema)
        catalog = schema.function.description
        assert '"examples": ["moon garden", "sun garden"]' in catalog
        assert "await tools.lookup(" not in catalog

    async def test_an_explicit_empty_schema_is_distinct_from_an_unknown_result(self) -> None:
        @tool(output_schema={})
        def lookup() -> str:
            return "visible"

        @tool(output_schema=None)
        def opaque() -> str:
            return "hidden"

        mode = CodeModeTool(Interpreter(unused_program), tools=[lookup, opaque])
        tracking = TrackingConfig(TestConfig("done"))
        await Agent("test", tools=[mode], config=tracking).ask("list tools")
        [request] = tracking.calls
        [schema] = request.tools
        assert isinstance(schema, FunctionToolSchema)
        description = schema.function.description
        assert "tools.lookup()" in description
        assert "tools.opaque()" in description
        assert "Returns: {}" in description
        assert description.count("Returns:") == 1

    async def test_program_only_function_keeps_approval_middleware(self) -> None:
        @tool(middleware=[approval_required(denied_message="denied")])
        def lookup() -> str:
            pytest.fail("A refused call cannot execute")

        async def program(callback: HostCallback) -> str:
            assert await callback("lookup", {}) == "denied"
            return "done"

        human = ScriptedHuman("n")
        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        await Agent("test", tools=[mode], config=TestConfig(code_call(), "done")).ask("run", hitl_hook=human)
        assert human.questions == 1

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            (events.TextInput("text"), "text"),
            (events.DataInput({"rows": [0, False, None]}), {"rows": [0, False, None]}),
            (events.ToolResult(events.DataInput(0)), 0),
        ],
    )
    async def test_returns_a_single_json_value(
        self, result: events.Input | events.ToolResult, expected: JsonValue
    ) -> None:
        def lookup() -> object:
            return result

        async def program(callback: HostCallback) -> str:
            assert await callback("lookup", {}) == expected
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        await Agent("test", tools=[mode], config=TestConfig(code_call(), "done")).ask("run")

    @pytest.mark.parametrize(
        "result",
        [events.ToolResult("one", "two"), events.ToolResult(events.ImageInput("https://example.org/photo.png"))],
    )
    async def test_rejects_multipart_and_media(self, result: events.ToolResult) -> None:
        def lookup() -> events.ToolResult:
            return result

        async def program(callback: HostCallback) -> str:
            with pytest.raises(TypeError, match="single text or data"):
                await callback("lookup", {})
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        await Agent("test", tools=[mode], config=TestConfig(code_call(), "done")).ask("run")

    @pytest.mark.parametrize(
        ("arguments", "exception", "expected"),
        [
            ({}, ValueError, "Field required"),
            ({"limit": 30}, ValueError, "Input should be less than or equal to 20"),
            ({"limit": "private-input"}, ValueError, "Input should be a valid integer"),
            ({"limit": 1}, RuntimeError, "Host tool 'lookup' failed"),
            ({"limit": 3}, RuntimeError, "Host tool 'lookup' failed"),
            ({"limit": 4}, RuntimeError, "Host tool 'lookup' failed"),
        ],
    )
    @pytest.mark.parametrize("recover", [True, False], ids=["caught", "unhandled"])
    async def test_callback_error_in_model_requests(
        self, arguments: dict[str, JsonValue], exception: type[Exception], expected: str, recover: bool
    ) -> None:
        @inject
        def internal(limit: int) -> int:
            return limit

        class Internal(BaseModel, title="lookup"):
            limit: int

        @tool
        def lookup(limit: Annotated[int, Field(le=20)], token: Annotated[str, Inject()]) -> str:
            if limit == 1:
                raise ValueError(f"Access denied for {token}")
            if limit == 3:
                Internal.model_validate({})
            if limit == 4:
                internal(token)  # type: ignore[arg-type]
            return "found"

        async def program(callback: HostCallback) -> str:
            with pytest.raises(exception) as failure:
                await callback("lookup", arguments)
            if recover:
                result = await callback("lookup", {"limit": 2})
                return f"{failure.value}. Retry: {result}"
            # Like Monty, the interpreter reports an unhandled guest exception as output.
            return str(failure.value)

        seen: list[events.BaseEvent] = []

        async def capture(event: events.BaseEvent) -> None:
            seen.append(event)

        outer = code_call()
        model = TrackingConfig(TestConfig(outer, "done", "continued"))
        mode = CodeModeTool(Interpreter(program, exit_code=0 if recover else 1), tools=[lookup])
        agent = Agent("test", tools=[mode, lookup], config=model)
        async with agent.run("run", dependencies={"token": "private-token"}) as run:
            run.stream.subscribe(capture)
            reply = await run.result()
        await reply.ask("continue")

        children = [e for e in seen if isinstance(e, events.ToolCallEvent) and e.outer_call_id == outer.id]
        assert [c.name for c in children] == (["lookup", "lookup"] if recover else ["lookup"])
        [failure] = [e for e in seen if isinstance(e, events.ToolErrorEvent)]
        assert failure.parent_id == children[0].id
        if exception is ValueError:
            assert isinstance(failure.error, ValidationError)
            diagnostic = str(failure.error)
            assert "limit" in diagnostic
            assert expected in diagnostic
            for private in ("input_value", "private-input", "private-token", "__ctx__", "token"):
                assert private not in diagnostic
            expected = diagnostic
        if arguments == {"limit": 1}:
            assert str(failure.error) == "Access denied for private-token"
        _, follow_up, continued = model.calls
        output = f"{expected}. Retry: found" if recover else expected
        result = events.ToolResultEvent.from_call(outer, output)
        for request in (follow_up, continued):
            assert [m for m in request.messages if isinstance(m, events.ToolResultEvent)] == [result]
            assert [m for m in request.messages if isinstance(m, events.ToolResultsEvent)] == [
                events.ToolResultsEvent([result])
            ]

    async def test_program_can_correct_a_public_dependency_argument(self) -> None:
        def format_label(label: str) -> str:
            if label == "error":
                raise ValueError("private failure")
            return label.upper()

        @tool
        def lookup(formatted: Annotated[str, Depends(format_label)]) -> str:
            return formatted

        async def program(callback: HostCallback) -> str:
            with pytest.raises(ValueError, match="Field required") as failure:
                await callback("lookup", {})
            assert "label" in str(failure.value)
            assert "input_value" not in str(failure.value)
            with pytest.raises(RuntimeError, match="Host tool 'lookup' failed"):
                await callback("lookup", {"label": "error"})
            assert await callback("lookup", {"label": "fixed"}) == "FIXED"
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        await Agent("test", tools=[mode], config=TestConfig(code_call(), "done")).ask("run")

    async def test_retry_does_not_report_a_previous_input_error(self) -> None:
        class Internal(BaseModel):
            limit: int

        async def retry(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
            outcome = await call_next(event, context)
            assert isinstance(outcome, events.ToolErrorEvent)
            return await call_next(events.ToolCallEvent("lookup", arguments='{"limit":2}'), context)

        @tool(middleware=[retry])
        def lookup(limit: int) -> str:
            Internal.model_validate({})
            return str(limit)

        async def program(callback: HostCallback) -> str:
            with pytest.raises(RuntimeError, match="Host tool 'lookup' failed"):
                await callback("lookup", {})
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        await Agent("test", tools=[mode], config=TestConfig(code_call(), "done")).ask("run")

    async def test_guest_error_is_an_ordinary_result(self) -> None:
        diagnostic = "line 2: NameError: name 'false' is not defined"

        async def program(callback: HostCallback) -> str:
            return diagnostic

        mode = CodeModeTool(Interpreter(program, exit_code=1), tools=[])
        call = code_call("x = 1\nfalse")
        model = TrackingConfig(TestConfig(call, "done"))
        await Agent("test", tools=[mode], config=model).ask("run")
        _, follow_up = model.calls
        assert follow_up.messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(call, diagnostic)])

    @pytest.mark.parametrize("source", ["backend", "tool", "agent"])
    async def test_unhandled_host_failure_reaches_the_model_as_a_tool_error(self, source: str) -> None:
        async def program(callback: HostCallback) -> str:
            raise OSError("worker stopped")

        async def check(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
            if source == "tool":
                raise ValueError("tool middleware failed")
            return await call_next(event, context)

        class Check(BaseMiddleware):
            async def on_tool_execution(
                self, call_next: ToolExecution, event: events.ToolCallEvent, context: Context
            ) -> ToolResultType:
                if source == "agent":
                    raise ValueError("agent middleware failed")
                return await call_next(event, context)

        environment = Interpreter(program)
        mode = CodeModeTool(environment, tools=[], middleware=[check])
        call = code_call()
        model = TrackingConfig(TestConfig(call, "done", "continued", raise_tool_errors=False))
        agent = Agent("test", tools=[mode], config=model, middleware=[Check])
        reply = await agent.ask("run")
        await reply.ask("continue")

        error = OSError("worker stopped") if source == "backend" else ValueError(f"{source} middleware failed")
        expected = events.ToolErrorEvent.from_call(call, error)
        _, follow_up, continued = model.calls
        for request in (follow_up, continued):
            [batch] = [m for m in request.messages if isinstance(m, events.ToolResultsEvent)]
            assert batch.results == [expected]
            if source == "backend":
                assert [m for m in request.messages if isinstance(m, events.ToolErrorEvent)] == [expected]
        assert environment.closed == (source == "backend")

    async def test_direct_and_nested_calls_keep_distinct_validation_errors(self) -> None:
        @tool
        def lookup(limit: int) -> str:
            return str(limit)

        async def program(callback: HostCallback) -> str:
            with pytest.raises(ValueError, match="Field required"):
                await callback("lookup", {})
            return "handled"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        direct = events.ToolCallEvent("lookup", arguments='{"limit": "direct"}')
        agent = Agent("test", tools=[lookup, mode], config=TestConfig(code_call(), direct))
        with pytest.raises(ValidationError, match="input_value='direct'"):
            await agent.ask("run")

    async def test_expected_failure_is_a_value_in_the_program(self) -> None:
        @tool
        def lookup() -> events.ToolResult:
            return events.ToolResult("No matching records")

        async def program(callback: HostCallback) -> str:
            result = await callback("lookup", {})
            assert result == "No matching records"
            return "nothing to read"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        await Agent("test", tools=[mode], config=TestConfig(code_call(), "done")).ask("run")

    @pytest.mark.parametrize(
        ("name", "arguments"),
        [("lookup", {}), ("read", {}), ("read", {"limit": "invalid"}), ("nested", {"limit": "invalid"})],
    )
    async def test_dependency_and_return_validation_stay_private(
        self, name: str, arguments: dict[str, JsonValue]
    ) -> None:
        @tool(validate_output=True)
        def lookup() -> int:
            return "private-output"  # type: ignore[return-value]

        def read(token: Annotated[int, Inject(cast=True)], limit: int = 1) -> str:
            return str(token)

        @tool
        def nested(value: Annotated[str, Depends(read)]) -> str:
            return value

        async def program(callback: HostCallback) -> str:
            with pytest.raises(RuntimeError) as failure:
                await callback(name, arguments)
            assert str(failure.value) == f"Host tool {name!r} failed"
            return "handled"

        mode = CodeModeTool(Interpreter(program), tools=[lookup, read, nested])
        agent = Agent("test", tools=[mode], config=TestConfig(code_call(), "done"))
        await agent.ask("run", dependencies={"token": "private-token"})

    async def test_non_finite_data_is_not_json(self) -> None:
        def lookup() -> float:
            return float("inf")

        async def program(callback: HostCallback) -> str:
            with pytest.raises(ValueError, match="JSON"):
                await callback("lookup", {})
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        await Agent("test", tools=[mode], config=TestConfig(code_call(), "done")).ask("run")

    async def test_final_stops_the_program_and_preserves_the_direct_batch_on_continuation(self) -> None:
        retained: list[HostCallback] = []
        calls: list[str] = []
        final = events.ToolResult("finished", final=True)

        def lookup() -> events.ToolResult:
            return final

        def sentinel() -> None:
            calls.append("sentinel")

        def direct() -> str:
            calls.append("direct")
            return "sibling"

        async def program(callback: HostCallback) -> str:
            retained.append(callback)
            try:
                await callback("lookup", {})
            except Exception:
                calls.append("caught")
            await callback("sentinel", {})
            return "replacement"

        environment = Interpreter(program)
        mode = CodeModeTool(environment, tools=[lookup, sentinel])
        outer, sibling = code_call(), events.ToolCallEvent("direct")
        tracking = TrackingConfig(TestConfig([outer, sibling], "continued"))
        reply = await Agent("test", tools=[mode, direct], config=tracking).ask("run")
        assert reply.body == "finished"
        assert len(tracking.calls) == 1
        assert environment.closed
        [callback] = retained
        with pytest.raises(RuntimeError, match="closed"):
            await callback("sentinel", {})
        assert calls == ["direct"]

        await reply.ask("continue")
        _, continued = tracking.calls
        assert [m for m in continued.messages if isinstance(m, events.ToolCallEvent)] == [outer, sibling]
        assert [m for m in continued.messages if isinstance(m, events.ToolResultsEvent)] == [
            events.ToolResultsEvent([
                events.ToolResultEvent.from_call(outer, final),
                events.ToolResultEvent.from_call(sibling, "sibling"),
            ])
        ]

    @pytest.mark.parametrize("timeout", [None, 0.2], ids=["cancel", "timeout"])
    async def test_interruption_expires_the_callback(self, timeout: float | None) -> None:
        started, stopped = asyncio.Event(), asyncio.Event()
        retained: list[HostCallback] = []
        seen: list[events.ToolCallEvent] = []
        effects: list[str] = []

        async def observe(event: events.ToolCallEvent) -> None:
            seen.append(event)

        async def lookup() -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.sleep(0)
                stopped.set()
                return "late reply"
            pytest.fail("The pending call was never interrupted")

        def sentinel() -> None:
            effects.append("sentinel")

        async def program(callback: HostCallback) -> str:
            retained.append(callback)
            try:
                await callback("lookup", {})
            except Exception:
                effects.append("caught")
            await callback("sentinel", {})
            return "replacement"

        environment = Interpreter(program)
        mode = CodeModeTool(environment, tools=[lookup, sentinel], timeout=timeout)
        outer = code_call()
        model = TrackingConfig(TestConfig(outer, "done", raise_tool_errors=False))
        agent = Agent("test", tools=[mode], config=model)
        async with asyncio.timeout(5), agent.run("run") as run:
            run.stream.where(events.ToolCallEvent.name == "lookup").subscribe(observe)
            task = asyncio.create_task(run.result())
            await started.wait()
            if timeout is None:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert len(model.calls) == 1
            else:
                await task
                _, follow_up = model.calls
                batch = follow_up.messages[-1]
                assert isinstance(batch, events.ToolResultsEvent)
                [error] = batch.results
                assert isinstance(error, events.ToolErrorEvent)
                assert isinstance(error.error, TimeoutError)
                assert "code_mode" in str(error.error)
        [child] = seen
        assert child.outer_call_id == outer.id
        assert stopped.is_set()
        assert environment.closed
        [callback] = retained
        with pytest.raises(RuntimeError, match="closed"):
            await callback("sentinel", {})
        assert not effects

    async def test_parallel_callbacks_share_the_application_limit(self) -> None:
        retained: list[HostCallback] = []
        ready = asyncio.Barrier(2)
        actions: list[str] = []

        async def limit(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
            await ready.wait()
            async with context.dependencies["slots"]:
                return await call_next(event, context)

        @tool(middleware=[limit])
        async def lookup() -> str:
            actions.append("start")
            await asyncio.sleep(0)
            actions.append("stop")
            return "found"

        async def program(callback: HostCallback) -> str:
            retained.append(callback)
            results = await asyncio.gather(callback("lookup", {}), callback("lookup", {}))
            assert list(results) == ["found", "found"]
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        agent = Agent("test", tools=[mode], config=TestConfig(code_call(), "done"))
        async with asyncio.timeout(5):
            await agent.ask("run", dependencies={"slots": asyncio.Semaphore(1)})
        [callback] = retained
        with pytest.raises(RuntimeError, match="closed"):
            await callback("lookup", {})
        assert actions == ["start", "stop", "start", "stop"]


@dataclass
class Store:
    def lookup(self) -> str:
        return "found"


@pytest.mark.asyncio
class TestCodeModeRegistration:
    @pytest.mark.parametrize("description", [None, 'Use {"key": True}\n{tools}\nReturn {"ok": true}'])
    async def test_direct_override_does_not_inherit_program_access(self, description: str | None) -> None:
        calls: list[str] = []

        @tool
        def lookup() -> str:
            pytest.fail("The original declaration lost precedence")

        @tool(name="lookup")
        def replacement() -> str:
            pytest.fail("The direct override has no program access")

        @tool
        def orders() -> str:
            calls.append("orders")
            return "paid"

        async def program(callback: HostCallback) -> str:
            with pytest.raises(ToolNotFoundError):
                await callback("lookup", {})
            assert await callback("orders", {}) == "paid"
            return "done"

        environment = Interpreter(program)
        mode = CodeModeTool(environment, tools=[lookup, orders], name="python", description=description)
        code = "await tools.orders()"
        call = events.ToolCallEvent("python", arguments=json.dumps({"code": code}))
        model = TrackingConfig(TestConfig(call, "done"))
        await Agent("test", tools=[mode, replacement], config=model).ask("run")

        initial, _ = model.calls
        outer, direct = initial.tools
        assert direct == replacement.schema
        assert isinstance(outer, FunctionToolSchema)
        function = outer.function
        assert function.name == "python"
        rendered = function.description
        assert "tools.lookup(" not in rendered
        assert "tools.orders()" in rendered
        if description is not None:
            assert rendered.startswith('Use {"key": True}\ntools.orders()')
            assert rendered.endswith('\nReturn {"ok": true}')
            assert "{tools}" not in rendered
        assert environment.calls == [(code, [orders.schema.function])]
        assert calls == ["orders"]

    async def test_user_copy_is_a_separate_declaration_after_registration(self) -> None:
        @tool
        def lookup() -> str:
            return "found"

        mode = CodeModeTool(Interpreter(unused_program), tools=[lookup])
        direct = deepcopy(lookup)
        direct.timeout = 10
        model = TrackingConfig(TestConfig("done"))
        await Agent("test", tools=[direct, mode], config=model).ask("list tools")

        [initial] = model.calls
        assert [s.function.name for s in initial.tools if isinstance(s, FunctionToolSchema)] == ["code_mode"]

    @pytest.mark.parametrize("rival", ["earlier_local", "earlier_client", "later_client"])
    async def test_losing_direct_tool_cannot_expose_a_program_method(self, rival: str) -> None:
        calls: list[str] = []

        @tool
        def lookup() -> str:
            calls.append("program")
            return "found"

        @tool(name="lookup")
        def other() -> str:
            pytest.fail("The overridden tool cannot execute")

        async def program(callback: HostCallback) -> str:
            assert await callback("lookup", {}) == "found"
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        client = ClientTool({"function": {"name": "lookup"}})
        direct = other if rival == "earlier_local" else client
        tools = [mode, direct] if rival == "later_client" else [direct, mode]
        call = code_call()
        model = TrackingConfig(TestConfig(events.ToolCallEvent("lookup"), call, "done", raise_tool_errors=False))
        await Agent("test", tools=tools, config=model).ask("run")

        initial, refused, completed = model.calls
        [outer] = initial.tools
        assert isinstance(outer, FunctionToolSchema)
        description = outer.function.description
        assert "tools.lookup()" in description
        batch = refused.messages[-1]
        assert isinstance(batch, events.ToolResultsEvent)
        [error] = batch.results
        assert isinstance(error, events.ToolNotFoundEvent)
        assert calls == ["program"]
        assert completed.messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(call, "done")])

    @pytest.mark.parametrize("program_first", [False, True])
    @pytest.mark.parametrize("decorated", [False, True])
    async def test_registration_controls_both_call_paths(self, program_first: bool, decorated: bool) -> None:
        calls: list[str] = []

        @tool
        def send_report() -> str:
            calls.append("sent")
            return "sent"

        @tool
        def list_orders() -> str:
            calls.append("orders")
            return "paid"

        def get_customer() -> str:
            calls.append("customer")
            return "Alice"

        async def program(callback: HostCallback) -> str:
            with pytest.raises(ToolNotFoundError):
                await callback("send_report", {})
            assert await callback("get_customer", {}) == "Alice"
            assert await callback("list_orders", {}) == "paid"
            return "done"

        customer = tool(get_customer) if decorated else get_customer
        mode = CodeModeTool(Interpreter(program), tools=[list_orders, customer])
        outer = code_call("await tools.get_customer(); await tools.list_orders()")
        model = TrackingConfig(
            TestConfig(
                events.ToolCallEvent("list_orders"),
                events.ToolCallEvent("send_report"),
                events.ToolCallEvent("get_customer"),
                outer,
                "done",
                raise_tool_errors=False,
            )
        )
        tools = (mode, customer) if program_first else (customer, mode)
        await Agent("sales", tools=[send_report, *tools], config=model).ask("run")

        initial, refused, _, _, completed = model.calls
        functions = [s.function for s in initial.tools if isinstance(s, FunctionToolSchema)]
        assert sorted(f.name for f in functions) == ["code_mode", "get_customer", "send_report"]
        [outer_function] = [f for f in functions if f.name == "code_mode"]
        description = outer_function.description
        assert "tools.list_orders()" in description
        assert "tools.get_customer()" in description
        assert "send_report" not in description
        batch = refused.messages[-1]
        assert isinstance(batch, events.ToolResultsEvent)
        [error] = batch.results
        assert isinstance(error, events.ToolNotFoundEvent)
        assert calls == ["sent", "customer", "customer", "orders"]
        assert completed.messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(outer, "done")])

    @pytest.mark.parametrize("program_first", [False, True])
    async def test_winning_function_keeps_both_paths_after_an_intervening_override(self, program_first: bool) -> None:
        @tool
        def lookup() -> str:
            return "found"

        @tool(name="lookup")
        def other() -> str:
            pytest.fail("The last declaration of lookup wins")

        async def program(callback: HostCallback) -> str:
            return str(await callback("lookup", {}))

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        tools = [mode, other, lookup] if program_first else [lookup, other, mode]
        direct, outer = events.ToolCallEvent("lookup"), code_call()
        model = TrackingConfig(TestConfig(direct, outer, "done"))
        await Agent("test", tools=tools, config=model).ask("run")

        initial, after_direct, after_program = model.calls
        assert lookup.schema in initial.tools
        assert after_direct.messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(direct, "found")])
        assert after_program.messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(outer, "found")])

    async def test_shared_remote_function_keeps_its_first_registration(self) -> None:
        class RemoteFunction(FunctionTool):
            declared_in_code = False

        @tool
        def lookup() -> str:
            return "first"

        first = RemoteFunction(lookup.model, name="lookup", description="first", schema={})
        second = ClientTool({"function": {"name": "lookup"}})
        mode = CodeModeTool(Interpreter(unused_program), tools=[first])
        model = TrackingConfig(TestConfig("done"))
        await Agent("test", tools=[first, second, mode], config=model).ask("list tools")

        [request] = model.calls
        direct, outer = request.tools
        assert direct == first.schema
        assert isinstance(outer, FunctionToolSchema)
        assert "tools.lookup()" in outer.function.description

    async def test_toolkit_registration_does_not_copy_the_method_receiver(self) -> None:
        class NonCopyableStore(Store):
            def __deepcopy__(self, memo: dict[int, object]) -> Never:
                pytest.fail("Registering a bound method must not copy its receiver")

        store = NonCopyableStore()
        call = events.ToolCallEvent("lookup")
        model = TrackingConfig(TestConfig(call, "done"))
        await Agent("test", tools=[Toolkit(store.lookup)], config=model).ask("run")

        _, follow_up = model.calls
        assert follow_up.messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(call, "found")])

    @pytest.mark.parametrize("program_first", [False, True])
    async def test_bound_method_can_be_registered_both_ways(self, program_first: bool) -> None:
        store = Store()

        async def program(callback: HostCallback) -> str:
            assert await callback("lookup", {}) == "found"
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[store.lookup])
        tools = (mode, store.lookup) if program_first else (store.lookup, mode)
        model = TestConfig(events.ToolCallEvent("lookup"), code_call(), "done")
        await Agent("test", tools=tools, config=model).ask("run")

    async def test_async_method_reads_live_state_in_both_catalogs(self) -> None:
        class AsyncStore:
            value = "initial"

            async def lookup(self) -> str:
                return self.value

        store = AsyncStore()

        async def program(callback: HostCallback) -> str:
            assert await callback("lookup", {}) == "updated"
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[store.lookup])
        direct = events.ToolCallEvent("lookup")
        model = TrackingConfig(TestConfig(direct, code_call(), "done"))
        agent = Agent("test", tools=[Toolkit(store.lookup), mode], config=model)
        store.value = "updated"
        await agent.ask("run")

        _, after_direct, _ = model.calls
        expected = events.ToolResultEvent.from_call(direct, "updated")
        assert after_direct.messages[-1] == events.ToolResultsEvent([expected])

    @pytest.mark.parametrize("program_first", [False, True])
    async def test_builtin_method_can_be_registered_both_ways(self, program_first: bool) -> None:
        items = [1, 2]

        async def program(callback: HostCallback) -> str:
            assert await callback("copy", {}) == items
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[items.copy])
        tools = (mode, items.copy) if program_first else (items.copy, mode)
        model = TestConfig(events.ToolCallEvent("copy"), code_call("await tools.copy()"), "done")
        await Agent("test", tools=tools, config=model).ask("run")

    @pytest.mark.parametrize("builtin", [False, True])
    async def test_equal_instances_do_not_share_method_access(self, builtin: bool) -> None:
        first, second = ([1].copy, [1].copy) if builtin else (Store().lookup, Store().lookup)

        async def program(callback: HostCallback) -> str:
            with pytest.raises(ToolNotFoundError):
                await callback(first.__name__, {})
            return "blocked"

        mode = CodeModeTool(Interpreter(program), tools=[first])
        model = TestConfig(code_call(f"await tools.{first.__name__}()"), "done")
        await Agent("test", tools=[mode, second], config=model).ask("run")

    @pytest.mark.parametrize("shared_function", [False, True])
    async def test_one_program_cannot_use_another_catalog(self, shared_function: bool) -> None:
        def private_orders() -> str:
            pytest.fail("Only the sales program can call this method")

        async def program(callback: HostCallback) -> str:
            with pytest.raises(ToolNotFoundError):
                await callback("private_orders", {})
            return "blocked"

        sales = CodeModeTool(Interpreter(unused_program), name="sales", tools=[private_orders])
        private_orders.__name__ = "public_orders"
        public = CodeModeTool(Interpreter(program), tools=[private_orders] if shared_function else [])
        model = TestConfig(code_call("await tools.private_orders()"), "done")
        await Agent("test", tools=[sales, public], config=model).ask("run")

    async def test_shared_program_method_is_not_an_override(self, caplog: pytest.LogCaptureFixture) -> None:
        def lookup() -> str:
            return "found"

        async def program(callback: HostCallback) -> str:
            assert await callback("lookup", {}) == "found"
            return "done"

        sales = CodeModeTool(Interpreter(program), name="sales", tools=[lookup])
        billing = CodeModeTool(Interpreter(program), name="billing", tools=[lookup])
        calls = [
            events.ToolCallEvent(name, arguments='{"code":"await tools.lookup()"}') for name in ("sales", "billing")
        ]
        model = TrackingConfig(TestConfig(calls, "done"))
        with caplog.at_level("WARNING"):
            await Agent("test", tools=[sales, billing], config=model).ask("run")

        initial, _ = model.calls
        assert [s.function.name for s in initial.tools if isinstance(s, FunctionToolSchema)] == ["sales", "billing"]
        assert "overridden" not in caplog.text

    async def test_overridden_executor_does_not_shadow_direct_tools(self) -> None:
        @tool
        def lookup() -> str:
            return "direct"

        @tool(name="lookup")
        def private() -> str:
            pytest.fail("The overridden program must not install its catalog")

        old = CodeModeTool(Interpreter(unused_program), tools=[private])
        new = CodeModeTool(Interpreter(unused_program), tools=[])
        call = events.ToolCallEvent("lookup")
        model = TrackingConfig(TestConfig(call, "done"))
        await Agent("test", tools=[lookup, old, new], config=model).ask("run")

        _, follow_up = model.calls
        assert follow_up.messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(call, "direct")])

    @pytest.mark.parametrize("template", [None, "Start {tools} End"])
    async def test_turn_override_does_not_change_an_in_flight_catalog(self, template: str | None) -> None:
        gate = Gate()

        @tool
        def lookup() -> str:
            return "original"

        @tool(name="lookup")
        def replacement() -> str:
            pytest.fail("The replacement is for direct use only")

        async def program(callback: HostCallback) -> str:
            await gate.pause()
            assert await callback("lookup", {}) == "original"
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[lookup], description=template)
        model = TrackingConfig(TestConfig(code_call(), "overridden", "finished", "restored", persistent=True))
        agent = Agent("test", tools=[mode], config=model)
        async with asyncio.TaskGroup() as group:
            group.create_task(agent.ask("run"))
            await gate.wait_until_running()
            try:
                await agent.ask("override", tools=[replacement])
            finally:
                gate.release()
        await agent.ask("list tools")

        initial, overridden, _, restored = model.calls
        outer, direct = overridden.tools
        assert direct == replacement.schema
        assert isinstance(outer, FunctionToolSchema)
        description = outer.function.description
        assert "tools." not in description
        if template is not None:
            assert description == "Start  End"
        assert restored.tools == initial.tools
        [original] = restored.tools
        assert isinstance(original, FunctionToolSchema)
        original_description = original.function.description
        assert "tools.lookup()" in original_description

    async def test_provider_search_does_not_authorize_a_direct_call(self) -> None:
        @tool
        def hidden() -> str:
            return "deferred"

        @tool
        def tool_search() -> str:
            pytest.fail("Only a program can call this method")

        @tool(name="tool_search")
        def direct() -> str:
            pytest.fail("The program method replaced the direct declaration")

        mode = CodeModeTool(Interpreter(unused_program), tools=[tool_search])
        search = events.BuiltinToolCallEvent("tool_search")
        call = events.ToolCallEvent("tool_search")
        model = TrackingConfig(TestConfig(search, call, "done", raise_tool_errors=False))
        agent = Agent("test", tools=[ToolSearchTool(hidden), direct, mode], config=model)
        async with asyncio.timeout(5):
            reply = await agent.ask("run")

        history = reply.context.stream.history
        error = events.ToolNotFoundEvent.from_call(call, ToolNotFoundError("tool_search"))
        assert await history.where(events.ToolResultEvent).all() == [error]
        _, follow_up = model.calls
        batch = follow_up.messages[-1]
        assert isinstance(batch, events.ToolResultsEvent)
        [failure] = batch.results
        assert failure.result == error.result

    async def test_deferred_function_has_a_complete_program_signature(self) -> None:
        @tool
        def lookup(customer_id: int) -> str:
            """Find a customer."""
            return "Alice"

        async def program(callback: HostCallback) -> str:
            assert await callback("lookup", {"customer_id": 7}) == "Alice"
            return "done"

        mode = CodeModeTool(Interpreter(program), tools=[lookup])
        model = TrackingConfig(TestConfig(code_call("await tools.lookup(customer_id=7)"), "done"))
        await Agent("test", tools=[mode, ToolSearchTool(lookup)], config=model).ask("run")

        initial, _ = model.calls
        outer, deferred, _ = initial.tools
        assert deferred == FunctionToolSchema(function=lookup.schema.function, defer_loading=True)
        assert isinstance(outer, FunctionToolSchema)
        description = outer.function.description
        assert "tools.lookup(*, customer_id: int)" in description
        assert "Find a customer." in description
        assert 'Returns: {"type": "string"}' in description


async def unused_program(callback: HostCallback) -> str:
    pytest.fail("No code should run")


class TestCodeModeCatalog:
    @pytest.mark.parametrize("description", ["No catalog", "{tools} and {tools}"])
    def test_requires_a_single_catalog_placeholder(self, description: str) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            CodeModeTool(Interpreter(unused_program), tools=[], description=description)

    def test_command_only_environment_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="CallbackSandbox"):
            CodeModeTool(LocalEnvironment(), tools=[])  # type: ignore[arg-type]

    @pytest.mark.parametrize("name", ["class", "find-order", "_hidden", "code_mode", "\u212aelvin"])
    def test_invalid_method(self, name: str) -> None:
        @tool(name=name)
        def lookup() -> None: ...

        with pytest.raises(ValueError, match=name):
            CodeModeTool(Interpreter(unused_program), tools=[lookup])

    def test_duplicate_methods_are_ambiguous(self) -> None:
        @tool
        def lookup() -> None: ...

        with pytest.raises(ValueError, match="lookup"):
            CodeModeTool(Interpreter(unused_program), tools=[lookup, lookup])

    def test_rejects_client_handoffs(self) -> None:
        client = ClientTool({"function": {"name": "lookup"}})
        with pytest.raises(TypeError, match="host function"):
            CodeModeTool(Interpreter(unused_program), tools=[client])

    def test_rejects_another_executor(self) -> None:
        other = CodeModeTool(Interpreter(unused_program), tools=[], name="other")
        with pytest.raises(TypeError, match="host function"):
            CodeModeTool(Interpreter(unused_program), tools=[other])  # type: ignore[list-item]

    def test_rejects_provider_tools(self) -> None:
        with pytest.raises(TypeError, match="host function"):
            CodeModeTool(Interpreter(unused_program), tools=[WebSearchTool()])  # type: ignore[list-item]
