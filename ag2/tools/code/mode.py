# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import keyword
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, ExitStack
from copy import copy, deepcopy
from functools import partial
from typing import Any, Protocol
from unicodedata import is_normalized

from pydantic import JsonValue
from pydantic_core import from_json, to_json

from ag2.annotations import Context
from ag2.events import DataInput, TextInput, ToolErrorEvent, ToolResultEvent
from ag2.middleware import BaseMiddleware, ToolMiddleware
from ag2.tools.executor import nested_dispatch
from ag2.tools.final import FunctionDefinition, FunctionTool, FunctionToolSchema, tool
from ag2.tools.sandbox import CallbackSandbox
from ag2.tools.tool import Tool


class _CallbackFactory(Protocol):
    def open_interpreter(self, context: Context) -> AbstractAsyncContextManager[CallbackSandbox]: ...


class CodeModeTool(Tool):
    """Run Python with an explicit catalog of awaitable host functions.

    The environment opens a CallbackSandbox for each program. Only the outer
    function is advertised for direct model calls. The program can call the
    selected functions using Python keyword arguments, for example
    ``await tools.lookup(email="alice@example.org")``.
    """

    def __init__(
        self,
        environment: _CallbackFactory,
        *,
        tools: Iterable[FunctionTool | Callable[..., Any]],
        name: str = "code_mode",
        timeout: float | None = None,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> None:
        if not callable(getattr(environment, "open_interpreter", None)):
            raise TypeError("CodeModeTool requires an environment that opens a CallbackSandbox")
        self.name = name
        self._environment = environment
        self._functions: dict[str, FunctionTool] = {}
        for candidate in tools:
            function = FunctionTool.ensure_tool(candidate)
            if not isinstance(function, FunctionTool) or not function._supports_nested:
                raise TypeError("CodeModeTool requires host function tools")
            method = function.name
            if (
                not method.isidentifier()
                or not is_normalized("NFKC", method)
                or keyword.iskeyword(method)
                or method.startswith("_")
            ):
                raise ValueError(f"Invalid Python tool method {method!r}")
            if method == name or method in self._functions:
                raise ValueError(f"Ambiguous Code Mode tool name {method!r}")
            self._functions[method] = function

        self._timeout = timeout
        self._middleware = tuple(middleware)
        self._outer = self._make_outer()

    def _make_outer(self) -> FunctionTool:
        lines = ["Run Python. Print output or end with an expression."]
        if self._functions:
            lines.append("Call these methods with await tools.method(keyword=value).")
            lines.extend(_describe(f.schema.function) for f in self._functions.values())
        outer = tool(
            self._run, name=self.name, description="\n".join(lines), timeout=self._timeout, middleware=self._middleware
        )
        outer._supports_nested = False
        return outer

    def _for_turn(self, targets: dict[str, tuple[object, ...]]) -> "CodeModeTool":
        functions = {name: f for name, f in self._functions.items() if f._registration_key in targets.get(name, ())}
        if len(functions) == len(self._functions):
            return self
        # The description and the bound runner must use the same turn-local catalog.
        snapshot = copy(self)
        snapshot._functions = functions
        snapshot._outer = snapshot._make_outer()
        return snapshot

    def _bind_registration(self, declaration: Tool) -> None:
        super()._bind_registration(declaration)
        if isinstance(declaration, CodeModeTool):
            for name, function in self._functions.items():
                function._bind_registration(declaration._functions[name])

    async def schemas(self, context: Context) -> list[FunctionToolSchema]:
        return await self._outer.schemas(context)

    def register(
        self,
        stack: ExitStack | AsyncExitStack,
        context: Context,
        *,
        middleware: Iterable[BaseMiddleware] = (),
    ) -> None:
        scope = context._tool_scope
        if scope is None:
            raise RuntimeError("CodeModeTool requires an active tool scope")
        # Program-only functions get a host handler but no direct stream subscription.
        for name, function in self._functions.items():
            if name not in scope.hosts:
                scope.hosts[name] = function._handler(middleware)
        self._outer.register(stack, context, middleware=middleware)

    async def _run(self, code: str, context: Context) -> str:
        definitions = [deepcopy(f.schema.function) for f in self._functions.values()]
        async with self._environment.open_interpreter(context) as sandbox:
            if not isinstance(sandbox, CallbackSandbox):
                raise TypeError("CodeModeTool requires a CallbackSandbox")
            async with nested_dispatch(context, allowed=self._functions.values()) as dispatch:
                result = await sandbox.run_code_with_callbacks(
                    code, functions=definitions, callback=partial(_call, dispatch)
                )
        if result.exit_code:
            raise RuntimeError(f"Code Mode exited with code {result.exit_code}: {result.output}")
        return result.output


async def _call(
    dispatch: Callable[[str, dict[str, Any]], Awaitable[ToolResultEvent]],
    name: str,
    arguments: dict[str, JsonValue],
) -> JsonValue:
    event = await dispatch(name, arguments)
    if isinstance(event, ToolErrorEvent):
        # Validation errors can include the entire input, including injected secrets.
        # The original exception remains available on the host's ToolErrorEvent.
        raise RuntimeError(f"Host tool {name!r} failed") from None
    match event.result.parts:
        case [TextInput(content=text)]:
            return text
        case [DataInput(data=data)]:
            # A strict round trip also detaches mutable data from the observed result.
            try:
                encoded = to_json(data, by_alias=True, inf_nan_mode="constants")
                value: JsonValue = from_json(encoded, allow_inf_nan=False)
            except ValueError:
                raise ValueError(f"Tool {name!r} did not return JSON-compatible data") from None
            return value
        case _:
            raise TypeError(f"Code Mode requires a single text or data part from {name!r}")


def _describe(function: FunctionDefinition) -> str:
    params = function.parameters
    required = params.get("required", ())
    args = []
    variadic = bool(params.get("additionalProperties"))
    for name, field in params.get("properties", {}).items():
        if not name.isidentifier() or not is_normalized("NFKC", name) or keyword.iskeyword(name):
            variadic = True
            continue
        schema = field if isinstance(field, dict) else {}
        arg = f"{name}: {_python_type(schema)}"
        if name not in required:
            arg += f" = {schema['default']!r}" if "default" in schema else " = ..."
        args.append(arg)
    if args:
        args.insert(0, "*")
    if variadic:
        args.append("**kwargs")
    signature = f"tools.{function.name}({', '.join(args)})"
    lines = [signature, function.description, f"Arguments: {json.dumps(params)}"]
    if function.output_schema is not None:
        lines.append(f"Returns: {json.dumps(function.output_schema)}")
    return "\n".join(line for line in lines if line)


def _python_type(schema: dict[str, Any]) -> str:
    types = {
        "string": "str",
        "integer": "int",
        "number": "float",
        "boolean": "bool",
        "array": "list",
        "object": "dict",
        "null": "None",
    }
    kind = schema.get("type")
    return types.get(kind, "Any") if isinstance(kind, str) else "Any"
