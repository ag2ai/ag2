# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import keyword
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, ExitStack
from copy import copy, deepcopy
from functools import partial
from traceback import walk_tb
from typing import Any, Protocol
from unicodedata import is_normalized

from pydantic import JsonValue, ValidationError
from pydantic_core import from_json, to_json

from ag2.annotations import Context
from ag2.events import DataInput, TextInput, ToolCallEvent, ToolErrorEvent, ToolResult, ToolResultEvent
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

    A custom description must contain one literal {tools} for the current
    catalog. Other braces are copied verbatim.
    """

    def __init__(
        self,
        environment: _CallbackFactory,
        *,
        tools: Iterable[FunctionTool | Callable[..., Any]],
        name: str = "code_mode",
        description: str | None = None,
        timeout: float | None = None,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> None:
        if not callable(getattr(environment, "open_interpreter", None)):
            raise TypeError("CodeModeTool requires an environment that opens a CallbackSandbox")
        if description is not None and description.count("{tools}") != 1:
            raise ValueError("Code Mode description must contain exactly one {tools} placeholder")
        self.name = name
        self._description = description
        self._environment = environment
        self._functions: dict[str, FunctionTool] = {}
        for candidate in tools:
            function = FunctionTool.ensure_tool(candidate)
            if not isinstance(function, FunctionTool) or not function._supports_nested:
                raise TypeError("CodeModeTool requires host function tools")
            method = function.name
            if not _identifier(method) or method.startswith("_"):
                raise ValueError(f"Invalid Python tool method {method!r}")
            if method == name or method in self._functions:
                raise ValueError(f"Ambiguous Code Mode tool name {method!r}")
            self._functions[method] = function

        self._timeout = timeout
        self._middleware = tuple(middleware)
        self._outer = self._make_outer()

    def _make_outer(self) -> FunctionTool:
        catalog = "\n".join(_describe(f.schema.function) for f in self._functions.values())
        if self._description is not None:
            description = self._description.replace("{tools}", catalog)
        else:
            description = "Run Python. Print output or end with an expression."
            if self._functions:
                first = next(iter(self._functions.values())).schema.function
                description += f"\nUse await and keyword arguments. Example syntax: {_example(first)}\n{catalog}"
        outer = tool(
            self._run, name=self.name, description=description, timeout=self._timeout, middleware=self._middleware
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
        scope.error_handlers[self.name] = _safe_error
        self._outer.register(stack, context, middleware=middleware)

    async def _run(self, code: str, context: Context) -> str:
        definitions = [deepcopy(f.schema.function) for f in self._functions.values()]
        async with self._environment.open_interpreter(context) as sandbox:
            if not isinstance(sandbox, CallbackSandbox):
                raise TypeError("CodeModeTool requires a CallbackSandbox")
            async with nested_dispatch(context, allowed=self._functions.values()) as dispatch:
                result = await sandbox.run_code_with_callbacks(
                    code, functions=definitions, callback=partial(_call, dispatch, self._functions)
                )
        if result.exit_code:
            raise _ProgramError(f"Code Mode exited with code {result.exit_code}: {result.output}")
        return result.output


class _ProgramError(RuntimeError):
    """A diagnostic safe to return to the program and the model."""


def _safe_error(event: ToolCallEvent, cause: Exception) -> ToolErrorEvent:
    # Construct a fresh exception so neither traceback nor chained causes enter history.
    error: Exception
    if isinstance(cause, _ProgramError):
        error = RuntimeError(str(cause))
    elif isinstance(cause, TimeoutError):
        error = TimeoutError(f"Tool {event.name!r} timed out")
    else:
        error = RuntimeError("Code Mode execution failed")
    return ToolErrorEvent(parent_id=event.id, name=event.name, error=error, result=ToolResult(str(error)))


def _failure(function: FunctionTool, error: Exception) -> str:
    # Never echo validation messages, inputs, nested keys or validator context.
    # An unrelated model inside the host function can also fail validation.
    definition = function.schema.function
    model = getattr(function.model.serializer, "model", None)
    # Match the generated argument model by identity. The host can validate
    # a different model with the same title and field names.
    if (
        isinstance(error, ValidationError)
        and model is not None
        and any(type(frame.f_locals.get("self")) is model for frame, _ in walk_tb(error.__traceback__))
    ):
        properties = definition.parameters.get("properties", {})
        for detail in error.errors(include_input=False, include_context=False, include_url=False):
            location = detail["loc"]
            if not location or location[0] not in properties:
                continue
            field = location[0]
            prefix = f"Invalid arguments for {definition.name!r}: {field}"
            if len(location) == 1 and detail["type"] == "missing":
                return f"{prefix} is required"
            schema = properties[field]
            if not isinstance(schema, dict):
                return prefix
            constraints = [schema["type"]] if isinstance(schema.get("type"), str) else []
            for key in (
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "minLength",
                "maxLength",
                "minItems",
                "maxItems",
            ):
                if key in schema:
                    constraints.append(f"{key} {schema[key]}")
            return f"{prefix} ({', '.join(constraints)})" if constraints else prefix
    return f"Host tool {definition.name!r} failed"


async def _call(
    dispatch: Callable[[str, dict[str, Any]], Awaitable[ToolResultEvent]],
    functions: dict[str, FunctionTool],
    name: str,
    arguments: dict[str, JsonValue],
) -> JsonValue:
    event = await dispatch(name, arguments)
    if isinstance(event, ToolErrorEvent):
        raise _ProgramError(_failure(functions[name], event.error)) from None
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


def _identifier(name: str) -> bool:
    return name.isidentifier() and is_normalized("NFKC", name) and not keyword.iskeyword(name)


def _example(function: FunctionDefinition) -> str:
    examples: dict[str, JsonValue] = {"str": "example", "int": 1, "float": 1.0, "bool": True, "list": [], "dict": {}}
    fields = function.parameters.get("properties", {})
    arguments = []
    aliases = {}
    for name in function.parameters.get("required", ()):
        schema = fields.get(name)
        if not isinstance(schema, dict):
            schema = {}
        value = examples.get(_python_type(schema))
        if "const" in schema:
            value = schema["const"]
        elif schema.get("enum"):
            value = schema["enum"][0]
        elif "minimum" in schema:
            value = schema["minimum"]
        if _identifier(name):
            arguments.append(f"{name}={value!r}")
        else:
            aliases[name] = value
    if aliases:
        arguments.append(f"**{aliases!r}")
    return f"await tools.{function.name}({', '.join(arguments)})"


def _describe(function: FunctionDefinition) -> str:
    params = function.parameters
    required = params.get("required", ())
    args = []
    variadic = bool(params.get("additionalProperties"))
    for name, field in params.get("properties", {}).items():
        if not _identifier(name):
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
