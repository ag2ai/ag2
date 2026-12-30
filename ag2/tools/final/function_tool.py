# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AsyncExitStack, ExitStack
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from inspect import Parameter
from types import BuiltinMethodType, MethodType
from typing import Any, Self, TypeAlias, get_origin, overload

from fast_depends.core import CallModel
from fast_depends.exceptions import ValidationError as FastDependsValidationError
from fast_depends.library.serializer import Serializer
from fast_depends.pydantic import PydanticSerializer
from fast_depends.pydantic.schema import get_schema
from fast_depends.utils import get_typed_signature

from ag2._invocation import guarded_call
from ag2.annotations import Context
from ag2.events import Input, ToolCallEvent, ToolErrorEvent, ToolResult, ToolResultEvent
from ag2.exceptions import HumanInputError
from ag2.middleware import (
    BaseMiddleware,
    DescribedMiddleware,
    ToolExecution,
    ToolMiddleware,
)
from ag2.response.schema import strip_annotated
from ag2.tools._outcome import NestedFinal, execute_and_publish, register_host, wrap_middleware
from ag2.tools.schemas import ToolSchema
from ag2.tools.tool import Tool
from ag2.types import Omit, Omittable, omit
from ag2.utils import CONTEXT_OPTION_NAME, _validate_timeout, build_model

FunctionParameters: TypeAlias = dict[str, Any]


@dataclass(slots=True)
class FunctionDefinition:
    name: str
    description: str = ""
    parameters: FunctionParameters = field(default_factory=dict)
    output_schema: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if "title" in self.parameters:
            self.parameters = self.parameters.copy()
            self.parameters.pop("title")


@dataclass(slots=True)
class FunctionToolSchema(ToolSchema):
    type: str = field(default="function", init=False)
    function: FunctionDefinition = field(default_factory=lambda: FunctionDefinition(name=""))
    defer_loading: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FunctionToolSchema":
        func_data = data.get("function", {})
        return cls(function=FunctionDefinition(**func_data), defer_loading=data.get("defer_loading", False))


@dataclass(frozen=True, slots=True, eq=False)
class _CallableKey:
    """Compare raw declarations without invoking a callable's equality or hash."""

    name: str
    function: object
    receiver: object | None = None

    def __hash__(self) -> int:
        return hash((self.name, id(self.function), id(self.receiver)))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _CallableKey)
            and self.name == other.name
            and self.function is other.function
            and self.receiver is other.receiver
        )


class FunctionTool(Tool):
    __slots__ = (
        "model",
        "name",
        "schema",
        "timeout",
        "_middleware",
    )

    def __init__(
        self,
        model: CallModel,
        *,
        name: str,
        description: str,
        schema: FunctionParameters,
        output_schema: dict[str, Any] | None = None,
        timeout: float | None = None,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> None:
        _validate_timeout(timeout)
        self.timeout = timeout
        self.model = model
        self._middleware: tuple[ToolMiddleware, ...] = tuple(middleware)

        self.schema = FunctionToolSchema(
            function=FunctionDefinition(
                name=name,
                description=description,
                parameters=schema,
                output_schema=output_schema,
            ),
        )

        self.name = name

    _supports_nested = True

    def __deepcopy__(self, memo: dict[int, object]) -> Self:
        cloned = object.__new__(type(self))
        memo[id(self)] = cloned
        call = self.model.call
        if isinstance(call, MethodType):
            # Keep methods of the same receiver together. A composite being
            # copied (e.g. CodeModeTool) already has its clone in the memo.
            memo.setdefault(id(call.__self__), call.__self__)
        state = self.__getstate__()
        if hasattr(cloned, "__setstate__"):
            cloned.__setstate__(deepcopy(state, memo))
            cloned._registration = None
            return cloned
        assert isinstance(state, tuple)  # FunctionTool has slots.
        attributes, slots = state
        for name, value in ((attributes or {}) | slots).items():
            if name != "_registration":
                object.__setattr__(cloned, name, deepcopy(value, memo))
        return cloned

    @property
    def source(self) -> str:
        """The implementation behind this tool: its function and the name it is called by."""
        call = self.model.call
        module = getattr(call, "__module__", None) or type(call).__module__
        qualname = getattr(call, "__qualname__", None) or type(call).__qualname__
        return f"function:{module}:{qualname}:{self.name}"

    @property
    def middleware(self) -> tuple[DescribedMiddleware, ...]:
        """Tool-scoped middleware, in execution order.

        Each entry pairs the middleware object with its description. Entries are
        built on access, so compare ``entry.middleware`` rather than the entry.

        Attaching one hook to several tools does not make its state shared.
        Registering a tool deep-copies it, which duplicates a class-based hook
        while leaving a plain function shared. State that several tools must
        share belongs in ``context.dependencies``, not on the hook.
        """

        return tuple(DescribedMiddleware(hook) for hook in self._middleware)

    def with_middleware(self, *middleware: ToolMiddleware) -> "FunctionTool":
        """Return a new FunctionTool with additional middleware appended.

        Does not modify the original tool.
        """
        cloned = deepcopy(self)
        # A different policy is a distinct grant, including for subagent tools
        # that intentionally retain the original agent during deepcopy.
        cloned._registration = None
        cloned._middleware = tuple(middleware) + self._middleware
        return cloned

    async def schemas(self, context: "Context") -> list[FunctionToolSchema]:
        return [self.schema]

    @staticmethod
    def ensure_tool(func: "Tool | Callable[..., Any]") -> "Tool":
        if not isinstance(func, Tool):
            wrapped = tool(func)
            # A fresh bound method object is created on each attribute access.
            if isinstance(func, MethodType):
                wrapped._registration = _CallableKey(wrapped.name, func.__func__, func.__self__)
            elif isinstance(func, BuiltinMethodType):
                # Builtins lack __func__, but compare by native function and receiver identity.
                wrapped._registration = (wrapped.name, func)
            else:
                wrapped._registration = _CallableKey(wrapped.name, func)
            return wrapped
        cloned = deepcopy(func)
        cloned._bind_registration(func)
        return cloned

    def register(
        self,
        stack: "ExitStack | AsyncExitStack",
        context: "Context",
        *,
        middleware: Iterable["BaseMiddleware"] = (),
    ) -> None:
        register_host(
            stack, context, self.schema.function.name, self._handler(middleware), nested=self._supports_nested
        )

    def _handler(self, middleware: Iterable[BaseMiddleware]) -> Callable[[ToolCallEvent, Context], Awaitable[None]]:
        execution: ToolExecution = self
        for hook in reversed(self._middleware):
            execution = wrap_middleware(hook, execution)
        for mw in middleware:
            execution = wrap_middleware(mw.on_tool_execution, execution)

        return partial(self._publish, execution)

    async def _publish(self, execution: ToolExecution, event: ToolCallEvent, context: Context) -> None:
        await execute_and_publish(context, event, execution, source=self.source)

    async def __call__(self, event: "ToolCallEvent", context: "Context") -> "ToolResultEvent":
        # _execute converts the tool's own TimeoutError into a result, so only
        # expiry of this invocation's deadline gets the message below.
        try:
            return await asyncio.wait_for(self._execute(event, context), timeout=self.timeout)
        except TimeoutError:
            error = TimeoutError(f"Tool {self.name!r} timed out after {self.timeout} seconds")
            return ToolErrorEvent.from_call(event, error=error)

    @cached_property
    def _callback_inputs(self) -> Serializer | None:
        return _callback_input_serializer(self.model)

    def _validate_callback(
        self, input_errors: dict[str, str], call_id: str, model: CallModel, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        # Only the root is fixed. The live provider may override a dependency on each call.
        inputs = self._callback_inputs if model is self.model else _callback_input_serializer(model)
        if inputs is None:
            assert model.serializer is not None
            return model.serializer(arguments)
        try:
            return inputs(arguments)
        except FastDependsValidationError as exc:
            # An injected field failing validation is a host failure.
            if all(field.source is None for field in exc.error_fields):
                input_errors[call_id] = str(exc.original_error)
            raise exc.original_error from None

    async def _execute(self, event: "ToolCallEvent", context: "Context") -> "ToolResultEvent":
        scope = context._tool_scope.invocation() if context._tool_scope else None
        invocation = replace(context, tool_call_id=event.id, _tool_scope=scope)
        input_errors = context._tool_scope.input_errors if context._tool_scope and event.outer_call_id else None
        try:
            validate_inputs = None
            if input_errors is not None:
                # Middleware may retry with new arguments under the same call ID.
                input_errors.pop(event.id, None)
                validate_inputs = partial(self._validate_callback, input_errors, event.id)
            result = await guarded_call(
                self.model,
                event.serialized_arguments,
                invocation,
                provider=context.dependency_provider,
                validate_inputs=validate_inputs,
            )

            return ToolResultEvent.from_call(event, result=result)

        except NestedFinal as final:
            return ToolResultEvent.from_call(event, final.result)

        # The human-input channel failing is not this tool failing: recording it
        # as a tool result would hand the model a question that was never put,
        # dressed as a tool that broke. Let it end the turn.
        except HumanInputError:
            raise
        except Exception as e:
            return ToolErrorEvent.from_call(event, error=e)
        finally:
            # Retaining a tool context must not authorize dispatch into a later turn.
            if scope:
                scope.close()


def _callback_input_serializer(model: CallModel) -> Serializer | None:
    # Keep the original serializer for direct calls and return validation.
    factory = model.serializer_cls
    serializer = model.serializer
    if type(factory) is not PydanticSerializer or serializer is None:
        return None
    return PydanticSerializer(
        pydantic_config={**(factory.config or {}), "hide_input_in_errors": True},
    )(name=serializer.name, options=list(serializer.options.values()), response_type=Parameter.empty)


@overload
def tool(
    function: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    schema: FunctionParameters | None = None,
    output_schema: Omittable[dict[str, Any] | None] = omit,
    sync_to_thread: bool = True,
    validate_output: bool = False,
    timeout: float | None = None,
    middleware: Iterable[ToolMiddleware] = (),
) -> FunctionTool: ...


@overload
def tool(
    function: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    schema: FunctionParameters | None = None,
    output_schema: Omittable[dict[str, Any] | None] = omit,
    sync_to_thread: bool = True,
    validate_output: bool = False,
    timeout: float | None = None,
    middleware: Iterable[ToolMiddleware] = (),
) -> Callable[[Callable[..., Any]], FunctionTool]: ...


def tool(
    function: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    schema: FunctionParameters | None = None,
    output_schema: Omittable[dict[str, Any] | None] = omit,
    sync_to_thread: bool = True,
    validate_output: bool = False,
    timeout: float | None = None,
    middleware: Iterable[ToolMiddleware] = (),
) -> FunctionTool | Callable[[Callable[..., Any]], FunctionTool]:
    """Expose a function as a tool, with an optional per-invocation timeout.

    By default FastDepends infers ``schema.function.output_schema`` from the
    return annotation. Pass a JSON Schema dictionary to describe the result
    yourself, or ``output_schema=None`` to disable inference. This metadata
    does not affect validation or the tool declaration sent to the model.

    With ``validate_output=True``, FastDepends validates the result against
    the return annotation. Its serializer may coerce values or reject them
    as tool errors. By default the result passes through unchanged.

    ``timeout`` is a finite positive number of seconds, or ``None`` to wait
    indefinitely. It covers the function and its dependencies, outside middleware.
    Expiry returns a ``ToolErrorEvent``; cancelling a synchronous tool's await
    does not stop the worker thread.

    When ``name`` is omitted, use the callable's ``__name__`` if it is a
    non-blank string; otherwise use its class name.
    """

    def make_tool(f: Callable[..., Any]) -> FunctionTool:
        # An object that is callable but is not meant for an agent says so
        # through its type; otherwise it would fail deep inside signature
        # inspection with a message naming neither the object nor the fix.
        if (refusal := getattr(type(f), "__ag2_tool_refusal__", None)) is not None:
            raise TypeError(refusal)
        call_model = build_model(
            f,
            sync_to_thread=sync_to_thread,
            serialize_result=validate_output,
        )

        inferred_name = getattr(f, "__name__", None)
        if not isinstance(inferred_name, str) or not inferred_name.strip():
            inferred_name = type(f).__name__

        return FunctionTool(
            call_model,
            name=name or inferred_name,
            description=description or f.__doc__ or "",
            schema=_normalize_parameters(schema, call_model),
            output_schema=_infer_output_schema(call_model) if isinstance(output_schema, Omit) else output_schema,
            timeout=timeout,
            middleware=middleware,
        )

    if function:
        return make_tool(function)
    return make_tool


def _infer_output_schema(call_model: CallModel) -> dict[str, Any] | None:
    if call_model.serializer is None:
        return None
    try:
        # FastDepends 3.1 keeps the resolved annotation separately from the
        # runtime response type when validation is off. Reuse it to avoid
        # evaluating forward references twice. Other serializers may omit it.
        resolved = getattr(call_model.serializer, "_response_annotation", None)
        annotation = resolved.value if resolved is not None else get_typed_signature(call_model.call)[1]
        result = strip_annotated(annotation)
        # A quoted PEP 695 alias can still wrap the resolved return type.
        if not isinstance(result, type):
            result = strip_annotated(getattr(result, "__value__", result))
        origin = get_origin(result) or result
        if isinstance(origin, type) and issubclass(origin, (Input, ToolResult)):
            return None
        return call_model.serializer.get_response_schema()
    except Exception:
        # Schema support is optional, including for custom serialization hooks.
        return None


def _normalize_parameters(schema: FunctionParameters | None, call_model: CallModel) -> FunctionParameters:
    if schema is not None:
        return schema
    # A no-arg callable yields {"type": "null"}, invalid as a JSON Schema object for tool
    # `parameters` for some LLM providers.
    generated = get_schema(call_model, exclude=(CONTEXT_OPTION_NAME,))
    if generated.get("type") != "object":
        return {"type": "object", "properties": {}}
    # fast-depends models **kwargs as an ordinary field, so the generated schema
    # gains a bogus property named after it and no additionalProperties. A **kwargs
    # parameter is not a real argument: drop it and advertise that extra arguments
    # are accepted, matching what the runtime already does with them.
    kwargs_name = call_model.kwargs_name
    if kwargs_name is not None:
        generated.get("properties", {}).pop(kwargs_name, None)
        generated["additionalProperties"] = True
    return generated
