# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Awaitable, Callable, Hashable, Mapping, Sequence
from contextlib import AsyncExitStack
from copy import copy
from dataclasses import dataclass, field, is_dataclass
from functools import partial
from types import GenericAlias
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, TypeAlias, get_type_hints, overload

from fast_depends.core import CallModel
from fast_depends.pydantic.schema import get_schema
from mcp.server.context import ServerRequestContext
from mcp.server.mcpserver.context import Context as ResolverContext
from mcp.server.mcpserver.resolve import Resolve, build_resolver_plans, find_resolved_parameters, resolve_arguments
from mcp.types import (
    CallToolResult,
    ContentBlock,
    InputRequiredResult,
    InputResponseRequestParams,
    TextContent,
    ToolAnnotations,
)
from mcp.types import Tool as MCPTool
from pydantic import BaseModel, JsonValue

from ag2._invocation import copy_call_arguments, execute_call, guarded_call, prepare_call
from ag2.annotations import ContextField, Variable
from ag2.context import ConversationContext
from ag2.response import ResponseSchema
from ag2.tools.builtin._resolve import resolve_variable
from ag2.utils import CONTEXT_OPTION_NAME, build_model

from ._async import call_user_fn
from .info import object_output_schema
from .mappers import to_structured_dict

if TYPE_CHECKING:
    from mcp.server.mcpserver.resolve import _ResolverPlan
else:
    # Keep MCPFunctionTool's type hints resolvable without a private runtime import.
    _ResolverPlan = object

# What a handler may return; :func:`to_call_result` maps each arm onto the wire.
# Any dataclass is accepted too, alongside ``BaseModel``: it has no runtime type
# to name here, and naming it would cost this alias its resolvability.
ToolResult: TypeAlias = (
    CallToolResult | str | ContentBlock | Sequence[ContentBlock] | Mapping[str, JsonValue] | BaseModel
)

# The MCP request context handed to a handler (``None`` outside a live request).
ToolContext: TypeAlias = "ServerRequestContext[Any, Any] | MCPExecutionContext | ConversationContext | None"

# Answers and verified state carried by a retry of a tool with resolved inputs.
InputRound: TypeAlias = "InputResponseRequestParams | None"

# A per-request view of a tool's ``_meta``, applied when the tool list is built.
# Some metadata is addressed to a capability the requesting client may not have,
# and is worth withholding from one that has not got it; what that means belongs
# to whoever owns the key, so this module only takes the callable.
MetaFilter: TypeAlias = Callable[["Mapping[str, Any] | None"], "Mapping[str, Any] | None"]

# The live MCP request context is stored in the request-scoped dependency map
# under this private key. The key is intentionally not a string: applications may
# use string dependency names, while this is internal protocol plumbing.
MCP_REQUEST_CONTEXT_DEP = object()

# An app notification names neither the tool nor the call. The stamp lets a
# document shared by several tools identify which one produced the result.
TOOL_META_KEY = "ai.ag2/tool"


@dataclass(slots=True)
class MCPExecutionContext:
    """The request-scoped values one MCP request resolves against.

    Built per request from :class:`~ag2.mcp.AskContext`, so a ``Variable``, an
    injected dependency or a :data:`MCPRequestContext` parameter resolves the
    same way on a tool call and on the parallel resource read — while staying
    two distinct requests that share no mutable turn state.
    """

    variables: dict[str, Any] = field(default_factory=dict)
    dependencies: dict[Any, Any] = field(default_factory=dict)


class MCPRequestContextField(ContextField):
    def use(self, /, **kwargs: Any) -> dict[str, Any]:
        if ctx := kwargs.get(CONTEXT_OPTION_NAME):
            assert self.param_name
            if isinstance(ctx, ConversationContext | MCPExecutionContext):
                kwargs[self.param_name] = ctx.dependencies.get(MCP_REQUEST_CONTEXT_DEP)
            else:
                kwargs[self.param_name] = ctx
        return kwargs


def resolve_context_value(value: Any, context: "MCPExecutionContext | ConversationContext | None") -> Any:
    """``value`` with any ``Variable`` inside it resolved against ``context``.

    Returns ``value`` untouched when there is no context — every listing and read
    path has one only inside a live request.
    """
    if context is None:
        return value
    if isinstance(value, Variable):
        return resolve_variable(value, context)
    if isinstance(value, BaseModel):
        return value.model_dump(by_alias=True, exclude_none=True)
    if isinstance(value, Mapping):
        return {key: resolve_context_value(item, context) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(resolve_context_value(item, context) for item in value)
    if isinstance(value, list):
        return [resolve_context_value(item, context) for item in value]
    return value


async def call_with_context(fn: Callable[..., Any], context: "MCPExecutionContext | ConversationContext") -> Any:
    """Invoke ``fn`` through ``fast_depends`` so its annotations resolve.

    For a callable the protocol calls with no arguments of its own — a resource
    reader, an app content provider — where the only inputs are what the
    ``Variable``, ``Depends``/``Inject`` and :data:`MCPRequestContext`
    annotations ask for.
    """
    call_model = build_model(fn, serialize_result=False)
    # `asolve` annotates each keyword as a `dict[str, Any]`; the values really are arbitrary.
    options: dict[str, Any] = {CONTEXT_OPTION_NAME: context}
    async with AsyncExitStack() as stack:
        return await call_model.asolve(
            **options,
            stack=stack,
            cache_dependencies={},
        )


# A tool handler receives the call's ``arguments`` and the live MCP request
# context. Sync or async.
ToolHandler: TypeAlias = Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult] | ToolResult]


# Annotate a ``@mcp_tool`` function parameter (any name) with this to receive
# the live MCP request context — session, client params, lifespan state:
#   async def my_tool(x: str, ctx: MCPRequestContext) -> ...
# Mirrors ``ag2.annotations.Context``; the parameter is excluded from the
# advertised ``inputSchema``.
MCPRequestContext = Annotated[ServerRequestContext[Any, Any], MCPRequestContextField(cast=False)]


@dataclass(frozen=True, slots=True)
class MCPFunctionTool:
    """A deterministic MCP tool served next to the agent's ``ask`` tool.

    Usually produced by :func:`mcp_tool`. Constructed directly, ``handler`` takes
    the raw ``tools/call`` ``arguments`` dict and the MCP request context, and
    returns any :data:`ToolResult`.

    ``input_schema`` / ``output_schema`` are advertised in ``tools/list``, as are
    ``title`` and ``annotations`` (``mcp.types.ToolAnnotations`` behavior hints
    such as ``readOnlyHint``). ``meta`` reaches ``_meta``, the protocol's
    extension slot; an empty one is not sent at all.

    A tool made by :func:`mcp_tool` (or ``@app.tool``) stays callable as the
    function it wraps, so a unit test can call it directly: ``await
    increment(1, by=2)``. Nothing MCP-specific happens on that path — no schema
    validation, no resolver, no result mapping. A tool constructed from a
    ``handler`` has no such function; drive it with :meth:`call`.

    ``handler`` takes already-resolved arguments. Use :meth:`call` to run MCP
    resolvers, handle input rounds, and format the result for the wire.

    It is not an agent tool: ``Agent(tools=[...])`` refuses it with a
    ``TypeError`` saying so.
    """

    # Read by ``ag2.tools.tool`` to refuse this object with a message that says
    # what to do, rather than failing deep inside signature inspection.
    __ag2_tool_refusal__: ClassVar[str] = (
        "An MCPFunctionTool (from @mcp_tool or @app.tool) is served to MCP clients, not given to an Agent. "
        "Register it with MCPServer(tools=...) or, for an app, MCPServer(apps=...); "
        "to give the same function to an agent, decorate it with @tool instead."
    )

    name: str
    description: str
    handler: ToolHandler
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object"})
    title: str | Variable | None = None
    annotations: ToolAnnotations | Variable | None = None
    output_schema: dict[str, Any] | None = None
    meta: Mapping[str, Any] | None = None
    _function: Callable[..., Any] | None = field(default=None, init=False, repr=False)
    _resolve_model: CallModel | None = field(default=None, init=False, repr=False)
    _resolved_params: Mapping[str, tuple[Resolve, bool]] = field(default_factory=dict, init=False, repr=False)
    _resolver_plans: "Mapping[Hashable, _ResolverPlan]" = field(default_factory=dict, init=False, repr=False)
    _app_bound: bool = field(default=False, init=False, repr=False)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the wrapped function directly, bypassing MCP entirely.

        Returns whatever the function returns — a coroutine for an ``async def``.

        Raises:
            TypeError: The tool was constructed from a ``handler`` rather than
                by :func:`mcp_tool`, so there is no function to call.
        """
        if self._function is None:
            raise TypeError(
                f"MCPFunctionTool {self.name!r} was built from a handler, not by @mcp_tool, so it wraps no function "
                "to call directly; use `await tool.call(arguments)` instead."
            )
        return self._function(*args, **kwargs)

    def _mcp_tool(
        self, context: MCPExecutionContext | ConversationContext | None = None, meta_filter: "MetaFilter | None" = None
    ) -> MCPTool:
        meta = resolve_context_value(self.meta if meta_filter is None else meta_filter(self.meta), context)
        return MCPTool(
            name=self.name,
            description=self.description,
            inputSchema=self.input_schema,
            outputSchema=self.output_schema,
            title=resolve_context_value(self.title, context),
            annotations=resolve_context_value(self.annotations, context),
            _meta=dict(meta) if meta else None,
        )

    def _bind_to_app(
        self,
        *,
        meta: Mapping[str, Any],
        title: str | None,
        annotations: ToolAnnotations | None,
    ) -> "MCPFunctionTool":
        # A shallow copy keeps the decorator's resolver bindings as well as
        # the constructor fields. Binding an app must not modify the source tool.
        tool = copy(self)
        object.__setattr__(tool, "meta", {**(self.meta or {}), **meta})
        if title is not None:
            object.__setattr__(tool, "title", title)
        if annotations is not None:
            object.__setattr__(tool, "annotations", annotations)
        if not self._app_bound:
            object.__setattr__(tool, "handler", partial(_call_app_handler, self.handler, self.name))
            object.__setattr__(tool, "_app_bound", True)
        return tool

    async def call(
        self,
        arguments: dict[str, Any],
        request_context: ToolContext = None,
        *,
        input_round: InputRound = None,
    ) -> "CallToolResult | InputRequiredResult":
        if self._resolve_model is None:
            return to_call_result(await call_user_fn(self.handler, arguments, request_context))

        caller_arguments = copy_call_arguments(arguments)
        resolved_names = self._resolved_params.keys()
        model = prepare_call(self._resolve_model, caller_arguments, resolved_names=resolved_names)
        resolved = await resolve_arguments(
            self._resolved_params,
            self._resolver_plans,
            caller_arguments,
            ResolverContext(request_context=_server_request_context(request_context), input_params=input_round),
        )
        if isinstance(resolved, InputRequiredResult):
            return resolved
        if resolved.keys() != resolved_names:
            raise ValueError("MCP resolver outputs do not match the declared resolved parameters")
        result = await execute_call(model, caller_arguments, _execution_context(request_context), resolved=resolved)
        final = to_call_result(result)
        return _stamp_app_result(final, self.name) if self._app_bound else final


async def _call_app_handler(
    handler: ToolHandler, name: str, arguments: dict[str, Any], request_context: ToolContext
) -> CallToolResult:
    return _stamp_app_result(to_call_result(await call_user_fn(handler, arguments, request_context)), name)


def _stamp_app_result(result: CallToolResult, name: str) -> CallToolResult:
    meta = dict(result.meta or {})
    if TOOL_META_KEY in meta:
        return result
    meta[TOOL_META_KEY] = name
    return result.model_copy(update={"meta": meta})


def _execution_context(context: ToolContext) -> ConversationContext | MCPExecutionContext:
    if isinstance(context, ConversationContext | MCPExecutionContext):
        return context
    return MCPExecutionContext(dependencies={MCP_REQUEST_CONTEXT_DEP: context})


def _bind(model: CallModel) -> ToolHandler:
    async def handler(arguments: dict[str, Any], request_context: ToolContext) -> ToolResult:
        result: ToolResult = await guarded_call(model, arguments, _execution_context(request_context))
        return result

    return handler


def _server_request_context(context: ToolContext) -> "ServerRequestContext[Any, Any] | None":
    if isinstance(context, MCPExecutionContext):
        value = context.dependencies.get(MCP_REQUEST_CONTEXT_DEP)
        return value if isinstance(value, ServerRequestContext) else None
    return context if isinstance(context, ServerRequestContext) else None


def to_call_result(result: "ToolResult") -> CallToolResult:
    """Map a handler's return onto a ``tools/call`` result.

    Ordered by how much is derived: a ``CallToolResult`` is already the answer,
    and is also how a handler states its text and its data separately.
    """
    if isinstance(result, CallToolResult):
        return result
    if isinstance(result, str):
        return CallToolResult(content=[TextContent(type="text", text=result)])
    if isinstance(result, ContentBlock):
        return CallToolResult(content=[result])
    if isinstance(result, Mapping):
        data = dict(result)
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(data, default=str))],
            structuredContent=data,
        )
    if isinstance(result, Sequence):
        return CallToolResult(content=list(result))
    # A dataclass lands here, which is why this arm is wider than the alias.
    structured = to_structured_dict(result)
    if structured is None:
        raise TypeError(f"A tool handler cannot return {type(result).__name__}; see ag2.mcp.tools.ToolResult.")
    # ``str()`` and not the JSON dump: a type defining ``__str__`` is saying what
    # a reader should see, and a model is the reader here.
    return CallToolResult(content=[TextContent(type="text", text=str(result))], structuredContent=structured)


def derive_output_schema(f: Callable[..., Any]) -> dict[str, Any] | None:
    """The ``outputSchema`` implied by ``f``'s return annotation, or ``None``.

    Only a model or dataclass describes an object, which is what MCP requires
    ``structuredContent`` to be; every other annotation — ``CallToolResult``
    included — advertises none rather than failing.
    """
    try:
        annotation = get_type_hints(f).get("return")
    except Exception:  # pragma: no cover - a forward reference to a name that never resolves
        return None
    # Excluded before ``issubclass`` sees it: until 3.11 ``isinstance(list[int], type)``
    # was ``True`` while ``issubclass(list[int], X)`` raised.
    if not isinstance(annotation, type) or isinstance(annotation, GenericAlias):
        return None
    if issubclass(annotation, CallToolResult) or issubclass(annotation, ContentBlock):
        return None
    if not (issubclass(annotation, BaseModel) or is_dataclass(annotation)):
        return None
    return object_output_schema(ResponseSchema(annotation, embed=False))


@overload
def mcp_tool(
    function: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    title: str | Variable | None = None,
    annotations: ToolAnnotations | Variable | None = None,
    output_schema: dict[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    sync_to_thread: bool = True,
) -> MCPFunctionTool: ...


@overload
def mcp_tool(
    function: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    title: str | Variable | None = None,
    annotations: ToolAnnotations | Variable | None = None,
    output_schema: dict[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    sync_to_thread: bool = True,
) -> Callable[[Callable[..., Any]], MCPFunctionTool]: ...


def mcp_tool(
    function: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    title: str | Variable | None = None,
    annotations: ToolAnnotations | Variable | None = None,
    output_schema: dict[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    sync_to_thread: bool = True,
) -> MCPFunctionTool | Callable[[Callable[..., Any]], MCPFunctionTool]:
    """Turn a function into a :class:`MCPFunctionTool` served alongside the agent's ``ask``.

    The tool ``name`` defaults to the function name, ``description`` to its
    docstring, ``input_schema`` is derived from the typed signature and
    ``output_schema`` from the return annotation. The function returns any
    :data:`ToolResult`. A parameter annotated with :data:`MCPRequestContext`
    receives the live request context and is excluded from the advertised
    schema. Pass the result in ``MCPServer(tools=[...])``.

    A parameter annotated ``Annotated[T, Resolve(fn)]`` is filled by the MCP
    resolver protocol and omitted from the advertised input schema. A resolver
    may request elicitation, sampling, or client roots before the tool body runs.

    Args:
        function: The function (when used as a bare ``@mcp_tool``).
        name: Tool name. Defaults to the function name.
        description: Tool description. Defaults to the function docstring.
        title: Human-readable display name for ``tools/list``; a ``Variable``
            is resolved per request.
        annotations: ``mcp.types.ToolAnnotations`` behavior hints
            (``readOnlyHint``, ``destructiveHint``, …) for the host; a
            ``Variable`` is resolved per request.
        output_schema: Overrides the schema derived from the return annotation.
        meta: ``_meta`` to advertise on the tool.
        sync_to_thread: Run a sync function in a worker thread.
    """

    def make(f: Callable[..., Any]) -> MCPFunctionTool:
        call_model = build_model(f, sync_to_thread=sync_to_thread, serialize_result=False)
        resolved_params = find_resolved_parameters(f)
        schema = get_schema(call_model, exclude=(CONTEXT_OPTION_NAME, *resolved_params))
        if schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        tool = MCPFunctionTool(
            name=name or f.__name__,
            description=description or f.__doc__ or "",
            handler=_bind(call_model),
            input_schema=schema,
            title=title,
            annotations=annotations,
            output_schema=output_schema if output_schema is not None else derive_output_schema(f),
            meta=meta,
        )
        object.__setattr__(tool, "_function", f)
        if resolved_params:
            plans = build_resolver_plans(resolved_params, set(schema.get("properties") or ()))
            object.__setattr__(tool, "_resolve_model", call_model)
            object.__setattr__(tool, "_resolved_params", resolved_params)
            object.__setattr__(tool, "_resolver_plans", plans)
        return tool

    if function is not None:
        return make(function)
    return make


class ToolProvider:
    """Serves a fixed set of custom :class:`MCPFunctionTool` over MCP.

    Unlike resources/prompts, MCP exposes a single ``tools/call`` handler, so this
    provider does not self-register decorators; :class:`~ag2.mcp.MCPServer` merges
    it into the one tool list / dispatcher it already owns.
    """

    __slots__ = ("_tools", "_by_name")

    def __init__(self, tools: Sequence[MCPFunctionTool]) -> None:
        self._tools = tuple(tools)
        self._by_name = {t.name: t for t in self._tools}

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._by_name)

    def list_mcp_tools(
        self, context: MCPExecutionContext | ConversationContext | None = None, meta_filter: "MetaFilter | None" = None
    ) -> list[MCPTool]:
        """The advertised tools, with ``meta_filter`` applied to each one's ``_meta``.

        The filter is per request, because whether a key is worth sending can
        depend on what the requesting client advertised.
        """
        return [t._mcp_tool(context, meta_filter) for t in self._tools]

    def has(self, name: str) -> bool:
        return name in self._by_name

    def input_schema(self, name: str) -> dict[str, Any]:
        """The JSON Schema advertised for ``name``."""
        return self._by_name[name].input_schema

    async def call(
        self,
        name: str,
        arguments: dict[str, Any],
        request_context: ToolContext = None,
        *,
        input_round: InputRound = None,
    ) -> "CallToolResult | InputRequiredResult":
        return await self._by_name[name].call(arguments, request_context, input_round=input_round)
