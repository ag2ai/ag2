# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import hashlib
import json
from collections.abc import AsyncGenerator, Iterable
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager
from copy import copy, deepcopy
from dataclasses import replace
from functools import partial
from types import EllipsisType
from typing import Any, TypeAlias, get_args
from urllib.parse import urlsplit

import httpx2
from mcp import ClientSession
from mcp.client._input_required import run_input_required_driver
from mcp.client._probe import negotiate_auto
from mcp.client.session import ClientRequestContext
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import (
    AudioContent,
    CallToolResult,
    EmbeddedResource,
    ErrorData,
    ImageContent,
    InputRequest,
    InputRequiredResult,
    InputResponse,
    InputResponses,
    PaginatedRequestParams,
    ResourceLink,
    TextContent,
    TextResourceContents,
)
from mcp.types import Tool as MCPTool

from ag2.annotations import Context, Variable
from ag2.events import (
    BinaryInput,
    BinaryType,
    Input,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
    UrlInput,
)
from ag2.middleware import (
    BaseMiddleware,
    ToolExecution,
    ToolMiddleware,
    ToolResultType,
)
from ag2.tools import ToolResult, Toolkit
from ag2.tools.final.function_tool import (
    FunctionDefinition,
    FunctionToolSchema,
)
from ag2.tools.schemas import ToolSchema
from ag2.tools.tool import Tool
from ag2.types import (
    AudioMediaType,
    DocumentMediaType,
    ImageMediaType,
    VideoMediaType,
)

from .answering import InputRequestAnswerer, MCPAnswerPolicy
from .types import MCPServerConfig, MCPStdioServerConfig, ProtocolMode

AnyMCPConfig: TypeAlias = MCPServerConfig | MCPStdioServerConfig

_MAX_TOOL_PAGES = 1000


@asynccontextmanager
async def _mcp_session(
    config: AnyMCPConfig,
    **session_kwargs: Any,
) -> AsyncGenerator[ClientSession]:
    """Open a short-lived MCP ``ClientSession`` for one operation.

    Dispatches on the config type — HTTP/streamable-http for
    :class:`MCPServerConfig`, stdio subprocess for :class:`MCPStdioServerConfig`.

    ``session_kwargs`` are the answering callbacks for this operation (see
    :mod:`.answering`). Which ones are present is what the handshake advertises,
    so they are passed per-operation rather than fixed on the toolkit: the
    agent's human and the agent's model are reachable only from the live context
    the operation runs in.
    """
    if isinstance(config, MCPStdioServerConfig):
        params = StdioServerParameters(
            command=config.command,
            args=list(config.args or []),  # type: ignore[arg-type]
            env=config.env,
            cwd=config.cwd,
            encoding=config.encoding,
        )
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream, **session_kwargs) as session,
        ):
            await _settle_era(session, config.protocol_mode)
            yield session
    else:
        # ``httpx2``, not ``httpx``: that is the client type mcp 2.0's streamable-HTTP
        # transport takes. AG2 core stays on ``httpx`` — separate distributions with
        # separate module names, so the two coexist in one environment.
        async with (
            httpx2.AsyncClient(
                headers=config.headers,  # type: ignore[arg-type]  # Variable already resolved by _resolve_config
                timeout=config.connection_timeout,
                proxy=config.proxy,
                verify=config.verify,
            ) as client,
            streamable_http_client(
                config.server_url,  # type: ignore[arg-type]  # Variable already resolved by _resolve_config
                http_client=client,
                max_sse_event_size=config.max_sse_event_size,
            ) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream, **session_kwargs) as session,
        ):
            await _settle_era(session, config.protocol_mode)
            yield session


async def _settle_era(session: ClientSession, mode: ProtocolMode) -> None:
    """Establish which protocol revision this session speaks.

    ``"auto"`` asks the server (``server/discover``) and falls back to the
    handshake, so a modern-era server is met on the modern era — which is what
    lets a server return a question as the *result* of a call rather than over a
    standalone request. ``"legacy"`` performs the handshake only.
    """
    if mode == "auto":
        await negotiate_auto(session)
        return
    await session.initialize()


async def _dispatch_input_request(
    session: ClientSession, key: str, request: "InputRequest"
) -> "InputResponse | ErrorData":
    """Route one embedded input request through this session's answering callbacks.

    The same callback table the standalone server-to-client RPCs go through, so
    the handshake and modern eras cannot disagree about who answers what.
    """
    ctx = ClientRequestContext(
        session=session,
        request_id=key,
        meta=request.params.meta if request.params else None,
    )
    return await session.dispatch_input_request(ctx, request)


async def _retry_call(
    session: ClientSession,
    name: str,
    arguments: dict[str, Any],
    responses: "InputResponses | None",
    state: str | None,
) -> "CallToolResult | InputRequiredResult":
    """Re-issue the original call carrying the answers and the echoed state."""
    return await session.call_tool(
        name,
        arguments,
        input_responses=responses,
        request_state=state,
        allow_input_required=True,
    )


class _MCPProxyTool(Tool):
    """A function-tool-shaped proxy that forwards calls to a remote MCP server."""

    __slots__ = ("name", "schema", "_config", "_middleware", "_answering", "_remote_name")

    declared_in_code = False

    def __init__(
        self,
        config: AnyMCPConfig,
        raw_tool: MCPTool,
        *,
        tool_name_prefix: str = "",
        middleware: tuple[ToolMiddleware, ...] = (),
        answering: MCPAnswerPolicy,
    ) -> None:
        self._config = config
        self._middleware = middleware
        self._answering = answering
        # Two names for one tool: the remote one the server knows, and the
        # (possibly prefixed) local one the agent and the LLM see.
        self._remote_name = raw_tool.name
        self.name = f"{tool_name_prefix}{raw_tool.name}"
        self.schema = FunctionToolSchema(
            function=FunctionDefinition(
                name=self.name,
                description=raw_tool.description or "",
                parameters=dict(raw_tool.input_schema or {}),
            )
        )

    async def schemas(self, context: "Context") -> list[FunctionToolSchema]:
        return [self.schema]

    def register(
        self,
        stack: "ExitStack | AsyncExitStack",
        context: "Context",
        *,
        middleware: Iterable["BaseMiddleware"] = (),
    ) -> None:
        execution: ToolExecution = self
        for hook in reversed(self._middleware):
            execution = _wrap_middleware(hook, execution)
        for mw in middleware:
            execution = _wrap_middleware(mw.on_tool_execution, execution)

        async def execute(event: "ToolCallEvent", context: "Context") -> None:
            source = f"mcp:{_endpoint(_resolve_config(self._config, context))}:{self._remote_name}"
            result = await execution(event.handled_by(source), context)
            await context.send(result)

        # ``Event.field == value`` builds a Condition at runtime; mypy sees ``bool``.
        stack.enter_context(context.stream.where(ToolCallEvent.name == self.name).sub_scope(execute))

    async def __call__(self, event: "ToolCallEvent", context: "Context") -> "ToolResultEvent | ToolErrorEvent":
        try:
            resolved = _resolve_config(self._config, context)
            answerer = InputRequestAnswerer(self._answering, context)
            async with _mcp_session(resolved, **answerer.session_kwargs()) as session:
                result = await self._call(session, event, answerer)

        except Exception as e:
            return ToolErrorEvent.from_call(event, error=_unwrap(e))

        if result.is_error:
            return ToolErrorEvent.from_call(event, error=RuntimeError(str(result)))

        return ToolResultEvent.from_call(event, result=_extract_content(result))

    async def _call(
        self,
        session: ClientSession,
        event: "ToolCallEvent",
        answerer: InputRequestAnswerer,
    ) -> CallToolResult:
        """One ``tools/call``, answering and retrying for as long as the server asks.

        The whole loop lives inside the single operation that already opened the
        session, so nothing has to be held between calls: the pause is happening
        on the *remote* server and this end is simply waiting. ``request_state``
        is echoed back byte-exact and never inspected — it is the server's own
        sealed state, not ours to read.
        """
        arguments = event.serialized_arguments
        first = await session.call_tool(self._remote_name, arguments, allow_input_required=True)
        if not isinstance(first, InputRequiredResult):
            return first
        # A bound on the rounds, so a server that re-asks the same thing forever
        # ends the call with an error naming that rather than looping the agent.
        return await run_input_required_driver(
            first,
            dispatch=partial(_dispatch_input_request, session),
            retry=partial(_retry_call, session, self._remote_name, arguments),
            max_rounds=self._answering.max_rounds,
        )


class MCPToolkit(Toolkit):
    """Expose the tools of an MCP server as ordinary local tools.

    Accepts either:

    * a URL string or :class:`MCPServerConfig` for a remote (streamable-http)
      server, or
    * an :class:`MCPStdioServerConfig` for a locally-launched server
      communicating over stdin/stdout.

    Tool discovery is lazy: the first call to :meth:`schemas` performs the
    MCP handshake, lists the server's tools, and registers a proxy for each
    one. The agent never sees that these are MCP tools — they look and behave
    like ordinary :class:`FunctionTool` instances.

    Discovery is reused while the resolved configuration stays the same. A
    changed configuration replaces the cached remote tools; concurrent agent
    turns retain their own discovered tool snapshots. Each discovered tool is
    pinned to the configuration that discovered it, including resolved
    ``Variable`` values such as arguments, environment and headers, so a call
    always reaches the server that advertised the tool. A value that changes
    between turns, like a rotated token, applies from the next discovery.

    Set ``tool_name_prefix`` on the config to namespace the agent-visible tool
    names, so that two servers exposing the same generic name (``search``) do
    not collide locally. The prefix never reaches the server: discovery
    filters (``allowed_tools`` / ``blocked_tools``) and the outbound
    ``call_tool`` request both use the server's original names.

    A server may answer a tool call by asking for something instead of returning
    a result — a question for the user, a model completion, the client's roots.
    Whatever ``answering`` enables is answered inside the same operation that
    opened the session and the call is retried, so nothing is held between calls:
    the pause is on the remote server and this end is simply waiting.

    Args:
        server: The server to reach — a URL string, an :class:`MCPServerConfig`
            for a remote one, or an :class:`MCPStdioServerConfig` for one
            launched as a local subprocess.
        middleware: Tool middleware applied to every call made through this
            toolkit.
        answering: Which of the operator's own resources this server may use.
            With none passed, nothing is advertised and nothing is answered.
    """

    config: "AnyMCPConfig"
    """The resolved configuration of the server this toolkit reaches."""

    answering: MCPAnswerPolicy
    """Which of the operator's own resources this server may use."""

    __slots__ = ("config", "answering", "_discovered_config", "_discover_lock")

    def __init__(
        self,
        server: str | MCPServerConfig | MCPStdioServerConfig,
        *,
        middleware: Iterable[ToolMiddleware] = (),
        answering: MCPAnswerPolicy | None = None,
    ) -> None:
        if isinstance(server, str):
            server = MCPServerConfig(server_url=server)
        self.config: AnyMCPConfig = server
        self.answering = answering if answering is not None else MCPAnswerPolicy()
        self._discovered_config: AnyMCPConfig | None = None
        self._discover_lock = asyncio.Lock()

        label = server.server_label if isinstance(server.server_label, str) else ""
        super().__init__(
            name=label or "mcp_toolkit",
            middleware=middleware,
        )

    async def schemas(self, context: "Context") -> Iterable[ToolSchema]:
        # Keep the published members consistent with these schemas even when
        # a locally added tool yields while producing its own schema.
        async with self._discover_lock:
            await self._discover_tools(context)
            return await super().schemas(context)

    def _snapshot(self) -> "MCPToolkit":
        snapshot = copy(self)
        # A default factory may return a different value on the next lookup.
        # Generating schemas on a pruned copy must not rediscover dropped tools.
        if self._discovered_config is not None:
            snapshot.config = self._discovered_config
        return snapshot

    async def _discover_tools(self, context: "Context") -> None:
        # Own the mutable lists/dicts too: changing a caller's allowlist or
        # headers must not also change the configuration we compare against.
        resolved = deepcopy(_resolve_config(self.config, context))
        if self._discovered_config != resolved:
            async with _mcp_session(resolved) as session:
                page = await session.list_tools()
                raw_tools = list(page.tools)
                seen_cursors: set[str] = set()
                runaway: str | None = None
                while (cursor := page.next_cursor) is not None:
                    if cursor in seen_cursors:
                        runaway = "MCP server returned a repeated pagination cursor while listing tools"
                        break
                    if len(seen_cursors) + 1 >= _MAX_TOOL_PAGES:
                        runaway = f"MCP server did not end tools/list pagination within {_MAX_TOOL_PAGES} pages"
                        break
                    seen_cursors.add(cursor)
                    page = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
                    raw_tools.extend(page.tools)

            if runaway is not None:
                raise RuntimeError(runaway)

            # All already resolved (Variable -> concrete) by _resolve_config above.
            allowed = resolved.allowed_tools
            blocked = set(resolved.blocked_tools or [])  # type: ignore[arg-type]
            prefix: str = resolved.tool_name_prefix  # type: ignore[assignment]
            tools = {name: tool for name, tool in self._tools.items() if not isinstance(tool, _MCPProxyTool)}

            for raw in raw_tools:
                # Filters match the server's own names, before any prefixing.
                if allowed is not None and raw.name not in allowed:  # type: ignore[operator]
                    continue
                if raw.name in blocked:
                    continue
                # Pin the proxy to the configuration that advertised the tool: re-resolving
                # the template per call could reach a different server (default_factory).
                proxy = _MCPProxyTool(
                    config=resolved,
                    raw_tool=raw,
                    tool_name_prefix=prefix,
                    middleware=self._middleware,
                    answering=self.answering,
                )
                tools.setdefault(proxy.name, proxy)

            # Replace the previous remote tools only after discovery succeeds.
            self._tools = tools
            self._discovered_config = resolved


def _unwrap(error: Exception) -> Exception:
    """Peel task-group wrappers off a lone failure.

    A ``ClientSession`` runs its receive loop inside a task group, so anything
    raised while the session is open — the round bound being reached, a server
    refusing an input request — arrives here inside one ``ExceptionGroup`` per
    nesting level. The group's own message names nothing ("unhandled errors in a
    TaskGroup"), and that message is what the agent would otherwise be told the
    call failed for. A group carrying more than one failure is left alone:
    picking one of several would hide the rest.
    """
    while isinstance(error, ExceptionGroup) and len(error.exceptions) == 1:
        error = error.exceptions[0]
    return error


def _wrap_middleware(hook: "ToolMiddleware", inner: "ToolExecution") -> "ToolExecution":
    async def call(event: "ToolCallEvent", context: "Context") -> "ToolResultType":
        return await hook(inner, event, context)

    return call


def _extract_content(result: CallToolResult) -> ToolResult:
    """Convert MCP ``tools/call`` content blocks into a typed ``ToolResult``.

    Each MCP ``ContentBlock`` variant is mapped to the closest AG2 ``Input``
    type so non-text content (images, audio, blobs, resource links) reaches
    the agent / LLM without further unpacking.
    """
    parts = result.content
    if not parts:
        return ToolResult(result.model_dump_json(exclude_none=True))

    inputs: list[Input] = []
    for p in parts:
        if isinstance(p, TextContent):
            inputs.append(TextInput(content=p.text))
        elif isinstance(p, ImageContent):
            inputs.append(
                BinaryInput(
                    data=base64.b64decode(p.data),
                    media_type=p.mime_type,
                    kind=BinaryType.IMAGE,
                )
            )
        elif isinstance(p, AudioContent):
            inputs.append(
                BinaryInput(
                    data=base64.b64decode(p.data),
                    media_type=p.mime_type,
                    kind=BinaryType.AUDIO,
                )
            )
        elif isinstance(p, ResourceLink):
            inputs.append(UrlInput(url=str(p.uri), kind=_kind_from_mime(p.mime_type)))
        elif isinstance(p, EmbeddedResource):
            resource = p.resource
            if isinstance(resource, TextResourceContents):
                inputs.append(TextInput(content=resource.text))
            else:
                inputs.append(
                    BinaryInput(
                        data=base64.b64decode(resource.blob),
                        media_type=resource.mime_type or "application/octet-stream",
                        kind=_kind_from_mime(resource.mime_type),
                    )
                )
        else:
            # Future ContentBlock variant — preserve as JSON text rather than drop.
            inputs.append(TextInput(content=p.model_dump_json(exclude_none=True)))
    return ToolResult(parts=inputs)


_KIND_BY_MIME: dict[str, BinaryType] = {
    **dict.fromkeys(get_args(ImageMediaType), BinaryType.IMAGE),
    **dict.fromkeys(get_args(AudioMediaType), BinaryType.AUDIO),
    **dict.fromkeys(get_args(VideoMediaType), BinaryType.VIDEO),
    **dict.fromkeys(get_args(DocumentMediaType), BinaryType.DOCUMENT),
}


def _kind_from_mime(mime: str | None) -> BinaryType:
    if not mime:
        return BinaryType.BINARY
    return _KIND_BY_MIME.get(mime, BinaryType.BINARY)


def _resolve_value(value: Any, context: "Context") -> Any:
    if not isinstance(value, Variable):
        return value
    name = value.name
    if name in context.variables:
        return context.variables[name]
    if value.default is not Ellipsis:
        return value.default
    # `is not Ellipsis` is the same test, but only `isinstance` narrows the
    # `EllipsisType` out of the union for the call below.
    if not isinstance(value.default_factory, EllipsisType):
        return value.default_factory()
    raise KeyError(f"Context variable {name!r} not found and no default provided")


def _endpoint(config: AnyMCPConfig) -> str:
    """Which server a resolved ``config`` reaches, without the secrets a URL, headers, or env may carry.

    An HTTP server is its URL minus credentials and query, plus a digest when
    credentials, headers, query parameters, or proxy settings distinguish it.
    A stdio server is its command plus a digest of its arguments, working
    directory, and environment variables.
    """
    if isinstance(config, MCPStdioServerConfig):
        argv = config.args if isinstance(config.args, list) else []
        cwd = str(config.cwd) if config.cwd is not None else None
        env = sorted(config.env.items()) if isinstance(config.env, dict) else None
        payload = json.dumps({"args": argv, "cwd": cwd, "env": env}, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
        return f"{config.command}#{digest}"

    url = urlsplit(str(config.server_url))
    userinfo, _, hostport = url.netloc.rpartition("@")
    base = f"{url.scheme}://{hostport}{url.path}"

    headers: dict[str, str] = {}
    if isinstance(config.headers, dict):
        headers = {k.lower(): v for k, v in config.headers.items()}
    if isinstance(config.authorization_token, str) and config.authorization_token and "authorization" not in headers:
        headers["authorization"] = f"Bearer {config.authorization_token}"

    extra: dict[str, Any] = {}
    if userinfo:
        extra["userinfo"] = userinfo
    if url.query:
        extra["query"] = url.query
    if headers:
        extra["headers"] = sorted(headers.items())
    if config.proxy:
        extra["proxy"] = config.proxy

    if not extra:
        return base
    payload = json.dumps(extra, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return f"{base}#{digest}"


def _resolve_config(config: AnyMCPConfig, context: "Context") -> AnyMCPConfig:
    if isinstance(config, MCPStdioServerConfig):
        return replace(
            config,
            command=_resolve_value(config.command, context),
            args=list(_resolve_value(config.args, context) or []),
            env=_resolve_value(config.env, context),
            cwd=_resolve_value(config.cwd, context),
            server_label=_resolve_value(config.server_label, context) or "",
            description=_resolve_value(config.description, context),
            allowed_tools=_resolve_value(config.allowed_tools, context),
            blocked_tools=_resolve_value(config.blocked_tools, context),
            tool_name_prefix=_resolve_value(config.tool_name_prefix, context) or "",
        )

    headers = dict(_resolve_value(config.headers, context) or {})
    auth = _resolve_value(config.authorization_token, context)
    if auth and not any(key.lower() == "authorization" for key in headers):
        headers["Authorization"] = f"Bearer {auth}"

    return replace(
        config,
        server_url=_resolve_value(config.server_url, context),
        server_label=_resolve_value(config.server_label, context) or "",
        authorization_token=auth,
        description=_resolve_value(config.description, context),
        allowed_tools=_resolve_value(config.allowed_tools, context),
        blocked_tools=_resolve_value(config.blocked_tools, context),
        tool_name_prefix=_resolve_value(config.tool_name_prefix, context) or "",
        headers=headers or None,
    )
