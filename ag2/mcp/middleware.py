# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A hook around ``tools/call``, for extensions that act before and after a tool runs.

Pass middleware to :class:`~ag2.mcp.MCPServer`::

    async def audit(call: ToolCall, call_next: CallNextTool) -> ToolCallResult:
        result = await call_next(call)
        log.info("tool %s returned isError=%s", call.name, getattr(result, "is_error", None))
        return result


    server = MCPServer(agent, middleware=[audit])

Only ``tools/call`` passes through it: ``tools/list``, resources and prompts never
do. Middleware runs in list order, the first one outermost, around the server's own
dispatch (input validation, then the tool or the agent). A middleware may return
without calling ``call_next``, in which case nothing runs, and may return a
different result than the one it was given. It is AG2's own seam rather than the
``mcp`` SDK's ``Server.middleware``, which is provisional upstream and sees every
method as raw JSON; see ADR 0047.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from mcp.server.context import ServerRequestContext
from mcp.types import CallToolResult, InputRequiredResult

# What ``tools/call`` answers: a result, or a request for more input (SEP-2322).
ToolCallResult = CallToolResult | InputRequiredResult


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One ``tools/call`` request, as a middleware sees it.

    Attributes:
        name: The tool being called.
        arguments: The call's arguments, ``{}`` when the client sent none.
        meta: The request's ``params._meta``, ``{}`` when absent. This is where
            protocol extensions carry per-call data.
        request_context: The SDK's request context, for the session, the
            client's capabilities and the lifespan state.

    ``call_next`` dispatches the ``name`` and ``arguments`` of the ``ToolCall``
    it is given, so a middleware may pass on a modified copy
    (``dataclasses.replace``). A resumed round's ``inputResponses`` and
    ``requestState`` always come from the original request.
    """

    name: str
    arguments: dict[str, Any]
    meta: dict[str, Any]
    request_context: ServerRequestContext[Any, Any]


# Run the rest of the chain, ending in the tool itself.
CallNextTool = Callable[[ToolCall], Awaitable[ToolCallResult]]

# ``async def middleware(call, call_next) -> ToolCallResult``.
#
# A middleware that raises is treated like a tool that raises: an ``MCPError``
# reaches the client as a JSON-RPC error, anything else as a tool error.
ToolCallMiddleware = Callable[[ToolCall, CallNextTool], Awaitable[ToolCallResult]]


class _Link:
    """One middleware bound to the rest of the chain, so it can be called as ``CallNextTool``.

    A class rather than a closure: the chain is assembled on every call, and a
    nested function would be defined anew each time.
    """

    __slots__ = ("_middleware", "_call_next")

    def __init__(self, middleware: ToolCallMiddleware, call_next: CallNextTool) -> None:
        self._middleware = middleware
        self._call_next = call_next

    async def __call__(self, call: ToolCall) -> ToolCallResult:
        return await self._middleware(call, self._call_next)


def chain(middleware: "tuple[ToolCallMiddleware, ...]", handler: CallNextTool) -> CallNextTool:
    """``handler`` wrapped in ``middleware``, the first entry outermost."""
    for entry in reversed(middleware):
        handler = _Link(entry, handler)
    return handler


__all__ = (
    "CallNextTool",
    "ToolCall",
    "ToolCallMiddleware",
    "ToolCallResult",
)
