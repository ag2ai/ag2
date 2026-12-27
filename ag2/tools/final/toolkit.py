# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Iterable
from contextlib import AsyncExitStack, ExitStack
from copy import copy
from typing import Any, overload

from ag2.annotations import Context
from ag2.exceptions import ToolConflictError
from ag2.middleware import BaseMiddleware, ToolMiddleware
from ag2.tools.schemas import ToolSchema
from ag2.tools.tool import Tool

from .function_tool import FunctionParameters, FunctionTool, tool


class Toolkit(Tool):
    __slots__ = (
        "name",
        "_tools",
        "_middleware",
    )

    def __init__(
        self,
        *tools: Tool | Callable[..., Any],
        name: str | None = None,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> None:
        self._middleware: tuple[ToolMiddleware, ...] = tuple(middleware)
        self.name = name or self.__class__.__name__

        self._tools: dict[str, Tool] = {}
        for t in tools:
            self._add_tool(t)

    @property
    def tools(self) -> tuple[Tool, ...]:
        return tuple(self._tools.values())

    def _snapshot(self) -> "Toolkit":
        """Copy the discovered state before resolving members for one turn."""
        return copy(self)

    def _bind_registration(self, declaration: Tool) -> None:
        super()._bind_registration(declaration)
        if isinstance(declaration, Toolkit):
            for name, member in self._tools.items():
                member._bind_registration(declaration._tools[name])

    def _add_tool(self, tool: Tool | Callable[..., Any], *, unsafe: bool = False) -> None:
        t = FunctionTool.ensure_tool(tool)
        if self._middleware and isinstance(t, FunctionTool):
            t = t.with_middleware(*self._middleware)

        if not unsafe and t.name in self._tools:
            raise ToolConflictError(t.name)

        self._tools[t.name] = t

    def __or__(self, other: Any) -> "Toolkit":
        if isinstance(other, Toolkit):
            incoming = other._tools
        else:
            t = other if isinstance(other, Tool) else FunctionTool.ensure_tool(other)
            incoming = {t.name: t}

        # Members already have their middleware. Composition only joins collections.
        merged = Toolkit(name=self.name)
        merged._tools = self._tools | incoming
        return merged

    @overload
    def tool(
        self,
        function: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        schema: FunctionParameters | None = None,
        sync_to_thread: bool = True,
        timeout: float | None = None,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> FunctionTool: ...

    @overload
    def tool(
        self,
        function: None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        schema: FunctionParameters | None = None,
        sync_to_thread: bool = True,
        timeout: float | None = None,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> Callable[[Callable[..., Any]], FunctionTool]: ...

    def tool(
        self,
        function: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        schema: FunctionParameters | None = None,
        sync_to_thread: bool = True,
        timeout: float | None = None,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> FunctionTool | Callable[[Callable[..., Any]], FunctionTool]:
        def make_tool(f: Callable[..., Any]) -> FunctionTool:
            t = tool(
                f,
                name=name,
                description=description,
                schema=schema,
                sync_to_thread=sync_to_thread,
                timeout=timeout,
                middleware=middleware,
            )
            self._add_tool(t)
            return t

        if function:
            return make_tool(function)

        return make_tool

    async def schemas(self, context: "Context") -> Iterable[ToolSchema]:
        schemas: list[ToolSchema] = []
        for t in self.tools:
            schemas.extend(await t.schemas(context))
        return schemas

    def register(
        self,
        stack: "ExitStack | AsyncExitStack",
        context: "Context",
        *,
        middleware: Iterable["BaseMiddleware"] = (),
    ) -> None:
        # Materialize once: middleware is an Iterable, so unpacking a
        # generator inside the loop would exhaust it on the first tool.
        caller_middleware = tuple(middleware)
        for t in self.tools:
            # FunctionTool members already carry the toolkit middleware (attached
            # in _add_tool); other Tool members only receive it here.
            extra = () if isinstance(t, FunctionTool) else self._middleware
            t.register(stack, context, middleware=(*extra, *caller_middleware))
