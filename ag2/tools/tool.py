# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections.abc import Iterable
from contextlib import AsyncExitStack, ExitStack
from typing import ClassVar

from ag2.annotations import Context
from ag2.middleware import BaseMiddleware

from .schemas import ToolSchema


class Tool(ABC):
    name: str

    _registration: object | None = None

    @property
    def _registration_key(self) -> object:
        # A framework copy represents the original declaration, even through
        # a toolkit. Keep only the identity, not a reference to the original.
        if self._registration is None:
            object.__setattr__(self, "_registration", object())
        return self._registration

    def _bind_registration(self, declaration: "Tool") -> None:
        object.__setattr__(self, "_registration", declaration._registration_key)

    declared_in_code: ClassVar[bool] = True
    """``False`` for a tool a remote peer (an MCP server, a client) provides at runtime.

    Tools declared in code take precedence over it.
    """

    @abstractmethod
    async def schemas(self, context: "Context") -> Iterable[ToolSchema]:
        """What capability this tool contributes to the model request.

        Every kind implements it; see ADR 0002.
        """
        ...

    def register(
        self,
        stack: "ExitStack | AsyncExitStack",
        context: "Context",
        *,
        middleware: Iterable["BaseMiddleware"] = (),
    ) -> None: ...
