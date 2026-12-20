# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Configure AG2 sandbox tools to run on bead."""

import os
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from ag2.annotations import Variable
from ag2.tools.builtin._resolve import resolve_variable

from .sandbox import BeadSandbox

if TYPE_CHECKING:
    from ag2.context import ConversationContext


class BeadEnvironment:
    """Sandbox factory backed by the native bead Python SDK.

    ``BEAD_API_KEY`` is used when ``api_key`` is omitted. Sandboxes remain
    cached for the lifetime of this factory so files survive across tool calls.
    """

    def __init__(
        self,
        *,
        api_key: "str | Variable | None" = None,  # pragma: allowlist secret
        template: "str | Variable | None" = "base",
        env_vars: "dict[str, str] | Variable | None" = None,
        timeout: float = 60,
        sandbox_timeout: int | None = None,
        workdir: str = "/home/user",
        create_options: dict[str, Any] | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("`timeout` must be greater than 0 seconds.")
        if sandbox_timeout is not None and sandbox_timeout <= 0:
            raise ValueError("`sandbox_timeout` must be greater than 0 seconds.")
        if create_options and "api_key" in create_options:
            raise ValueError("Pass `api_key` as a BeadEnvironment argument, not through `create_options`.")

        self._api_key = api_key if api_key is not None else os.getenv("BEAD_API_KEY")
        self._template = template
        self._env_vars = env_vars
        self._timeout = timeout
        self._sandbox_timeout = sandbox_timeout
        self._workdir = workdir
        options = dict(create_options or {})
        options.update(domain="bead.run", api_url="https://api.bead.run", debug=False)
        self._create_options = options
        self._cache: dict[tuple[object, ...], BeadSandbox] = {}
        self._unkilled: list[BeadSandbox] = []
        self._cache_lock = threading.Lock()

    @property
    def workdir(self) -> PurePosixPath:
        return PurePosixPath(self._workdir)

    @asynccontextmanager
    async def open(
        self,
        context: "ConversationContext | None" = None,
    ) -> AsyncGenerator[BeadSandbox]:
        """Open the shared bead sandbox using only bead credentials."""
        api_key = self._api_key
        template = self._template
        env_vars = self._env_vars
        if context is not None:
            api_key = resolve_variable(api_key, context, param_name="api_key")
            template = resolve_variable(template, context, param_name="template")
            env_vars = resolve_variable(env_vars, context, param_name="env_vars")
        if any(isinstance(value, Variable) for value in (api_key, template, env_vars)):
            raise RuntimeError("Bead parameters given as Variable require a ConversationContext.")
        if api_key is not None and not isinstance(api_key, str):
            raise TypeError("BeadEnvironment.api_key must resolve to a string.")
        if template is not None and not isinstance(template, str):
            raise TypeError("BeadEnvironment.template must resolve to a string.")
        if not isinstance(env_vars or {}, dict):
            raise TypeError("BeadEnvironment.env_vars must resolve to a dictionary.")
        if api_key is None or (isinstance(api_key, str) and not api_key.strip()):
            raise ValueError("Set BEAD_API_KEY or pass api_key to BeadEnvironment.")
        if os.getenv("E2B_SANDBOX_URL") and not self._create_options.get("sandbox_url"):
            raise ValueError("Unset E2B_SANDBOX_URL before connecting to bead.")

        key = (
            api_key,
            template,
            tuple(sorted((env_vars or {}).items())),
            repr(sorted(self._create_options.items())),
            self._timeout,
            self._sandbox_timeout,
            self._workdir,
        )
        with self._cache_lock:
            sandbox = self._cache.get(key)
            if sandbox is None or sandbox.closed:
                create_options = dict(self._create_options)
                if api_key is not None:
                    create_options["api_key"] = api_key
                sandbox = BeadSandbox(
                    template=template,
                    env_vars=env_vars or None,
                    timeout=self._timeout,
                    sandbox_timeout=self._sandbox_timeout,
                    workdir=self._workdir,
                    create_options=create_options,
                )
                self._cache[key] = sandbox

        await sandbox.__aenter__()
        yield sandbox

    async def aclose(self) -> None:
        """Kill every cached sandbox; safe to call more than once."""
        with self._cache_lock:
            sandboxes = [*self._cache.values(), *self._unkilled]
            self._cache.clear()
            self._unkilled = []
        try:
            for sandbox in sandboxes:
                await sandbox.aclose()
        finally:
            with self._cache_lock:
                self._unkilled.extend(sandbox for sandbox in sandboxes if sandbox.sandbox_id is not None)

    async def __aenter__(self) -> "BeadEnvironment":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __deepcopy__(self, memo: dict[int, Any]) -> "BeadEnvironment":
        return self
