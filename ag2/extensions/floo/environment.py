# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Configure reusable Floo sandboxes for AG2 tools."""

import os
import threading
from collections.abc import AsyncGenerator, Hashable
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from floo_sandbox import Image

from ag2.annotations import Variable
from ag2.tools.builtin._resolve import resolve_variable

from .sandbox import FlooSandbox

if TYPE_CHECKING:
    from ag2.context import ConversationContext


class FlooEnvironment:
    """:class:`~ag2.tools.sandbox.SandboxFactory` for :class:`FlooSandbox`.

    This is the backend object you hand to a tool::

        env = FlooEnvironment(image="python:3.12")
        shell = SandboxShellTool(env)
        code = SandboxCodeTool(env, languages=("python", "typescript"))

    All shaping parameters (``api_key``, ``app_name``, ``image``,
    ``env_vars``) accept a :class:`~ag2.annotations.Variable` for deferred
    resolution from ``context.variables`` — useful for per-tenant
    credentials or A/B-tested images. Variables are resolved on each
    :meth:`open` call.

    When ``api_key`` is omitted, the key is read from ``FLOO_KEY``, then
    ``FLOO_API_KEY`` (the variable the ``floo-sandbox`` SDK itself reads).

    Sandboxes are **cached** by resolved parameters: opens with the same
    resolved values reuse one Floo sandbox (state persists across tool
    calls); distinct values (e.g. per-tenant ``image=Variable(...)``) get
    distinct sandboxes. Cached sandboxes live until :meth:`aclose` (or
    per-sandbox atexit).
    """

    def __init__(
        self,
        *,
        api_key: "str | Variable | None" = None,  # pragma: allowlist secret
        app_name: "str | Variable" = "ag2",
        image: "str | Image | Variable | None" = None,
        env_vars: "dict[str, str] | Variable | None" = None,
        timeout: float = 60,
        sandbox_timeout: int = 300,
        workdir: str = "/workspace",
    ) -> None:
        if timeout <= 0:
            raise ValueError("`timeout` must be greater than 0 seconds.")
        if sandbox_timeout < 1:
            raise ValueError("`sandbox_timeout` must be >= 1 second.")

        self._api_key = api_key
        self._app_name = app_name
        self._image = image
        self._env_vars = env_vars
        self._timeout = timeout
        self._sandbox_timeout = sandbox_timeout
        self._workdir = workdir

        self._cache: dict[Hashable, FlooSandbox] = {}
        self._cache_lock = threading.Lock()

    @property
    def workdir(self) -> PurePosixPath:
        """Sandbox-side working directory commands and file writes resolve against."""
        return PurePosixPath(self._workdir)

    @asynccontextmanager
    async def open(
        self,
        context: "ConversationContext | None" = None,
    ) -> AsyncGenerator[FlooSandbox]:
        api_key = resolve_variable(self._api_key, context, param_name="api_key") if context else self._api_key
        app_name = resolve_variable(self._app_name, context, param_name="app_name") if context else self._app_name
        image = resolve_variable(self._image, context, param_name="image") if context else self._image
        env_vars = (
            resolve_variable(self._env_vars, context, param_name="env_vars") if context else self._env_vars
        ) or {}

        if isinstance(api_key, Variable) or isinstance(app_name, Variable) or isinstance(image, Variable):
            raise RuntimeError(
                "Floo parameters given as Variable but no Context available to resolve them. "
                "Variables are only resolvable when a sandbox tool is invoked through an Agent."
            )
        if api_key is None:
            api_key = os.environ.get("FLOO_KEY") or os.environ.get("FLOO_API_KEY")
        assert isinstance(env_vars, dict)

        key: Hashable = (
            api_key,
            app_name,
            repr(image),
            tuple(sorted(env_vars.items())),
            self._workdir,
            self._timeout,
            self._sandbox_timeout,
        )

        with self._cache_lock:
            sandbox = self._cache.get(key)
            if sandbox is None or sandbox.closed:
                sandbox = FlooSandbox(
                    api_key=api_key,
                    app_name=app_name,
                    image=image,
                    env_vars=env_vars,
                    timeout=self._timeout,
                    sandbox_timeout=self._sandbox_timeout,
                    workdir=self._workdir,
                )
                self._cache[key] = sandbox

        await sandbox.__aenter__()
        # Factory owns the lifecycle; do not terminate on scope exit.
        yield sandbox

    async def aclose(self) -> None:
        """Terminate every cached sandbox. Safe to call multiple times."""
        with self._cache_lock:
            sandboxes = list(self._cache.values())
            self._cache.clear()
        for sandbox in sandboxes:
            await sandbox.aclose()

    async def __aenter__(self) -> "FlooEnvironment":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __deepcopy__(self, memo: dict) -> "FlooEnvironment":  # type: ignore[type-arg]
        # Shared resource handle: a copy is the SAME factory. The cached
        # sandboxes (and the threading.Lock guarding them — not deepcopy-able)
        # are reused, not duplicated. This is what lets Agent.add_tool deepcopy
        # a SandboxShellTool / SandboxCodeTool backed by this environment.
        return self
