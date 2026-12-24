# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Configure reusable PC Place PCs as sandboxes for AG2 tools."""

import threading
from collections.abc import AsyncGenerator, Hashable
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from ag2.annotations import Variable
from ag2.tools.builtin._resolve import resolve_variable

from ._client import AsyncPCPlace, resolve_api_key, resolve_base_url
from .sandbox import PCPlaceSandbox, check_env_names, check_pc_name

if TYPE_CHECKING:
    from ag2.context import ConversationContext


class PCPlaceEnvironment:
    """:class:`SandboxFactory` for :class:`PCPlaceSandbox`.

    PC Place credentials and PC parameters may be deferred with
    :class:`~ag2.annotations.Variable`. PCs are cached by their resolved
    parameters and remain available until :meth:`aclose`, preserving files
    across tool calls.

    ``PCPLACE_API_KEY`` and ``PCPLACE_BASE_URL`` are read when their
    constructor arguments are omitted.
    """

    def __init__(
        self,
        *,
        api_key: "str | Variable | None" = None,  # pragma: allowlist secret
        base_url: "str | Variable | None" = None,
        size: "str | Variable" = "2gb",
        name: "str | Variable | None" = None,
        image: "str | Variable | None" = None,
        env_vars: "dict[str, str] | Variable | None" = None,
        internet: str | list[str] | None = None,
        timeout: float = 60,
        create_timeout: float = 300,
        workdir: str = "/home/pc",
    ) -> None:
        """Configure the PCs this factory hands out.

        Every ``Variable``-accepting argument is resolved per :meth:`open`
        call, so one factory can serve several tenants.

        Args:
            api_key: PC Place API key (``pcp_...``). Falls back to
                ``PCPLACE_API_KEY``.
            base_url: API endpoint. Falls back to ``PCPLACE_BASE_URL``, then to
                ``https://api.pc.place``.
            size: PC size by RAM: ``"1gb"``, ``"2gb"``, ``"4gb"``, ``"8gb"``,
                ``"16gb"`` or ``"32gb"``. A free starter key can make one
                more ``"1gb"`` PC.
            name: PC name. Names are unique within an account, so the default
                ``None`` picks a fresh ``ag2-...`` name.
            image: One of your saved PC Place images. ``None`` uses the
                default Ubuntu 24.04 image with ``python``, ``bash``, ``git``
                and Docker.
            env_vars: Environment variables exported for every command the
                sandbox runs. Per-call variables take precedence.
            internet: Outbound access set right after the PC is made:
                ``None`` leaves the default (the whole internet), ``"off"``
                blocks it, and a list of host names or IPv4 networks allows
                only those.
            timeout: Default per-command timeout in seconds. Must be > 0; a
                single command runs for at most 600 seconds.
            create_timeout: Seconds to wait for a new PC to run commands.
                Must be > 0.
            workdir: PC-side directory commands and relative paths resolve
                against. Created on first use if missing.

        Raises:
            ValueError: If ``timeout`` or ``create_timeout`` is not positive,
                or ``name`` is not a valid PC name.
        """
        if timeout <= 0:
            raise ValueError("`timeout` must be greater than 0 seconds.")
        if create_timeout <= 0:
            raise ValueError("`create_timeout` must be greater than 0 seconds.")
        if not isinstance(name, Variable):
            check_pc_name(name)

        self._api_key = api_key
        self._base_url = base_url
        self._size = size
        self._name = name
        self._image = image
        self._env_vars = env_vars
        self._internet = list(internet) if isinstance(internet, list) else internet
        self._timeout = timeout
        self._create_timeout = create_timeout
        self._workdir = workdir

        self._cache: dict[Hashable, PCPlaceSandbox] = {}
        # Sandboxes an `aclose` failed to delete, retried by the next `aclose`.
        self._undeleted: list[PCPlaceSandbox] = []
        self._cache_lock = threading.Lock()

    @property
    def workdir(self) -> PurePosixPath:
        """PC-side working directory commands and file writes resolve against."""
        return PurePosixPath(self._workdir)

    @asynccontextmanager
    async def open(
        self,
        context: "ConversationContext | None" = None,
    ) -> AsyncGenerator[PCPlaceSandbox]:
        """Yield the sandbox matching the resolved parameters.

        Sandboxes are cached by those parameters, so repeated calls reuse one
        PC and files survive across tool calls. The factory keeps ownership:
        leaving this scope does not delete the PC, only :meth:`aclose` does.

        Args:
            context: Conversation context used to resolve ``Variable``
                parameters. ``None`` requires every parameter to be concrete.

        Yields:
            The ready sandbox for this parameter set.

        Raises:
            RuntimeError: If a parameter is a ``Variable`` but no ``context``
                was supplied to resolve it.
            KeyError: If a ``Variable`` names a key absent from the context.
            PCPlaceError: If no API key is given or set in ``PCPLACE_API_KEY``.
        """
        api_key = resolve_variable(self._api_key, context, param_name="api_key") if context else self._api_key
        base_url = resolve_variable(self._base_url, context, param_name="base_url") if context else self._base_url
        size = resolve_variable(self._size, context, param_name="size") if context else self._size
        name = resolve_variable(self._name, context, param_name="name") if context else self._name
        image = resolve_variable(self._image, context, param_name="image") if context else self._image
        env_vars = (
            resolve_variable(self._env_vars, context, param_name="env_vars") if context else self._env_vars
        ) or {}

        unresolved = (api_key, base_url, size, name, image, env_vars)
        if any(isinstance(value, Variable) for value in unresolved):
            raise RuntimeError(
                "PC Place parameters given as Variable but no Context is available to resolve them. "
                "Variables are only resolvable when a sandbox tool is invoked through an Agent."
            )
        assert api_key is None or isinstance(api_key, str)
        assert base_url is None or isinstance(base_url, str)
        assert isinstance(size, str)
        assert name is None or isinstance(name, str)
        assert image is None or isinstance(image, str)
        assert isinstance(env_vars, dict)

        # Checked before a client exists, so a bad value leaves nothing to release.
        check_env_names(env_vars)
        check_pc_name(name)
        resolved_key = resolve_api_key(api_key)
        resolved_url = resolve_base_url(base_url)

        key: Hashable = (
            resolved_key,
            resolved_url,
            size,
            name,
            image,
            tuple(sorted(env_vars.items())),
            tuple(self._internet) if isinstance(self._internet, list) else self._internet,
            self._timeout,
            self._create_timeout,
            self._workdir,
        )

        with self._cache_lock:
            sandbox = self._cache.get(key)
            if sandbox is None or sandbox.closed:
                sandbox = PCPlaceSandbox(
                    client=AsyncPCPlace(api_key=resolved_key, base_url=resolved_url),
                    api_key=resolved_key,
                    size=size,
                    name=name,
                    image=image,
                    internet=self._internet,
                    timeout=self._timeout,
                    create_timeout=self._create_timeout,
                    workdir=self._workdir,
                    env=env_vars,
                )
                self._cache[key] = sandbox

        # A failed setup is not closed here: the entry is shared, and closing it
        # would delete a PC another caller is still creating or using. The
        # sandbox deletes its own failed setup, and retries a failed delete
        # before it creates a replacement.
        await sandbox.__aenter__()
        # The factory owns the lifecycle so cached state survives this scope.
        yield sandbox

    async def aclose(self) -> None:
        """Delete every cached PC. Safe to call multiple times; a call retries
        the PCs a previous one failed to delete."""
        with self._cache_lock:
            sandboxes = [*self._cache.values(), *self._undeleted]
            self._cache.clear()
            self._undeleted = []
        try:
            for sandbox in sandboxes:
                await sandbox.aclose()
        finally:
            # Also on cancellation: whatever is not deleted yet stays for the next call.
            with self._cache_lock:
                self._undeleted.extend(sandbox for sandbox in sandboxes if sandbox.pc_name is not None)

    async def __aenter__(self) -> "PCPlaceEnvironment":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __deepcopy__(self, memo: dict[int, Any]) -> "PCPlaceEnvironment":
        return self
