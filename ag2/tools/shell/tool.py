# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from collections.abc import Iterable
from contextlib import AsyncExitStack, ExitStack
from pathlib import Path, PurePosixPath

from ag2.annotations import Context
from ag2.middleware import BaseMiddleware, ToolMiddleware
from ag2.tools.final import tool
from ag2.tools.final.function_tool import FunctionTool
from ag2.tools.sandbox import LocalEnvironment, SandboxFactory
from ag2.tools.sandbox.adapter import ShellAdapter
from ag2.tools.sandbox.factory import IdentityAware, SingletonFactory
from ag2.tools.tool import Tool

_DESCRIPTION = "Execute a shell command in the working directory: {workdir}"
_RESTRICTED_DESCRIPTION = (
    "Execute a command in the working directory: {workdir}. It runs without a shell, "
    "so pipes, redirects, chaining, globs and variables are not available."
)


class SandboxShellTool(Tool):
    """Exposes a single ``run_shell_command(command)`` function that runs
    shell commands inside an *environment* you choose — local subprocess,
    Docker container, Daytona sandbox, or any custom backend.

    The **environment** decides *where* commands run and carries all
    backend configuration (image, env vars, network, timeout, …). The
    **tool** decides the agent-facing policy (``allowed`` / ``blocked`` /
    ``ignore`` / ``readonly``). The two are orthogonal: the same
    environment can back both a :class:`SandboxShellTool` and a
    :class:`~ag2.tools.SandboxCodeTool`.

    Not to be confused with :class:`~ag2.tools.ShellTool`, which is
    a provider-executed (server-side) shell capability flag.
    ``SandboxShellTool`` runs commands client-side, so it works with any
    provider.

    Examples::

        from ag2.tools import SandboxShellTool, LocalEnvironment
        from ag2.extensions.docker import DockerEnvironment

        # Local subprocess (default):
        shell = SandboxShellTool()
        shell = SandboxShellTool(LocalEnvironment("/tmp/proj"), allowed=["git", "ls"])

        # Docker — configure the backend once, hand it over:
        docker = DockerEnvironment(image="python:3.12-slim", network_mode="none")
        shell = SandboxShellTool(docker, readonly=True)

    Args:
        environment: The execution backend — a
                     :class:`~ag2.tools.sandbox.SandboxFactory`
                     (``LocalEnvironment`` / ``DockerEnvironment`` /
                     ``DaytonaEnvironment``). ``None`` defaults to a
                     local subprocess (``LocalEnvironment()``).
        allowed: Whitelist of command prefixes, matched word by word. Setting it
                 (or ``readonly``, ``blocked`` or ``ignore``) switches on restricted
                 mode: the command is split into argv once and run without a shell,
                 so pipes, redirects, globs, variables and brace expansion are not
                 available.
        blocked: Blacklist of command prefixes, matched word by word against the
                 argv (the program by its base name). It cannot stop a program
                 that runs another one (``sh -c``, ``env``, ``xargs``), so it is
                 not a security boundary on its own — use ``allowed`` /
                 ``readonly`` or an isolated container backend for that.
        ignore: Glob patterns of paths that may not appear in a command. A
                ``grep`` / ``diff`` directory operand is refused when an ignored
                file lies inside it (on a remote backend, where that cannot be
                checked, ``grep`` / ``diff`` are refused outright).
        readonly: Restrict to commands that cannot write files or run other
                  programs (cat/ls/grep/…), in restricted mode. Ignored when
                  ``allowed`` is given.
        description: Tool description; ``{workdir}`` is filled in. ``None`` picks
                     one that tells the model whether it has a full shell.
        name / middleware: Tool wiring.
    """

    def __init__(
        self,
        environment: "SandboxFactory | None" = None,
        *,
        allowed: list[str] | None = None,
        blocked: list[str] | None = None,
        ignore: list[str] | None = None,
        readonly: bool = False,
        name: str = "run_shell_command",
        description: str | None = None,
        middleware: Iterable["ToolMiddleware"] = (),
    ) -> None:
        backend: SandboxFactory = environment if environment is not None else LocalEnvironment()
        adapter = ShellAdapter(
            backend,
            allowed=allowed,
            blocked=blocked,
            ignore=ignore,
            readonly=readonly,
        )

        async def run_shell_command(command: str, ctx: Context) -> str:
            # Async so the command runs in the agent's own event loop. A sync
            # tool fn would be driven via asyncio.run() per call (a fresh loop
            # each time), which breaks remote backends whose client is bound to
            # the first loop (e.g. Daytona's httpx keep-alive pool).
            return await adapter.run(command, context=ctx)

        # Scope FunctionTool.source (used by approval_required "always" grants)
        # to this shell's backend, working directory, and command policy so an
        # approval for a restricted shell cannot carry over to a broader one.
        run_shell_command.__qualname__ = f"{run_shell_command.__qualname__}[{_policy_digest(backend, adapter)}]"

        self._adapter = adapter
        self._workdir = adapter.workdir
        self._tool: FunctionTool = tool(
            run_shell_command,
            name=name,
            description=_description(description, adapter.restricted).format(workdir=adapter.workdir),
            middleware=middleware,
        )
        self.name = name

    @property
    def workdir(self) -> "Path | PurePosixPath":
        """The working directory of the underlying environment."""
        return self._workdir

    async def schemas(self, context: "Context") -> list:  # type: ignore[type-arg]
        return await self._tool.schemas(context)

    def register(
        self,
        stack: "ExitStack | AsyncExitStack",
        context: "Context",
        *,
        middleware: Iterable["BaseMiddleware"] = (),
    ) -> None:
        self._tool.register(stack, context, middleware=middleware)


def _description(description: str | None, restricted: bool) -> str:
    if description is not None:
        return description
    return _RESTRICTED_DESCRIPTION if restricted else _DESCRIPTION


def _normalize_patterns(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    return sorted(set(values))


def _backend_identity(backend: SandboxFactory) -> dict[str, str]:
    identity: dict[str, str] = {
        "type": f"{type(backend).__module__}.{type(backend).__qualname__}",
    }
    if isinstance(backend, IdentityAware):
        identity["config"] = backend.backend_identity()
    if isinstance(backend, SingletonFactory):
        sandbox = backend.sandbox
        identity["sandbox_type"] = f"{type(sandbox).__module__}.{type(sandbox).__qualname__}"
        if isinstance(sandbox, IdentityAware):
            identity["sandbox_config"] = sandbox.backend_identity()
    return identity


def _policy_digest(backend: SandboxFactory, adapter: ShellAdapter) -> str:
    payload = {
        "backend": _backend_identity(backend),
        "workdir": str(adapter.workdir),
        "allowed": _normalize_patterns(adapter._allowed),
        "blocked": _normalize_patterns(adapter._blocked),
        "ignore": _normalize_patterns(adapter._ignore),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]
