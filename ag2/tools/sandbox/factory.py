# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from collections.abc import AsyncGenerator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ag2.annotations import Variable

from .base import Sandbox

if TYPE_CHECKING:
    from ag2.context import ConversationContext


@runtime_checkable
class SandboxFactory(Protocol):
    """Per-call producer of a :class:`Sandbox`.

    A factory is the only place :class:`~ag2.annotations.Variable`
    parameters get resolved — backends themselves receive concrete values
    only. This isolates Variable / Context concerns from the
    execution surface.

    Implementations return an async context manager so the underlying
    backend's lifecycle (container start / stop, remote sandbox
    creation / deletion) is explicit on every call.
    """

    def open(
        self,
        context: "ConversationContext | None" = None,
    ) -> AbstractAsyncContextManager[Sandbox]:
        """Open a sandbox bound to ``context``.

        Variables registered on the factory (image, env_vars, credentials,
        …) are resolved against ``context.variables`` here. Backends that
        do not need Variables can ignore ``context``.
        """
        ...


@runtime_checkable
class WorkdirAware(Protocol):
    """A :class:`SandboxFactory` that knows its working directory up front.

    Tools ask for the working directory *before* any sandbox is opened —
    :class:`~ag2.tools.SandboxShellTool` puts it into the description the model
    reads. A factory that does not implement this is assumed to use the
    conventional ``/workspace``, which is wrong for any backend that works
    elsewhere (a Tenki sandbox, for one, runs as a non-root user out of
    ``/home/tenki`` under a read-only root).

    Implement it on a backend whose workdir differs from that convention. It is
    deliberately a protocol of its own rather than a member of
    :class:`SandboxFactory`, so every existing factory keeps satisfying that
    protocol unchanged.
    """

    @property
    def workdir(self) -> PurePosixPath:
        """Sandbox-side directory commands and relative paths resolve against."""
        ...


@runtime_checkable
class IdentityAware(Protocol):
    """A :class:`SandboxFactory` or :class:`~ag2.tools.sandbox.Sandbox` that
    exposes a stable fingerprint of its configuration for tool-approval grants.

    :class:`~ag2.tools.SandboxShellTool` folds :meth:`backend_identity` into its
    tool ``source`` so an ``"always"`` approval stays scoped to one backend
    configuration (for example, image, network mode, host bind mount, or
    environment variables) instead of carrying over to a differently configured
    instance of the same class.

    Like :class:`WorkdirAware`, this protocol is optional so existing factories
    keep working unchanged.
    """

    def backend_identity(self) -> str:
        """Return a stable, opaque string identifying this backend's configuration."""
        ...


def _canonicalize(value: Any) -> Any:
    if isinstance(value, Variable):
        has_default = value.default is not Ellipsis
        return {
            "__variable__": value.name,
            "has_default": has_default,
            "default": _canonicalize(value.default) if has_default else None,
            "has_factory": value.default_factory is not Ellipsis,
        }
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        return {str(k): _canonicalize(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def config_digest(values: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest for a backend config mapping."""
    encoded = json.dumps(_canonicalize(values), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


class SingletonFactory:
    """Wrap a single :class:`Sandbox` instance as a :class:`SandboxFactory`.

    Every :meth:`open` call yields the same sandbox. The underlying
    instance's lifecycle is **not** driven by this factory — callers own
    the sandbox and close it themselves. Useful for
    :class:`~ag2.tools.sandbox.LocalSandbox`, where the workdir
    is fixed for the life of the process and there is nothing to resolve
    per-call.
    """

    def __init__(self, sandbox: Sandbox) -> None:
        self._sandbox = sandbox

    @property
    def sandbox(self) -> Sandbox:
        """The wrapped sandbox instance."""
        return self._sandbox

    @asynccontextmanager
    async def open(
        self,
        context: "ConversationContext | None" = None,
    ) -> AsyncGenerator[Sandbox]:
        del context
        yield self._sandbox


__all__ = ("IdentityAware", "SandboxFactory", "SingletonFactory", "WorkdirAware", "config_digest")
