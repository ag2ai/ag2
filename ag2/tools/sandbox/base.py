# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol, TypeAlias, runtime_checkable

from pydantic import JsonValue

from ag2.tools.code.environment.base import CodeLanguage, CodeRunResult

if TYPE_CHECKING:
    from ag2.tools.types import FunctionDefinition

HostCallback: TypeAlias = Callable[[str, dict[str, JsonValue]], Awaitable[JsonValue]]


@dataclass(slots=True)
class ExecResult:
    """Outcome of a single :meth:`Sandbox.exec` call.

    ``output`` carries the combined ``stdout + stderr`` (already trimmed
    by the backend, optionally truncated to ``max_output`` characters).
    ``exit_code`` follows POSIX conventions (``0`` = success, ``124`` =
    timeout, ``127`` = command not found).
    """

    output: str
    exit_code: int


@runtime_checkable
class SandboxLifecycle(Protocol):
    """Acquire resources on entry or first use, and release them on exit."""

    async def __aenter__(self) -> "SandboxLifecycle": ...

    async def __aexit__(self, *exc: object) -> None: ...

    async def aclose(self) -> None:
        """Release backend resources. Safe to call multiple times."""
        ...


@runtime_checkable
class CodeSandbox(Protocol):
    """Execute source directly, without requiring commands or a filesystem."""

    async def run_code(self, code: str, language: CodeLanguage, *, timeout: float | None = None) -> CodeRunResult: ...


@runtime_checkable
class CallbackSandbox(Protocol):
    """Run a program with access to the supplied host functions for this call only."""

    async def run_code_with_callbacks(
        self, code: str, *, functions: Sequence["FunctionDefinition"], callback: HostCallback
    ) -> CodeRunResult:
        """Await callback(name, keyword_arguments) on the host for each function call."""
        ...


@runtime_checkable
class CommandSandbox(Protocol):
    """Execute a command and collect its combined output."""

    async def exec(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Execute ``argv`` and return its output.

        Args:
            argv: Command and arguments. Always a normal argv list — no
                  shell parsing happens on this layer. Callers that need
                  shell features pass ``["sh", "-c", cmd]`` explicitly
                  (the :class:`ShellAdapter` does this for them).
            env: Extra environment variables merged into the process
                 environment. ``None`` inherits the parent environment as-is.
            timeout: Per-call timeout in seconds. ``None`` uses the
                     backend's default. On timeout, the implementation
                     must terminate the process and return
                     ``exit_code=124``.
        """
        ...


@runtime_checkable
class FileSandbox(Protocol):
    """Manage files relative to the sandbox-side working directory.

    Runtime protocol checks detect members, not signatures or behavior.
    In particular, legacy :class:`SandboxBase` subclasses match even when
    they inherit its unsupported ``put_file`` stub. :class:`CodeAdapter`
    rejects that stub, but other implementations can still raise
    :class:`NotImplementedError` when asked to write.
    """

    @property
    def workdir(self) -> PurePosixPath: ...

    async def put_file(self, path: PurePosixPath, content: bytes) -> None:
        """Write ``content`` to ``path`` inside the sandbox.

        ``path`` is relative to :attr:`workdir` (absolute paths are
        rejected to keep writes confined to the workdir).

        Optional capability. Backends without filesystem write support
        raise :class:`NotImplementedError`.
        """
        ...

    async def remove_file(self, path: PurePosixPath) -> None:
        """Delete ``path`` inside the sandbox. Best-effort; never raises if
        the file is already gone.

        ``path`` is relative to :attr:`workdir`. Used by the
        :class:`~ag2.tools.sandbox.adapter.CodeAdapter` to clean up
        the temp files it writes for file-mode languages.
        """
        ...


@runtime_checkable
class Sandbox(SandboxLifecycle, CommandSandbox, FileSandbox, Protocol):
    """Original command and file backend contract, including host path visibility."""

    @property
    def host_workdir(self) -> Path | None:
        """Host-side view of the working directory, or None for remote backends."""
        ...

    async def __aenter__(self) -> "Sandbox": ...


class SandboxBase(ABC):
    """ABC with default implementations for the optional :class:`Sandbox`
    methods.

    Concrete backends subclass :class:`SandboxBase` and override
    :meth:`exec`, :attr:`workdir`, :attr:`host_workdir`. They opt into
    streaming and file IO by overriding the relevant methods.
    """

    @property
    @abstractmethod
    def workdir(self) -> PurePosixPath: ...

    @property
    @abstractmethod
    def host_workdir(self) -> Path | None: ...

    @abstractmethod
    async def exec(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> ExecResult: ...

    async def put_file(self, path: PurePosixPath, content: bytes) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not support put_file. Override the method on the subclass."
        )

    async def remove_file(self, path: PurePosixPath) -> None:
        """Default cleanup: ``rm -f`` inside the sandbox.

        Works on any POSIX backend that can ``exec``. Backends with a native
        delete API (local filesystem, Daytona ``fs.delete_file``) should
        override for directness. Never raises on a missing file.
        """
        if path.is_absolute():
            raise ValueError(f"Absolute paths are not allowed in remove_file: {path}")
        target = self.workdir / path
        await self.exec(["rm", "-f", str(target)])

    async def aclose(self) -> None:
        """Default cleanup: nothing.

        Backends that hold resources (containers, remote sandboxes)
        override this method.
        """

    async def __aenter__(self) -> "SandboxBase":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
