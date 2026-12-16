# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from pydantic_monty import AsyncMonty, CollectString, MontyError, MountDir, OSPolicy, OsHandler, ResourceLimits

from ag2.annotations import Variable
from ag2.context import ConversationContext
from ag2.tools.builtin._resolve import resolve_variable
from ag2.tools.code.environment.base import CodeLanguage, CodeRunResult


@dataclass(frozen=True, slots=True, kw_only=True)
class MontyMount:
    """Declare a directory to open for each Monty session, without opening it now.

    ``overlay`` discards writes after each run. ``read-write`` modifies host files.
    Omit ``memory_usage_limit`` to use Monty's default per-mount budget.
    """

    host_path: str | PathLike[str]
    virtual_path: str
    mode: Literal["read-only", "read-write", "overlay"] = "overlay"
    write_bytes_limit: int | None = None
    memory_usage_limit: int | None = None

    def _open(self) -> MountDir:
        return MountDir(
            host_path=Path(self.host_path),
            virtual_path=self.virtual_path,
            mode=self.mode,
            write_bytes_limit=self.write_bytes_limit,
            **({"memory_usage_limit": self.memory_usage_limit} if self.memory_usage_limit is not None else {}),
        )


@dataclass(slots=True, kw_only=True)
class _MontySandbox:
    environment: "MontyEnvironment"
    mounts: list[MontyMount]
    cwd: str | None
    os: OsHandler | None
    os_policy: OSPolicy | None
    inputs: dict[str, Any] | None
    limits: ResourceLimits | None
    script_name: str
    type_check: bool
    type_check_stubs: str | None
    _pool: AsyncMonty | None = field(default=None, init=False)

    async def __aenter__(self) -> Self:
        self._pool = await self.environment._get_pool()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        # Only the environment owns the workers; this handle borrows them.
        self._pool = None

    async def run_code(self, code: str, language: CodeLanguage, *, timeout: float | None = None) -> CodeRunResult:
        if self._pool is None:
            raise RuntimeError("Monty sandbox is not open")
        if language != "python":
            return CodeRunResult("Monty only supports Python", 2)

        limits: ResourceLimits = {
            "max_feed_duration_secs": 30 if timeout is None else timeout,
            "max_memory": 128 * 1024**2,
        }
        if self.limits is not None:
            limits.update(self.limits)
        duration = limits["max_feed_duration_secs"]
        if timeout is not None and (duration is None or timeout < duration):
            limits["max_feed_duration_secs"] = timeout

        output = CollectString()
        try:
            async with self._pool.checkout(
                limits=limits,
                os_policy=self.os_policy,
                script_name=self.script_name,
                type_check=self.type_check,
                type_check_stubs=self.type_check_stubs,
            ) as session:
                with ExitStack() as stack:
                    mounts = [stack.enter_context(spec._open()) for spec in self.mounts]
                    value = await session.feed_run(
                        code, print_callback=output, mount=mounts or None, cwd=self.cwd, os=self.os, inputs=self.inputs
                    )
        except MontyError as exc:
            return CodeRunResult(output.output + str(exc), 1)
        return CodeRunResult(output.output + (str(value) if value is not None else ""), 0)


@dataclass(slots=True, kw_only=True)
class MontyEnvironment:
    """Run Monty's Python subset in a fresh session with no filesystem access by default.

    Pass one ``MontyMount`` or a list of them as ``mount``.
    Each session opens its own directories and closes them on exit.
    Calls on the same event loop share a lazily started worker pool. After
    the last call, await ``aclose()`` or exit the environment's async context.
    """

    code_languages: ClassVar[tuple[CodeLanguage, ...]] = ("python",)
    mount: MontyMount | list[MontyMount] | None = None
    cwd: str | Variable | None = None
    os: OsHandler | None = None
    os_policy: OSPolicy | Variable | None = None
    inputs: dict[str, Any] | Variable | None = None
    limits: ResourceLimits | Variable | None = None
    script_name: str | Variable = "main.py"
    type_check: bool | Variable = False
    type_check_stubs: str | Variable | None = None
    _pool: AsyncMonty | None = field(default=None, init=False, repr=False, compare=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False, compare=False)

    async def _get_pool(self) -> AsyncMonty:
        async with self._lock:
            if self._pool is None:
                self._pool = await AsyncMonty().__aenter__()
            return self._pool

    async def aclose(self) -> None:
        """Stop the workers after all calls finish. A later call starts a new pool."""
        async with self._lock:
            if self._pool is not None:
                pool, self._pool = self._pool, None
                await pool.__aexit__(None, None, None)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        # Tool registration must not duplicate a live pool or its lock.
        return self

    def _resolve(self, name: str, context: ConversationContext | None) -> Any:
        value = getattr(self, name)
        if not isinstance(value, Variable):
            return value
        if context is None:
            raise ValueError(f"Monty `{name}` requires a context to resolve its Variable")
        return resolve_variable(value, context, param_name=name)

    def open(self, context: ConversationContext | None = None) -> _MontySandbox:
        return _MontySandbox(
            environment=self,
            mounts=[self.mount] if isinstance(self.mount, MontyMount) else self.mount or [],
            os=self.os,
            cwd=self._resolve("cwd", context),
            os_policy=self._resolve("os_policy", context),
            inputs=self._resolve("inputs", context),
            limits=self._resolve("limits", context),
            script_name=self._resolve("script_name", context),
            type_check=self._resolve("type_check", context),
            type_check_stubs=self._resolve("type_check_stubs", context),
        )
