# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from pydantic_monty import (
    AsyncMonty,
    CollectString,
    ExternalModule,
    MontyError,
    MountDir,
    OSPolicy,
    OsHandler,
    PrintCallback,
    ResourceLimits,
    TypeCheckFormat,
)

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


def _check_size(value: Any, remaining: int, depth: int = 0) -> int:
    # Count repeated references each time: a small shared list can expand into
    # a huge string. Stop before asking Python to render the entire container.
    if depth > 64 or remaining < 0:
        raise ValueError("Monty result is too large or deeply nested")
    if isinstance(value, (list, tuple, set, frozenset, dict)):
        remaining -= 2
        for item in value:
            remaining = _check_size(item, remaining, depth + 1) - 2
            if isinstance(value, dict):
                remaining = _check_size(value[item], remaining, depth + 1) - 2
    else:
        if isinstance(value, (str, bytes, bytearray)) and len(value) > remaining:
            raise ValueError("Monty result is too large")
        remaining -= len(repr(value) if depth else str(value))
    if remaining < 0:
        raise ValueError("Monty result is too large")
    return remaining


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
    type_check_format: TypeCheckFormat | None
    type_check_color: bool
    assert_message_annotations: bool | int
    print_flush_interval: float | None
    skip_type_check: bool
    _open: bool = field(default=False, init=False)

    async def __aenter__(self) -> Self:
        self._open = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self._open = False

    def _execution_limits(self, timeout: float | None) -> ResourceLimits:
        limits: ResourceLimits = {
            "max_feed_duration_secs": 30 if timeout is None else timeout,
            "max_memory": 128 * 1024**2,
            "max_total_sleep_secs": 30,
        }
        if self.limits is not None:
            limits.update(self.limits)
        duration = limits["max_feed_duration_secs"]
        if timeout is not None and (duration is None or timeout < duration):
            limits["max_feed_duration_secs"] = timeout

        return limits

    async def run_code(self, code: str, language: CodeLanguage, *, timeout: float | None = None) -> CodeRunResult:
        if not self._open:
            raise RuntimeError("Monty sandbox is not open")
        if language != "python":
            return CodeRunResult("Monty only supports Python", 2)

        output = CollectString()
        callback = self.environment.print_callback
        try:
            async with asyncio.timeout(timeout):
                pool = await self.environment._get_pool()
                async with pool.checkout(
                    limits=self._execution_limits(timeout),
                    os_policy=self.os_policy,
                    script_name=self.script_name,
                    type_check=self.type_check,
                    type_check_stubs=self.type_check_stubs,
                    type_check_format=self.type_check_format,
                    type_check_color=self.type_check_color,
                    assert_message_annotations=self.assert_message_annotations,
                    print_flush_interval=self.print_flush_interval,
                    external_modules=self.environment.external_modules,
                ) as session:
                    with ExitStack() as stack:
                        mounts = [stack.enter_context(spec._open()) for spec in self.mounts]
                        value = await session.feed_run(
                            code,
                            print_callback=output if callback is None else callback,
                            skip_type_check=self.skip_type_check,
                            mount=mounts or None,
                            cwd=self.cwd,
                            os=self.os,
                            inputs=self.inputs,
                            external_lookup=self.environment.external_lookup,
                        )
        except TimeoutError as exc:
            detail = str(exc) or f"execution exceeded {timeout}s"
            return CodeRunResult(output.output + f"TimeoutError: {detail}", 1)
        except MontyError as exc:
            return CodeRunResult(output.output + str(exc), 1)
        if value is None:
            return CodeRunResult(output.output, 0)
        try:
            budget = 100_000
            _check_size(value, budget)
            rendered = str(value)
            if len(rendered) > budget:
                raise ValueError("Monty result is too large")
            return CodeRunResult(output.output + rendered, 0)
        except (ValueError, RecursionError, OverflowError) as exc:
            return CodeRunResult(output.output + str(exc), 1)


@dataclass(slots=True, kw_only=True)
class MontyEnvironment:
    """Run Monty's Python subset in a fresh session with no filesystem access by default.

    Pass one ``MontyMount`` or a list of them as ``mount``.
    Each session opens its own directories and closes them on exit.
    Calls on the same event loop share a lazily started worker pool. After
    the last call, await ``aclose()`` or exit the environment's async context.

    Pool, checkout and feed options follow pydantic-monty. Host functions in
    ``external_modules`` and ``external_lookup`` run outside AG2 tool middleware.
    A custom ``print_callback`` receives printed text instead of the model.
    """

    __ag2_code_languages__: ClassVar[tuple[CodeLanguage, ...]] = ("python",)

    # AsyncMonty: fixed for the lifetime of the pool.
    binary_path: str | PathLike[str] | None = None
    min_processes: int = 1
    max_processes: int | None = None
    checkout_timeout: float | None = None
    request_timeout: float | None = None
    execution_clock: Literal["wall", "cpu"] = "wall"
    max_checkouts_per_worker: int | None = 1000
    feed_duration_limit_grace: float | None = 1.0
    turn_duration_limit_grace: float | None = 1.0
    stream_async_calls: bool = False
    pre_warm: int = 0

    # AsyncMonty.checkout
    script_name: str | Variable = "main.py"
    limits: ResourceLimits | Variable | None = None
    type_check: bool | Variable = False
    type_check_stubs: str | Variable | None = None
    type_check_format: TypeCheckFormat | Variable | None = None
    type_check_color: bool | Variable = False
    assert_message_annotations: bool | int | Variable = True
    print_flush_interval: float | Variable | None = None
    os_policy: OSPolicy | Variable | None = None
    external_modules: Mapping[str, ExternalModule | Callable[[], Awaitable[ExternalModule]]] | None = None

    # AsyncMontySession.feed_run
    inputs: dict[str, Any] | Variable | None = None
    external_lookup: dict[str, Any] | None = None
    print_callback: PrintCallback | None = None
    mount: MontyMount | list[MontyMount] | None = None
    cwd: str | Variable | None = None
    os: OsHandler | None = None
    skip_type_check: bool | Variable = False

    _pool: AsyncMonty | None = field(default=None, init=False, repr=False, compare=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False, compare=False)

    async def _get_pool(self) -> AsyncMonty:
        async with self._lock:
            if self._pool is None:
                pool = AsyncMonty(
                    binary_path=Path(self.binary_path) if self.binary_path is not None else None,
                    min_processes=self.min_processes,
                    max_processes=self.max_processes,
                    checkout_timeout=self.checkout_timeout,
                    request_timeout=self.request_timeout,
                    execution_clock=self.execution_clock,
                    max_checkouts_per_worker=self.max_checkouts_per_worker,
                    feed_duration_limit_grace=self.feed_duration_limit_grace,
                    turn_duration_limit_grace=self.turn_duration_limit_grace,
                    stream_async_calls=self.stream_async_calls,
                    pre_warm=self.pre_warm,
                )
                self._pool = await pool.__aenter__()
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
            type_check_format=self._resolve("type_check_format", context),
            type_check_color=self._resolve("type_check_color", context),
            assert_message_annotations=self._resolve("assert_message_annotations", context),
            print_flush_interval=self._resolve("print_flush_interval", context),
            skip_type_check=self._resolve("skip_type_check", context),
        )
