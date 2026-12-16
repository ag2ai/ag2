# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

from pydantic_monty import AsyncMonty, CollectString, MontyError, MountDir, OSPolicy, OsHandler, ResourceLimits

from ag2.annotations import Variable
from ag2.context import ConversationContext
from ag2.tools.builtin._resolve import resolve_variable
from ag2.tools.code.environment.base import CodeLanguage, CodeRunResult


@dataclass(slots=True, kw_only=True)
class _MontySandbox:
    mount: MountDir | list[MountDir] | None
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
        self._pool = await AsyncMonty(max_processes=1).__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._pool is not None:
            pool, self._pool = self._pool, None
            await pool.__aexit__(None, None, None)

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
                value = await session.feed_run(
                    code, print_callback=output, mount=self.mount, cwd=self.cwd, os=self.os, inputs=self.inputs
                )
        except MontyError as exc:
            return CodeRunResult(output.output + str(exc), 1)
        return CodeRunResult(output.output + (str(value) if value is not None else ""), 0)


@dataclass(slots=True, kw_only=True)
class MontyEnvironment:
    """Run Monty's Python subset in a fresh session with no filesystem access by default.

    The caller owns any supplied MountDir and must keep it open during execution.
    """

    code_languages: ClassVar[tuple[CodeLanguage, ...]] = ("python",)
    mount: MountDir | list[MountDir] | None = None
    cwd: str | Variable | None = None
    os: OsHandler | None = None
    os_policy: OSPolicy | Variable | None = None
    inputs: dict[str, Any] | Variable | None = None
    limits: ResourceLimits | Variable | None = None
    script_name: str | Variable = "main.py"
    type_check: bool | Variable = False
    type_check_stubs: str | Variable | None = None

    def _resolve(self, name: str, context: ConversationContext | None) -> Any:
        value = getattr(self, name)
        if not isinstance(value, Variable):
            return value
        if context is None:
            raise ValueError(f"Monty `{name}` requires a context to resolve its Variable")
        return resolve_variable(value, context, param_name=name)

    def open(self, context: ConversationContext | None = None) -> _MontySandbox:
        return _MontySandbox(
            mount=self.mount,
            os=self.os,
            cwd=self._resolve("cwd", context),
            os_policy=self._resolve("os_policy", context),
            inputs=self._resolve("inputs", context),
            limits=self._resolve("limits", context),
            script_name=self._resolve("script_name", context),
            type_check=self._resolve("type_check", context),
            type_check_stubs=self._resolve("type_check_stubs", context),
        )
