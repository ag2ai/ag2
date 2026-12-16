# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Self

from pydantic_monty import AsyncMonty, CollectString, MontyError

from ag2.context import ConversationContext
from ag2.tools.code.environment.base import CodeLanguage, CodeRunResult


class _MontySandbox:
    def __init__(self) -> None:
        self._pool: AsyncMonty | None = None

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

        output = CollectString()
        try:
            async with self._pool.checkout(
                limits={"max_feed_duration_secs": 30 if timeout is None else timeout, "max_memory": 128 * 1024**2}
            ) as session:
                value = await session.feed_run(code, print_callback=output)
        except MontyError as exc:
            return CodeRunResult(output.output + str(exc), 1)
        return CodeRunResult(output.output + (str(value) if value is not None else ""), 0)


class MontyEnvironment:
    """Run Monty's Python subset in a fresh session without shell or host filesystem access."""

    code_languages: tuple[CodeLanguage, ...] = ("python",)

    def open(self, context: ConversationContext | None = None) -> _MontySandbox:
        return _MontySandbox()
