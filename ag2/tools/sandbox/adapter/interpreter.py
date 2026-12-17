# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ag2.tools.code.environment.base import CodeLanguage, CodeRunResult
from ag2.tools.sandbox.base import CodeSandbox

if TYPE_CHECKING:
    from ag2.context import ConversationContext


@runtime_checkable
class InterpreterFactory(Protocol):
    """Open a direct execution session without requiring a command sandbox.

    A factory may declare an ``interpreter_languages`` tuple to restrict the
    languages enabled by the adapter. This is separate from any command backend.
    """

    def open_interpreter(
        self, context: "ConversationContext | None" = None
    ) -> AbstractAsyncContextManager[CodeSandbox]: ...


@runtime_checkable
class _LanguageSupport(Protocol):
    """Optional capability for interpreters with a fixed set of languages."""

    @property
    def interpreter_languages(self) -> tuple[CodeLanguage, ...]: ...


class InterpreterAdapter:
    """Run source directly in an interpreter without a shell or filesystem.

    ``SandboxCodeTool(factory)`` wraps interpreter factories automatically.
    Use ``SandboxCodeTool(InterpreterAdapter(factory, timeout=5))`` to set
    a per-call timeout. The factory owns session creation and cleanup.
    """

    def __init__(
        self,
        factory: InterpreterFactory,
        *,
        languages: tuple[CodeLanguage, ...] = ("python",),
        timeout: float | None = None,
    ) -> None:
        self._factory = factory
        if isinstance(factory, _LanguageSupport):
            available = factory.interpreter_languages
            languages = tuple(lang for lang in languages if lang in available)
            if not languages:
                raise ValueError(f"No enabled language is supported by this interpreter: {available}")
        self._languages = languages
        self._timeout = timeout

    @property
    def supported_languages(self) -> tuple[CodeLanguage, ...]:
        return self._languages

    async def run(
        self,
        code: str,
        language: CodeLanguage,
        *,
        context: "ConversationContext | None" = None,
    ) -> CodeRunResult:
        if language not in self._languages:
            return CodeRunResult(
                output=f"Language {language!r} is not enabled. Available: {list(self._languages)}",
                exit_code=2,
            )

        async with self._factory.open_interpreter(context) as interpreter:
            return await interpreter.run_code(code, language, timeout=self._timeout)
