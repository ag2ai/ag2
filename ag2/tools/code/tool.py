# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from contextlib import AsyncExitStack, ExitStack
from typing import TYPE_CHECKING, Annotated

from pydantic import Field

from ag2.annotations import Context
from ag2.middleware import BaseMiddleware, ToolMiddleware
from ag2.tools.final import tool
from ag2.tools.final.function_tool import FunctionTool
from ag2.tools.sandbox import CodeAdapter, InterpreterAdapter, InterpreterFactory, SandboxFactory
from ag2.tools.tool import Tool

from .environment import CodeEnvironment, CodeLanguage

if TYPE_CHECKING:
    from ag2.tools.sandbox import LanguageRunner


class SandboxCodeTool(Tool):
    """Exposes a single ``run_code(code, language)`` function that runs
    code inside an *environment* you choose — Docker, Daytona, or any
    custom backend.

    Pass a command sandbox or an interpreter factory directly. Command
    sandboxes can also back a :class:`~ag2.tools.SandboxShellTool`;
    interpreters need neither a shell nor a working directory.

    Unlike :class:`~ag2.tools.CodeExecutionTool` (which delegates
    execution to the LLM provider's built-in sandbox), ``SandboxCodeTool``
    runs client-side, so it works on every provider regardless of native
    code-execution support.

    There is **no default backend**: ``environment`` is required. The class
    name is a contract — it executes whatever the model writes, so it must
    be wired to a backend that genuinely sandboxes execution. A
    :class:`~ag2.tools.LocalEnvironment` is accepted but only when
    passed explicitly (it offers no isolation).

    Examples::

        from ag2.tools import SandboxCodeTool
        from ag2.extensions.docker import DockerEnvironment

        docker = DockerEnvironment(image="python:3.12-slim")
        code = SandboxCodeTool(docker, languages=("python", "bash"))

        # Advanced: pass a pre-built CodeAdapter (custom runners):
        from ag2.tools.sandbox import CodeAdapter, LocalEnvironment, LanguageRunner

        code = SandboxCodeTool(
            CodeAdapter(
                LocalEnvironment(),
                languages=("typescript",),
                runners={"typescript": LanguageRunner(file_extension="ts", file_runner_argv=("tsx",))},
            )
        )

    Args:
        environment: A :class:`~ag2.tools.sandbox.SandboxFactory` uses command
                     runners. An :class:`~ag2.tools.sandbox.InterpreterFactory`
                     runs code directly. If a factory supports both, commands
                     take precedence; pass ``InterpreterAdapter(env, timeout=5)``
                     to select direct execution. A pre-built :class:`CodeEnvironment`
                     is used as-is.
        languages: Defaults to Python and Bash for command factories, Python
                   only for interpreters. Pre-built environments set their own.
                   At least one language must be enabled. Duplicates are advertised only once.
        runners: Override the language→runner mapping for command factories only.
        name / description / middleware: Tool wiring.
    """

    def __init__(
        self,
        environment: "SandboxFactory | InterpreterFactory | CodeEnvironment",
        *,
        languages: tuple[CodeLanguage, ...] | None = None,
        runners: "dict[CodeLanguage, LanguageRunner] | None" = None,
        name: str = "run_code",
        description: str = "Execute code in a sandboxed environment. Supported languages: {languages}.",
        middleware: Iterable[ToolMiddleware] = (),
    ) -> None:
        env: CodeEnvironment
        if isinstance(environment, SandboxFactory):
            env = CodeAdapter(
                environment, languages=languages if languages is not None else ("python", "bash"), runners=runners
            )
        elif runners is not None:
            raise ValueError("`runners` only applies to command backends (SandboxFactory).")
        elif isinstance(environment, InterpreterFactory):
            env = InterpreterAdapter(environment, languages=languages if languages is not None else ("python",))
        else:
            env = environment

        advertised = list(dict.fromkeys(env.supported_languages))
        if not advertised:
            raise ValueError("SandboxCodeTool requires at least one language.")

        # Narrow only the schema: disabled languages still get the adapter's exit code.
        async def run_code(
            code: str,
            language: Annotated[CodeLanguage, Field(json_schema_extra={"enum": advertised})],
            ctx: Context,
        ) -> str:
            result = await env.run(code, language, context=ctx)
            if result.exit_code != 0:
                suffix = f"[exit code: {result.exit_code}]"
                return f"{result.output}\n{suffix}" if result.output else suffix
            return result.output

        self._env = env
        self._tool: FunctionTool = tool(
            run_code,
            name=name,
            description=description.format(languages=", ".join(advertised)),
            middleware=middleware,
        )
        self.name = name

    @property
    def environment(self) -> "CodeEnvironment":
        """The adapter selected for the factory, or the supplied code environment."""
        return self._env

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
