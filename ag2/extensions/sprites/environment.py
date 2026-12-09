# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import os
import threading
from collections.abc import AsyncGenerator, Hashable
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from sprites import AsyncSprite

from ag2.annotations import Variable
from ag2.tools.builtin._resolve import resolve_variable
from ag2.tools.code import CodeLanguage
from ag2.tools.sandbox import CodeAdapter, LanguageRunner

from .sandbox import SpritesSandbox

if TYPE_CHECKING:
    from ag2.context import ConversationContext


class SpritesEnvironment:
    """Shared Sprite backend for SandboxCodeTool and SandboxShellTool.

    The caller owns the async Sprite and SDK client; this environment never
    creates, deletes, or resets them. ``env_vars`` may be a
    :class:`~ag2.annotations.Variable`, resolved on :meth:`open` against the
    active :class:`~ag2.context.ConversationContext`. One
    :class:`SpritesSandbox` is cached per resolved ``env_vars``, and every
    sandbox runs in the same Sprite, so files persist across tool calls.
    Scope one environment to the users or agents intended to share its files.

    Args:
        sprite: An existing async Sprite handle, owned by the caller.
        workdir: Existing absolute POSIX directory inside the Sprite.
        timeout: Default per-command deadline in seconds.
        max_output: Maximum characters of combined command output to return.
        env_vars: Environment variables merged into each command, or a
            ``Variable`` naming them in the context.
    """

    def __init__(
        self,
        sprite: AsyncSprite,
        *,
        workdir: str | os.PathLike[str] = "/home/sprite",
        timeout: float = 60,
        max_output: int = 100_000,
        env_vars: "dict[str, str] | Variable | None" = None,
    ) -> None:
        # Building one sandbox validates the arguments at the call site.
        default = SpritesSandbox(
            sprite,
            workdir=workdir,
            timeout=timeout,
            max_output=max_output,
            env_vars=None if isinstance(env_vars, Variable) else env_vars,
        )
        self._sprite = sprite
        self._workdir = default.workdir
        self._timeout = timeout
        self._max_output = max_output
        self._env_vars = env_vars

        self._cache: dict[Hashable, SpritesSandbox] = {}
        self._cache_lock = threading.Lock()

    @property
    def workdir(self) -> PurePosixPath:
        """Working directory exposed to the agent's tools."""
        return self._workdir

    def code_environment(self, *, languages: tuple[CodeLanguage, ...] = ("python", "bash")) -> CodeAdapter:
        """A :class:`~ag2.tools.sandbox.CodeAdapter` that runs code from files in the Sprite.

        The Sprites API rejects any command argument over about 8 KiB and
        carries arguments in the request URL. These runners upload the code
        with the filesystem API and execute the file instead of passing it to
        ``python -c`` or ``bash -c``::

            env = SpritesEnvironment(sprite)
            tool = SandboxCodeTool(env.code_environment())
        """
        return CodeAdapter(
            self,
            languages=languages,
            runners={
                "python": LanguageRunner(file_extension="py", file_runner_argv=("python",)),
                "bash": LanguageRunner(file_extension="sh", file_runner_argv=("bash",)),
            },
        )

    @asynccontextmanager
    async def open(
        self,
        context: "ConversationContext | None" = None,
    ) -> AsyncGenerator[SpritesSandbox]:
        """Yield the sandbox for the resolved ``env_vars``.

        Raises:
            RuntimeError: If ``env_vars`` is a ``Variable`` but no ``context``
                was given to resolve it.
            KeyError: If the ``Variable`` is missing from the context and has
                no default.
        """
        env_vars = (
            resolve_variable(self._env_vars, context, param_name="env_vars") if context else self._env_vars
        ) or {}
        if isinstance(env_vars, Variable):
            raise RuntimeError(
                "Sprites `env_vars` given as Variable but no Context available to resolve it. "
                "Variables are only resolvable when the sandbox is driven from an Agent "
                "(SandboxCodeTool / SandboxShellTool wrappers forward the active Context)."
            )

        key: Hashable = tuple(sorted(env_vars.items()))
        with self._cache_lock:
            sandbox = self._cache.get(key)
            if sandbox is None:
                sandbox = SpritesSandbox(
                    self._sprite,
                    workdir=self._workdir,
                    timeout=self._timeout,
                    max_output=self._max_output,
                    env_vars=dict(env_vars),
                )
                self._cache[key] = sandbox
        yield sandbox

    async def aclose(self) -> None:
        """Forget cached sandboxes, leaving the caller-owned Sprite and client open."""
        with self._cache_lock:
            self._cache.clear()

    async def __aenter__(self) -> "SpritesEnvironment":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __deepcopy__(self, memo: dict[int, Any]) -> "SpritesEnvironment":
        # Tools are copied when attached to agents; the cache and lock are shared.
        return self
