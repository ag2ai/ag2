# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Remote sandbox collaborators for tests that must observe commands without running them."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath

from ag2.context import ConversationContext
from ag2.tools.sandbox import ExecResult, Sandbox, SandboxBase


class RecordingSandbox(SandboxBase):
    def __init__(self) -> None:
        self.execs: list[list[str]] = []
        self.loops: list[asyncio.AbstractEventLoop] = []

    @property
    def workdir(self) -> PurePosixPath:
        return PurePosixPath("/workspace")

    @property
    def host_workdir(self) -> Path | None:
        return None

    async def exec(
        self, argv: list[str], *, env: dict[str, str] | None = None, timeout: float | None = None
    ) -> ExecResult:
        self.loops.append(asyncio.get_running_loop())
        self.execs.append(list(argv))
        return ExecResult(output="ok", exit_code=0)


class RecordingFactory:
    def __init__(self, sandbox: Sandbox) -> None:
        self.sandbox = sandbox
        self.contexts: list[ConversationContext | None] = []

    @asynccontextmanager
    async def open(self, context: ConversationContext | None = None) -> AsyncGenerator[Sandbox]:
        self.contexts.append(context)
        yield self.sandbox


class WorkdirDeclaringFactory(RecordingFactory):
    @property
    def workdir(self) -> PurePosixPath:
        return PurePosixPath("/home/agent")
