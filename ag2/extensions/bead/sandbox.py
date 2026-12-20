# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Adapt the native bead Python SDK to AG2's sandbox protocol."""

import asyncio
import atexit
import logging
import math
import shlex
import time
from pathlib import Path, PurePosixPath
from typing import Any

from beadrun import AsyncSandbox
from beadrun import Sandbox as SyncSandbox
from beadrun.sandbox import (
    ApiParams,
    SandboxException,
    SandboxNotFoundException,
)

from ag2.tools.sandbox import ExecResult, SandboxBase

logger = logging.getLogger(__name__)

_LIFETIME_GRACE = 30
_API_PARAMS = frozenset(ApiParams.__annotations__)


class BeadSandbox(SandboxBase):
    """Sandbox backed by the native bead Python SDK."""

    def __init__(
        self,
        *,
        template: str | None = None,
        env_vars: dict[str, str] | None = None,
        timeout: float = 60,
        sandbox_timeout: int | None = None,
        workdir: str = "/home/user",
        create_options: dict[str, Any] | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("`timeout` must be greater than 0 seconds.")
        if sandbox_timeout is not None and sandbox_timeout <= 0:
            raise ValueError("`sandbox_timeout` must be greater than 0 seconds.")

        self._template = template
        self._env_vars = env_vars
        self._default_timeout = timeout
        self._lifetime = sandbox_timeout if sandbox_timeout is not None else AsyncSandbox.default_sandbox_timeout
        self._workdir = PurePosixPath(workdir)
        self._create_options = dict(create_options or {})
        self._api_params = {key: value for key, value in self._create_options.items() if key in _API_PARAMS}
        self._sandbox: AsyncSandbox | None = None
        self._ready = False
        self._expires_at = 0.0
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    @property
    def workdir(self) -> PurePosixPath:
        return self._workdir

    @property
    def host_workdir(self) -> Path | None:
        return None

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def sandbox_id(self) -> str | None:
        return self._sandbox.sandbox_id if self._sandbox is not None else None

    def _loop_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def __aenter__(self) -> "BeadSandbox":
        await self._ensure_sandbox()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __deepcopy__(self, memo: dict[int, Any]) -> "BeadSandbox":
        return self

    async def exec(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        if not argv:
            return ExecResult(output="", exit_code=2)

        sandbox = await self._ensure_sandbox()
        exec_timeout = timeout if timeout is not None else self._default_timeout
        try:
            await self._keep_alive(sandbox, exec_timeout)
        except SandboxException as error:
            if _is_gone(error):
                return _gone(error)
            return ExecResult(output=f"Bead could not extend the sandbox lifetime: {error}", exit_code=1)

        try:
            result = await sandbox.commands.run(
                shlex.join(argv),
                envs=env,
                cwd=str(self._workdir),
                timeout=exec_timeout,
            )
        except SandboxException as error:
            if _is_command_exit(error):
                return ExecResult(
                    output=((getattr(error, "stdout", "") or "") + (getattr(error, "stderr", "") or "")).strip(),
                    exit_code=error.exit_code,
                )
            if _is_timeout(error):
                try:
                    running = await sandbox.is_running()
                except Exception as check_error:
                    return ExecResult(
                        output=f"Bead execution timed out after {exec_timeout}s, and the sandbox state "
                        f"could not be checked: {check_error}",
                        exit_code=1,
                    )
                if running:
                    return ExecResult(output=f"Bead execution timed out after {exec_timeout}s", exit_code=124)
                return _gone(error)
            if _is_gone(error):
                return _gone(error)
            return ExecResult(output=f"Bead error: {error}", exit_code=1)

        return ExecResult(output=(result.stdout + result.stderr).strip(), exit_code=result.exit_code)

    async def put_file(self, path: PurePosixPath, content: bytes) -> None:
        if path.is_absolute():
            raise ValueError(f"Absolute paths are not allowed in put_file: {path}")
        sandbox = await self._ensure_sandbox()
        await sandbox.files.write(str(self._workdir / path), content)

    async def remove_file(self, path: PurePosixPath) -> None:
        if path.is_absolute():
            raise ValueError(f"Absolute paths are not allowed in remove_file: {path}")
        sandbox = await self._ensure_sandbox()
        await sandbox.files.remove(str(self._workdir / path))

    async def _keep_alive(self, sandbox: AsyncSandbox, exec_timeout: float) -> None:
        needed = math.ceil(exec_timeout) + _LIFETIME_GRACE
        async with self._loop_lock():
            now = time.monotonic()
            if self._expires_at - now > max(needed, self._lifetime / 2):
                return
            lifetime = max(self._lifetime, needed)
            await sandbox.set_timeout(lifetime)
            self._expires_at = now + lifetime

    async def _ensure_sandbox(self) -> AsyncSandbox:
        if self._closed:
            raise RuntimeError("BeadSandbox has been closed.")

        async with self._loop_lock():
            if self._closed:
                raise RuntimeError("BeadSandbox has been closed.")
            if self._ready and self._sandbox is not None:
                return self._sandbox
            if self._sandbox is not None and not await self._kill():
                raise RuntimeError("A bead sandbox from a failed setup could not be killed; retry later.")

            started = time.monotonic()
            sandbox = await AsyncSandbox.create(
                self._template,
                timeout=self._lifetime,
                envs=self._env_vars,
                **self._create_options,
            )
            self._sandbox = sandbox
            atexit.register(self._atexit_close)
            try:
                await sandbox.files.make_dir(str(self._workdir))
            except BaseException:
                await asyncio.shield(self._kill())
                raise

            if self._closed:
                await self._kill()
                raise RuntimeError("BeadSandbox has been closed.")
            self._expires_at = started + self._lifetime
            self._ready = True
            logger.info("Bead sandbox created (id=%s)", sandbox.sandbox_id)
            return sandbox

    async def aclose(self) -> None:
        self._closed = True
        async with self._loop_lock():
            if self._sandbox is not None:
                await self._kill()

    async def _kill(self) -> bool:
        sandbox = self._sandbox
        assert sandbox is not None
        try:
            await sandbox.kill()
        except Exception as error:
            logger.debug("Suppressed exception during bead sandbox kill: %s", error)
            return False
        if self._sandbox is sandbox:
            self._sandbox = None
            self._ready = False
            atexit.unregister(self._atexit_close)
        return True

    def _atexit_close(self) -> None:
        if self._sandbox is None:
            return
        try:
            SyncSandbox.kill(self._sandbox.sandbox_id, **self._api_params)
        except Exception as error:
            logger.debug("Suppressed exception during atexit bead sandbox cleanup: %s", error)


def _gone(error: Exception) -> ExecResult:
    return ExecResult(
        output=f"Bead sandbox is no longer available (it expired, was paused, or was killed): {error}",
        exit_code=1,
    )


def _is_command_exit(error: SandboxException) -> bool:
    return isinstance(getattr(error, "exit_code", None), int) and hasattr(error, "stdout") and hasattr(error, "stderr")


def _is_timeout(error: SandboxException) -> bool:
    return error.__class__.__name__ in {"TimeoutException", "SandboxNotRunningException", "SandboxUnreachableException"}


def _is_gone(error: SandboxException) -> bool:
    return isinstance(error, SandboxNotFoundException) or error.__class__.__name__ == "NotFoundException"
