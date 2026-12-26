# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Adapt the BlinkVM Python SDK to AG2's sandbox protocol."""

import asyncio
import atexit
import logging
import math
import shlex
import time
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Any

from blinkvm import (
    AsyncSandbox,
    CommandExitException,
    FileNotFoundException,
    SandboxError,
    SandboxNotFoundException,
    TimeoutException,
)
from blinkvm import Sandbox as SyncSandbox

from ag2.annotations import Variable
from ag2.tools.sandbox import ExecResult, SandboxBase

logger = logging.getLogger(__name__)

# The SDK's own default server-side lifetime, in seconds.
DEFAULT_SANDBOX_TIMEOUT = 300

# Headroom kept on the server-side lifetime beyond a running command's own
# timeout, so a command never outlives the sandbox it runs in.
_LIFETIME_GRACE = 30

# Connection settings the sync atexit fallback needs to reach the same API.
_API_PARAMS = frozenset({"api_key", "api_url", "domain", "request_timeout", "headers"})


class BlinkVMSandbox(SandboxBase):
    """Sandbox backed by a BlinkVM cloud sandbox.

    All parameters are concrete values; :class:`Variable` resolution lives on
    :class:`~ag2.extensions.blinkvm.BlinkVMEnvironment`.

    The sandbox is created on ``__aenter__`` (or lazily on first use) and
    killed on ``__aexit__`` / :meth:`aclose`. BlinkVM deletes a sandbox once
    its server-side lifetime runs out, which bounds a leak when client
    cleanup never runs. While the sandbox is in use, every command extends
    that lifetime once less than half of it is left, and always far enough to
    cover the command's own timeout; the lifetime is never shortened. An idle
    sandbox therefore lives at least half of ``sandbox_timeout`` after its
    last command. A sandbox that is gone is reported as an error and is never
    silently recreated, since a new one would not have its files.

    Commands run as the sandbox's default user in a login shell, so ``argv``
    is quoted with :func:`shlex.join` and missing programs exit with 127.

    Use one instance from one event loop at a time; creation, refreshes and
    close are serialized per loop.

    Args:
        template: BlinkVM template name or ID. ``None`` uses the SDK default,
            which ships ``python``, ``bash`` and ``node``.
        env_vars: Environment variables set for every command.
        timeout: Default per-command timeout in seconds.
        sandbox_timeout: Server-side lifetime in seconds that commands keep
            extending. ``None`` uses the SDK default (300 seconds).
        workdir: Sandbox-side directory commands and relative paths resolve
            against. Created on startup if it does not exist.
        create_options: Extra keyword arguments forwarded to
            ``AsyncSandbox.create`` (for example ``api_key``, ``api_url``,
            ``metadata``, ``allow_internet_access``, ``network``,
            ``lifecycle``, ``cpu_count`` or ``memory_mb``).
    """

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
        for name, value in (("template", template), ("env_vars", env_vars), ("create_options", create_options)):
            if isinstance(value, Variable):
                raise TypeError(
                    f"BlinkVMSandbox.{name} must be a concrete value; got Variable. "
                    "Wrap with BlinkVMEnvironment to resolve Variables from a Context."
                )
        if timeout <= 0:
            raise ValueError("`timeout` must be greater than 0 seconds.")
        if sandbox_timeout is not None and sandbox_timeout <= 0:
            raise ValueError("`sandbox_timeout` must be greater than 0 seconds.")

        self._template = template
        self._env_vars = env_vars
        self._default_timeout = timeout
        self._lifetime = sandbox_timeout if sandbox_timeout is not None else DEFAULT_SANDBOX_TIMEOUT
        self._workdir = PurePosixPath(workdir)
        self._create_options = dict(create_options or {})
        # Connection settings for the sync atexit fallback, which cannot reuse
        # the async handle once the event loop that owns it is gone.
        self._api_params = {k: v for k, v in self._create_options.items() if k in _API_PARAMS}

        # Set as soon as BlinkVM returns a sandbox, so cleanup can reach it;
        # handed to callers only once `_ready`, after setup succeeded.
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
        """ID of the BlinkVM sandbox this object still owns, or ``None`` once it is killed."""
        return self._sandbox.sandbox_id if self._sandbox is not None else None

    def _loop_lock(self) -> asyncio.Lock:
        # Serializes creation, lifetime refreshes and close on one event loop.
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def __aenter__(self) -> "BlinkVMSandbox":
        await self._ensure_sandbox()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __deepcopy__(self, memo: dict[int, Any]) -> "BlinkVMSandbox":
        # A live cloud-sandbox handle: sharing on copy is the only sane semantics.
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
        except SandboxNotFoundException as e:
            return _gone(e)
        except SandboxError as e:
            # The command never started, so a failed refresh is not a command
            # timeout even when the SDK reports it as `TimeoutException`.
            return ExecResult(output=f"BlinkVM could not extend the sandbox lifetime: {e}", exit_code=1)

        try:
            result = await sandbox.commands.run(
                shlex.join(argv),
                envs=env,
                cwd=str(self._workdir),
                timeout=exec_timeout,
            )
        except CommandExitException as e:
            return _exit_result(e.stdout + e.stderr, e.exit_code)
        except TimeoutException as e:
            # A request that timed out looks the same as a command that did,
            # so ask before telling the model its command merely ran too long.
            try:
                running = await sandbox.is_running()
            except Exception as check_error:
                return ExecResult(
                    output=f"BlinkVM execution timed out after {exec_timeout}s, and the sandbox state "
                    f"could not be checked: {check_error}",
                    exit_code=1,
                )
            if running:
                return ExecResult(output=f"BlinkVM execution timed out after {exec_timeout}s", exit_code=124)
            return _gone(e)
        except SandboxNotFoundException as e:
            return _gone(e)
        except SandboxError as e:
            return ExecResult(output=f"BlinkVM error: {e}", exit_code=1)

        return _exit_result(result.stdout + result.stderr, result.exit_code)

    async def put_file(self, path: PurePosixPath, content: bytes) -> None:
        if path.is_absolute():
            raise ValueError(f"Absolute paths are not allowed in put_file: {path}")
        sandbox = await self._ensure_sandbox()
        # `files.write` creates missing parent directories.
        await sandbox.files.write(str(self._workdir / path), content)

    async def remove_file(self, path: PurePosixPath) -> None:
        if path.is_absolute():
            raise ValueError(f"Absolute paths are not allowed in remove_file: {path}")
        sandbox = await self._ensure_sandbox()
        # A path that is already gone is not an error.
        with suppress(FileNotFoundException):
            await sandbox.files.remove(str(self._workdir / path))

    async def _keep_alive(self, sandbox: AsyncSandbox, exec_timeout: float) -> None:
        """Extend the server-side lifetime when it would lapse soon.

        Refreshes at most once per half lifetime, and always when the command
        about to run could outlast what is left. BlinkVM's ``set_timeout`` sets
        the lifetime from now, so it can also shorten it; refreshes are
        serialized and only ever move the deadline later, which keeps it
        covering every command already running.
        """
        needed = math.ceil(exec_timeout) + _LIFETIME_GRACE
        async with self._loop_lock():
            now = time.monotonic()
            if self._expires_at - now > max(needed, self._lifetime / 2):
                return
            lifetime = max(self._lifetime, needed)
            # `kill` and `set_timeout` take a sandbox ID on the class and none on an
            # instance; the SDK's annotations only describe the class form.
            await sandbox.set_timeout(lifetime)  # type: ignore[call-arg,arg-type]
            self._expires_at = now + lifetime

    async def _ensure_sandbox(self) -> AsyncSandbox:
        if self._closed:
            raise RuntimeError("BlinkVMSandbox has been closed.")
        if self._ready and self._sandbox is not None:
            return self._sandbox

        async with self._loop_lock():
            if self._closed:
                raise RuntimeError("BlinkVMSandbox has been closed.")
            if self._ready and self._sandbox is not None:
                return self._sandbox
            # A sandbox left behind by a failed setup must be gone before a new one exists.
            if self._sandbox is not None and not await self._kill():
                raise RuntimeError("A BlinkVM sandbox from a failed setup could not be killed; retry later.")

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
                await sandbox.files.mkdir(str(self._workdir))
            except BaseException:
                # On failure the handle stays for `aclose` and the atexit fallback to retry.
                await asyncio.shield(self._kill())
                raise

            if self._closed:
                # `aclose` ran while this creation was in flight.
                await self._kill()
                raise RuntimeError("BlinkVMSandbox has been closed.")
            self._expires_at = started + self._lifetime
            self._ready = True
            logger.info("BlinkVM sandbox created (id=%s)", sandbox.sandbox_id)
            return sandbox

    async def aclose(self) -> None:
        """Kill the sandbox. Safe to call repeatedly.

        Waits for a creation in progress on the same event loop, so a sandbox
        that is still being created is killed too. A kill that fails keeps the
        handle so a later call can retry, and leaves the atexit fallback armed
        for the case where no retry comes.
        """
        self._closed = True
        async with self._loop_lock():
            if self._sandbox is not None:
                await self._kill()

    async def _kill(self) -> bool:
        sandbox = self._sandbox
        assert sandbox is not None
        try:
            # Returns False when the sandbox was already gone, which counts as killed.
            await sandbox.kill()  # type: ignore[call-arg]
        except Exception as e:
            logger.debug("Suppressed exception during BlinkVM sandbox kill: %s", e)
            return False
        # A shielded kill can finish after a later call already replaced the handle.
        if self._sandbox is sandbox:
            self._sandbox = None
            self._ready = False
            atexit.unregister(self._atexit_close)
        return True

    def _atexit_close(self) -> None:
        if self._sandbox is None:
            return
        try:
            # The sync class forwards `kill(sandbox_id)` to the async one at runtime.
            SyncSandbox.kill(self._sandbox.sandbox_id, **self._api_params)  # type: ignore[attr-defined]
        except Exception as e:
            logger.debug("Suppressed exception during atexit BlinkVM sandbox cleanup: %s", e)


def _exit_result(output: str, exit_code: int) -> ExecResult:
    output = output.strip()
    # A negative code means the command ended without reporting an exit
    # status, for example when a signal killed the shell itself.
    if exit_code < 0:
        note = "BlinkVM execution ended without an exit status"
        return ExecResult(output=f"{output}\n{note}" if output else note, exit_code=1)
    return ExecResult(output=output, exit_code=exit_code)


def _gone(error: Exception) -> ExecResult:
    return ExecResult(
        output=f"BlinkVM sandbox is no longer available (it expired or was killed): {error}",
        exit_code=1,
    )
