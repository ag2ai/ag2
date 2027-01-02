# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Adapt the Floo Python SDK (``floo-sandbox``) to AG2's sandbox protocol."""

import asyncio
import atexit
import logging
import os
from contextlib import suppress
from pathlib import Path, PurePosixPath

import floo_sandbox
from floo_sandbox import Error as FlooError
from floo_sandbox import Image
from floo_sandbox.exception import SandboxFilesystemNotFoundError, SandboxTimeoutError

from ag2.annotations import Variable
from ag2.tools.sandbox import ExecResult, SandboxBase

logger = logging.getLogger(__name__)


class FlooSandbox(SandboxBase):
    """Sandbox backed by a Floo sandbox.

    All parameters are concrete values; :class:`Variable` resolution lives on
    :class:`~ag2.extensions.floo.FlooEnvironment`.

    The sandbox is created on ``__aenter__`` (or lazily on first use) and
    terminated on ``__aexit__`` / :meth:`aclose`. A Floo sandbox's files live
    in a workspace that needs no machine; a micro-VM attaches only while a
    command runs.

    The ``floo-sandbox`` SDK reads its API key from the ``FLOO_API_KEY``
    environment variable and offers no public client-from-key constructor,
    so an explicit ``api_key`` is bridged into that variable before the
    sandbox is created. ``FLOO_ORG_ID`` is honoured by the SDK as-is.

    Args:
        api_key: Floo API key. ``None`` lets the SDK read ``FLOO_API_KEY``.
        app_name: Name of the Floo app the sandbox is created under
            (looked up with ``create_if_missing=True``).
        image: A ``floo_sandbox.Image``, or a registry tag (for example
            ``"python:3.12"``) wrapped with ``Image.from_registry``.
            ``None`` uses ``Image.debian_slim()``.
        env_vars: Environment variables set on the sandbox at creation.
        timeout: Default per-command timeout in seconds.
        sandbox_timeout: Sandbox lifetime in seconds, passed as the
            ``timeout`` of ``Sandbox.create``.
        workdir: Sandbox-side directory commands and relative paths
            resolve against. Created on startup if it does not exist.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,  # pragma: allowlist secret
        app_name: str = "ag2",
        image: "str | Image | None" = None,
        env_vars: dict[str, str] | None = None,
        timeout: float = 60,
        sandbox_timeout: int = 300,
        workdir: str = "/workspace",
    ) -> None:
        for name, value in (("api_key", api_key), ("app_name", app_name), ("image", image), ("env_vars", env_vars)):
            if isinstance(value, Variable):
                raise TypeError(
                    f"FlooSandbox.{name} must be a concrete value; got Variable. "
                    "Wrap with FlooEnvironment to resolve Variables from a Context."
                )
        if timeout <= 0:
            raise ValueError("`timeout` must be greater than 0 seconds.")
        if sandbox_timeout < 1:
            raise ValueError("`sandbox_timeout` must be >= 1 second.")

        self._api_key = api_key
        self._app_name = app_name
        self._image = image
        self._env_vars = env_vars
        self._default_timeout = timeout
        self._sandbox_timeout = sandbox_timeout
        self._workdir = PurePosixPath(workdir)

        self._sandbox: floo_sandbox.Sandbox | None = None
        # See DaytonaSandbox for the cross-loop rationale: creation is async,
        # so a per-loop lock guards the one-time creation only.
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._atexit_registered = False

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
        """ID of the Floo sandbox, or ``None`` before creation / after termination."""
        return self._sandbox.object_id if self._sandbox is not None else None

    def _creation_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def __aenter__(self) -> "FlooSandbox":
        await self._ensure_sandbox()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __deepcopy__(self, memo: dict) -> "FlooSandbox":  # type: ignore[type-arg]
        # A live cloud-sandbox handle holding loop-bound async state: sharing
        # on copy is the only sane semantics (lets a bare FlooSandbox be
        # attached to a tool).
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
            process = await sandbox.exec.aio(
                *argv,
                workdir=str(self._workdir),
                env=env,
                timeout=int(exec_timeout),
            )
            exit_code = await process.wait.aio()
            stdout = await process.stdout.read.aio()
            stderr = await process.stderr.read.aio()
        except SandboxTimeoutError as e:
            return ExecResult(output=f"Execution timed out: {e}", exit_code=124)
        except FlooError as e:
            return ExecResult(output=f"Floo error: {e}", exit_code=1)

        return ExecResult(output=(stdout + stderr).strip(), exit_code=exit_code)

    async def put_file(self, path: PurePosixPath, content: bytes) -> None:
        if path.is_absolute():
            raise ValueError(f"Absolute paths are not allowed in put_file: {path}")
        sandbox = await self._ensure_sandbox()
        target = self._workdir / path
        await sandbox.filesystem.make_directory.aio(str(target.parent))
        await sandbox.filesystem.write_bytes.aio(content, str(target))

    async def remove_file(self, path: PurePosixPath) -> None:
        if path.is_absolute():
            raise ValueError(f"Absolute paths are not allowed in remove_file: {path}")
        sandbox = await self._ensure_sandbox()
        target = self._workdir / path
        with suppress(SandboxFilesystemNotFoundError):
            await sandbox.filesystem.remove.aio(str(target))

    async def _ensure_sandbox(self) -> floo_sandbox.Sandbox:
        if self._closed:
            raise RuntimeError("FlooSandbox has been closed.")
        if self._sandbox is not None:
            return self._sandbox
        async with self._creation_lock():
            if self._closed:
                raise RuntimeError("FlooSandbox has been closed.")
            if self._sandbox is not None:
                return self._sandbox
            if self._api_key is not None:
                # The SDK's only public key channel is the environment.
                os.environ["FLOO_API_KEY"] = self._api_key
            app = await floo_sandbox.App.lookup.aio(self._app_name, create_if_missing=True)
            image: Image
            if self._image is None:
                image = Image.debian_slim()
            elif isinstance(self._image, str):
                image = Image.from_registry(self._image)
            else:
                image = self._image
            sandbox = await floo_sandbox.Sandbox.create.aio(
                app=app,
                image=image,
                env=self._env_vars or {},
                timeout=self._sandbox_timeout,
            )
            self._sandbox = sandbox
            if not self._atexit_registered:
                atexit.register(self._atexit_close)
                self._atexit_registered = True
            await sandbox.filesystem.make_directory.aio(str(self._workdir))
            logger.info("Floo sandbox created (id=%s)", sandbox.object_id)
            return sandbox

    async def aclose(self) -> None:
        """Terminate the sandbox. Safe to call multiple times."""
        if self._atexit_registered:
            atexit.unregister(self._atexit_close)
            self._atexit_registered = False
        self._closed = True
        if self._sandbox is not None:
            try:
                await self._sandbox.terminate.aio()
            except Exception as e:
                logger.debug("Suppressed exception during sandbox termination: %s", e)
            self._sandbox = None

    def _atexit_close(self) -> None:
        if self._sandbox is None:
            return
        try:
            # `terminate` also has a synchronous form, usable without a loop.
            self._sandbox.terminate()
        except Exception as e:
            logger.debug("Suppressed exception during atexit sandbox cleanup: %s", e)
