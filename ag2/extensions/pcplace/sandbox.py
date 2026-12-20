# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Adapt the PC Place REST API to AG2's sandbox protocol."""

import asyncio
import atexit
import io
import logging
import math
import re
import shlex
import tarfile
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

from ag2.annotations import Variable
from ag2.tools.sandbox import ExecResult, SandboxBase

from ._client import EXEC_MAX_TIMEOUT, AsyncPCPlace, PCPlaceError, delete_pc_sync

logger = logging.getLogger(__name__)

# Environment variable names must be plain shell identifiers.
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
# PC names: lower-case letters, digits and dashes, 3 to 32 characters.
_PC_NAME = re.compile(r"[a-z][a-z0-9-]{1,30}[a-z0-9]\Z")


def check_env_names(env: dict[str, str] | None) -> None:
    """Raise ``ValueError`` unless every name in ``env`` is a shell identifier."""
    for key in env or {}:
        if not _ENV_NAME.match(key):
            raise ValueError(f"Invalid environment variable name for a PC Place sandbox: {key!r}")


def check_pc_name(name: str | None) -> None:
    """Raise ``ValueError`` unless ``name`` is ``None`` or a valid PC name."""
    if name is not None and not _PC_NAME.match(name):
        raise ValueError(
            f"Invalid PC Place PC name {name!r}: use 3-32 lower-case letters, digits and dashes, "
            "starting with a letter and not ending with a dash."
        )


def build_command(argv: list[str], env: dict[str, str]) -> str:
    """Quote ``argv`` (and ``env`` as exports) into one line for the PC's login shell.

    The trailing ``exit $?`` keeps bash from replacing itself with the last
    command, so a command killed by signal N reports ``128 + N`` (137 after an
    out-of-memory kill) rather than the API's bare 255.
    """
    command = shlex.join(argv)
    if env:
        exports = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
        command = f"export {exports}; {command}"
    return f"{command}; exit $?"


def _api_timeout(seconds: float) -> int:
    """The exec API takes whole seconds, 1 to ``EXEC_MAX_TIMEOUT``."""
    return max(1, min(EXEC_MAX_TIMEOUT, math.ceil(seconds)))


class PCPlaceSandbox(SandboxBase):
    """Sandbox backed by a PC Place PC (a full Linux VM with a persistent disk).

    Creation is lazy and failure-atomic once the API has accepted the PC:
    readiness errors and cancellation delete it. A delete that fails keeps the
    PC's name, so :meth:`aclose`, the next creation attempt and the atexit
    fallback can retry it.

    Commands run through ``bash`` as the user ``pc`` (passwordless ``sudo``).
    ``env`` is exported for every command, under the per-call ``env`` of
    :meth:`exec`.

    Use one instance from one event loop at a time; creation and close are
    serialized per loop.
    """

    def __init__(
        self,
        *,
        client: AsyncPCPlace,
        api_key: str,  # pragma: allowlist secret
        size: str = "2gb",
        name: str | None = None,
        image: str | None = None,
        internet: str | list[str] | None = None,
        timeout: float = 60,
        create_timeout: float = 300,
        workdir: str = "/home/pc",
        env: dict[str, str] | None = None,
    ) -> None:
        for arg, value in (("client", client), ("api_key", api_key), ("size", size)):
            if isinstance(value, Variable):
                raise TypeError(
                    f"PCPlaceSandbox.{arg} must be a concrete value; got Variable. "
                    "Wrap with PCPlaceEnvironment to resolve Variables from a Context."
                )
        if timeout <= 0:
            raise ValueError("`timeout` must be greater than 0 seconds.")
        if create_timeout <= 0:
            raise ValueError("`create_timeout` must be greater than 0 seconds.")
        check_env_names(env)
        check_pc_name(name)

        self._client: AsyncPCPlace | None = client
        self._size = size
        self._requested_name = name
        self._image = image
        self._internet = internet
        self._default_timeout = timeout
        self._create_timeout = create_timeout
        self._workdir = PurePosixPath(workdir)
        self._env = dict(env or {})
        self._pc_name: str | None = None
        self._ready = False
        self._paused = False
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._atexit_registered = False
        # Kept for the atexit fallback, which runs after `aclose` has dropped
        # the async client and has to delete with a fresh sync one.
        self._sync_api_key = api_key
        self._sync_base_url = client.base_url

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
    def pc_name(self) -> str | None:
        """Name of the PC, once it has been created."""
        return self._pc_name

    def _creation_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def __aenter__(self) -> "PCPlaceSandbox":
        await self._ensure_sandbox()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __deepcopy__(self, memo: dict[int, Any]) -> "PCPlaceSandbox":
        return self

    async def exec(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run ``argv`` on the PC in :attr:`workdir`.

        A timeout above the API's per-command limit (600 s) is capped there.
        """
        if not argv:
            return ExecResult(output="", exit_code=2)
        check_env_names(env)
        command = build_command(argv, {**self._env, **(env or {})})

        client, pc_name = await self._ensure_sandbox()
        exec_timeout = _api_timeout(timeout if timeout is not None else self._default_timeout)
        try:
            answer = await client.exec(pc_name, command, cwd=str(self._workdir), timeout=exec_timeout)
        except PCPlaceError as e:
            return ExecResult(output=f"PC Place error: {e}", exit_code=1)

        output = (str(answer.get("stdout") or "") + str(answer.get("stderr") or "")).strip()
        if answer.get("timed_out"):
            note = f"PC Place execution timed out after {exec_timeout}s"
            return ExecResult(output=f"{output}\n{note}" if output else note, exit_code=124)
        exit_code = answer.get("exit_code")
        # bash reports POSIX codes: 127 not found, 126 not executable, 128+N for signal N.
        if not isinstance(exit_code, int) or exit_code < 0:
            note = "PC Place execution ended without an exit status"
            return ExecResult(output=f"{output}\n{note}" if output else note, exit_code=1)
        return ExecResult(output=output, exit_code=exit_code)

    async def put_file(self, path: PurePosixPath, content: bytes) -> None:
        if path.is_absolute():
            raise ValueError(f"Absolute paths are not allowed in put_file: {path}")
        client, pc_name = await self._ensure_sandbox()
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as tar:
            member = tarfile.TarInfo(str(path))
            member.size = len(content)
            member.mode = 0o644
            member.mtime = int(time.time())
            tar.addfile(member, io.BytesIO(content))
        # The PC unpacks it as `pc`, creating missing parent directories.
        await client.upload_tar(pc_name, str(self._workdir), archive.getvalue())

    async def pause(self) -> None:
        """Pause the PC: memory and disk are kept and only storage is billed.

        The next :meth:`exec` or :meth:`put_file` resumes it, with running
        programs and files where they were. Does nothing before the PC exists.
        """
        async with self._creation_lock():
            if self._client is None or self._pc_name is None or not self._ready or self._paused:
                return
            await self._client.pause_pc(self._pc_name)
            self._paused = True

    async def resume(self) -> None:
        """Resume a paused PC now rather than on the next command."""
        async with self._creation_lock():
            await self._resume_locked()

    async def _resume_locked(self) -> None:
        if self._client is None or self._pc_name is None or not self._paused:
            return
        await self._client.start_pc(self._pc_name)
        self._paused = False

    async def _ensure_sandbox(self) -> tuple[AsyncPCPlace, str]:
        if self._closed:
            raise RuntimeError("PCPlaceSandbox has been closed.")
        if self._client is not None and self._pc_name is not None and self._ready and not self._paused:
            return self._client, self._pc_name

        async with self._creation_lock():
            if self._closed:
                raise RuntimeError("PCPlaceSandbox has been closed.")
            if self._client is None:
                raise RuntimeError("PCPlaceSandbox client has been closed.")
            client = self._client
            if self._pc_name is not None and self._ready:
                await self._resume_locked()
                return client, self._pc_name
            # A PC left behind by a failed setup must be gone before a new one exists.
            if self._pc_name is not None and not await self._delete():
                raise RuntimeError("A PC Place PC from a failed setup could not be deleted; retry later.")

            name = self._requested_name or f"ag2-{uuid.uuid4().hex[:12]}"
            created = await client.create_pc(name=name, size=self._size, image=self._image)
            pc_name = str(created.get("name") or name)
            self._pc_name = pc_name
            self._register_atexit()
            try:
                if created.get("state") != "running":
                    await client.wait_running(pc_name, timeout=self._create_timeout)
                if self._internet is not None:
                    await client.set_internet(pc_name, self._internet)
                # Commands run in the workdir, and fail if it is missing.
                prepared = await client.exec(
                    pc_name,
                    shlex.join(["mkdir", "-p", str(self._workdir)]),
                    cwd="/",
                    timeout=_api_timeout(self._default_timeout),
                )
                if prepared.get("exit_code") != 0:
                    detail = (str(prepared.get("stdout") or "") + str(prepared.get("stderr") or "")).strip()
                    raise RuntimeError(f"Could not create workdir {self._workdir} on PC Place PC: {detail}")
            except BaseException:
                # On failure the name stays for `aclose`, the next attempt and
                # the atexit fallback to retry.
                await asyncio.shield(self._delete())
                raise

            self._ready = True
            logger.info("PC Place PC created (name=%s, size=%s)", pc_name, self._size)
            return client, pc_name

    async def aclose(self) -> None:
        """Delete the PC and release the client.

        Safe to call repeatedly. Waits for a creation in progress on the same
        event loop, so a PC that is still being created is deleted too. A
        delete that fails keeps both the PC's name and the client so a later
        call can retry; the atexit fallback stays armed for the case where no
        retry comes.
        """
        self._closed = True
        async with self._creation_lock():
            if self._pc_name is not None and not await self._delete():
                return
            if self._client is not None:
                try:
                    await self._client.close()
                except Exception as e:
                    logger.debug("Suppressed exception during PC Place client close: %s", e)
                self._client = None

    async def _delete(self) -> bool:
        """Delete the PC this sandbox owns; whether it is gone afterwards."""
        pc_name = self._pc_name
        assert pc_name is not None and self._client is not None
        try:
            await self._client.delete_pc(pc_name)  # a PC already gone counts as deleted
        except Exception as e:
            logger.debug("Suppressed exception during PC Place PC delete: %s", e)
            return False
        # A shielded delete can finish after a later call already replaced the name.
        if self._pc_name == pc_name:
            self._pc_name = None
            self._ready = False
            self._paused = False
            self._unregister_atexit()
        return True

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self._atexit_close)
            self._atexit_registered = True

    def _unregister_atexit(self) -> None:
        if self._atexit_registered:
            atexit.unregister(self._atexit_close)
            self._atexit_registered = False

    def _atexit_close(self) -> None:
        if self._pc_name is None:
            return
        try:
            delete_pc_sync(api_key=self._sync_api_key, base_url=self._sync_base_url, name=self._pc_name)
        except Exception as e:
            logger.debug("Suppressed exception during atexit PC Place PC cleanup: %s", e)
