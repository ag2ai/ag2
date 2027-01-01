# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import os
import shutil
import sys
from collections.abc import Callable, Generator
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Any

from watchdog.observers import Observer
from watchdog.observers.polling import PollingObserver

from ._mutation import KnowledgeMutationScope
from .base import ChangeCallback, ChangeSubscription, NoopChangeSubscription, _normalize, _validate_read_range


async def _deliver(callback: ChangeCallback, path: str) -> None:
    await callback(path)


class _DiskChangeHandler:
    """watchdog ``FileSystemEventHandler`` that bridges to an async callback.

    The watchdog observer runs in a background thread and calls this
    handler synchronously on file events. We translate the physical
    path back into its store-relative virtual form and schedule the
    async ``callback`` on the main event loop via
    :func:`asyncio.run_coroutine_threadsafe`.

    Directory events are ignored — only file-level writes / creations /
    deletions / moves are delivered, matching the ``MemoryKnowledgeStore``
    contract where every change is observed as a file path.
    """

    def __init__(
        self,
        *,
        root: Path,
        virtual_prefix: str,
        loop: asyncio.AbstractEventLoop,
        callback: ChangeCallback,
    ) -> None:
        self._root = root
        self._virtual_prefix = virtual_prefix
        self._loop = loop
        self._callback = callback

    def _virtual_path_for(self, src_path: str) -> str | None:
        try:
            rel = Path(src_path).resolve().relative_to(self._root)
        except ValueError:
            return None
        virtual = "/" + str(rel).replace("\\", "/")
        if self._virtual_prefix != "/":
            prefix = self._virtual_prefix.rstrip("/") + "/"
            if virtual != self._virtual_prefix and not virtual.startswith(prefix):
                return None
        return virtual

    def _dispatch(self, src_path: str) -> None:
        virtual = self._virtual_path_for(src_path)
        if virtual is None:
            return
        coro = _deliver(self._callback, virtual)
        try:
            asyncio.run_coroutine_threadsafe(coro, self._loop)
        except RuntimeError:
            coro.close()

    def on_modified(self, event: Any) -> None:
        if getattr(event, "is_directory", False):
            return
        self._dispatch(event.src_path)

    def on_created(self, event: Any) -> None:
        if getattr(event, "is_directory", False):
            return
        self._dispatch(event.src_path)

    def on_deleted(self, event: Any) -> None:
        if getattr(event, "is_directory", False):
            return
        self._dispatch(event.src_path)

    def on_moved(self, event: Any) -> None:
        if getattr(event, "is_directory", False):
            return
        self._dispatch(event.src_path)
        dest = getattr(event, "dest_path", None) or event.src_path
        if dest != event.src_path:
            self._dispatch(dest)

    def dispatch(self, event: Any) -> None:
        """watchdog's entry point. Delegates to the per-type hooks above."""
        event_type = getattr(event, "event_type", "")
        if event_type == "modified":
            self.on_modified(event)
        elif event_type == "created":
            self.on_created(event)
        elif event_type == "deleted":
            self.on_deleted(event)
        elif event_type == "moved":
            self.on_moved(event)


class _DiskChangeSubscription:
    """Handle returned by :meth:`DiskKnowledgeStore.on_change`.

    Wraps the live watchdog ``Observer`` and ensures ``close()`` stops
    and joins the background thread so the subscription never leaks a
    daemon thread past the caller's lifetime.
    """

    def __init__(self, observer: Any) -> None:
        self._observer = observer
        self._closed = False

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._shutdown)

    def _shutdown(self) -> None:
        with contextlib.suppress(Exception):  # pragma: no cover — watchdog internals
            self._observer.unschedule_all()
        with contextlib.suppress(Exception):  # pragma: no cover
            self._observer.stop()
        with contextlib.suppress(Exception):  # pragma: no cover
            self._observer.join(timeout=2.0)


def _is_within_protected_path(path: Path, directory: Path) -> bool:
    depth = len(directory.parts)
    if len(path.parts) < depth:
        return False
    candidate = Path(*path.parts[:depth])
    if str(candidate).casefold() == str(directory).casefold():
        return True
    # The protected directory also reserves filesystem aliases such as Unicode spellings.
    try:
        return candidate.samefile(directory)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _linux_mount_id(path: Path) -> int:
    if sys.platform != "linux":
        raise NotImplementedError("Mount IDs are only supported on Linux.")
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            with Path(f"/proc/self/fdinfo/{fd}").open(encoding="ascii") as info:
                for line in info:
                    if line.startswith("mnt_id:"):
                        return int(line.partition(":")[2])
        finally:
            os.close(fd)
        raise ValueError("Missing mnt_id in fdinfo")
    except (OSError, ValueError) as exc:
        raise PermissionError("Cannot verify the filesystem mount for a scoped knowledge mutation.") from exc


def _linux_is_within(path: Path, directory: Path) -> bool:
    if path.is_relative_to(directory):
        return True
    if len(path.parts) < len(directory.parts):
        return False
    # Check divergent components from the root down: unrelated mount-table
    # entries need not be accessible below the point where they diverge.
    candidate = actual = Path("/")
    try:
        for left, right in zip(path.parts[1:], directory.parts[1:]):
            candidate /= left
            actual /= right
            if candidate != actual and not candidate.samefile(actual):
                return False
    except (FileNotFoundError, NotADirectoryError):
        return False
    # A bind mount and its source can share an inode without being the same location.
    return _linux_mount_id(candidate) == _linux_mount_id(directory)


def _linux_mount_points() -> Generator[Path]:
    # st_dev and ismount() cannot distinguish same-filesystem bind mounts.
    try:
        mountinfo = Path("/proc/self/mountinfo").read_bytes()
    except OSError as exc:
        raise PermissionError("Cannot verify filesystem mounts for a scoped knowledge mutation.") from exc
    for line in mountinfo.split(b"\n"):
        if not line:
            continue
        mount = line.split(b" ", 5)[4]
        # mountinfo escapes whitespace and backslashes in path fields.
        mount = mount.replace(b"\\040", b" ").replace(b"\\011", b"\t").replace(b"\\012", b"\n")
        yield Path(os.fsdecode(mount.replace(b"\\134", b"\\")))


def _crosses_mount(root: Path, target: Path, *, recursive: bool) -> bool:
    if sys.platform == "win32":
        raise NotImplementedError("Scoped disk mutations are only supported on POSIX systems.")
    if sys.platform == "linux":
        return any(
            len(mount.parts) > len(root.parts)
            and _linux_is_within(mount, root)
            and (_linux_is_within(target, mount) or (recursive and _linux_is_within(mount, target)))
            for mount in _linux_mount_points()
        )

    for ancestor in (target, *target.parents):
        if ancestor == root:
            break
        if ancestor.is_mount():
            return True
    if recursive and target.is_dir():
        pending = [target]
        while pending:
            for child in pending.pop().iterdir():
                if child.is_symlink():
                    continue
                if child.is_mount():
                    return True
                if child.is_dir():
                    pending.append(child)
    return False


class _ScopedMutation:
    def __init__(self, mutate: Callable[[], None]) -> None:
        self._mutate = mutate
        self._claim = Lock()
        self._started = False
        self._cancelled = False

    def run(self) -> None:
        with self._claim:
            if self._cancelled:
                return
            self._started = True
        self._mutate()

    def cancel_if_queued(self) -> bool:
        with self._claim:
            if self._started:
                return False
            self._cancelled = True
            return True


async def _run_scoped_mutation(mutate: Callable[[], None]) -> None:
    operation = _ScopedMutation(mutate)
    execution = asyncio.get_running_loop().run_in_executor(None, operation.run)
    try:
        await asyncio.shield(execution)
    except asyncio.CancelledError:
        if operation.cancel_if_queued():
            execution.cancel()
            raise
        # A LockedKnowledgeStore must not release its lock before the worker finishes.
        while not execution.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.shield(execution)
        with contextlib.suppress(asyncio.CancelledError, Exception):
            execution.result()
        raise


class DiskKnowledgeStore:
    """Persistent KnowledgeStore backed by the local filesystem.

    Maps virtual paths directly to real files under a root directory.
    Directories are created on write. Supports macOS and Linux.
    Not supported on Windows (filenames may contain characters that
    are illegal on NTFS such as ``:``, ``?``, ``*``, ``<``, ``>``).

    Example::

        store = DiskKnowledgeStore("/tmp/my-agent")
        await store.write("/artifacts/report.md", "# Report")
        # Creates /tmp/my-agent/artifacts/report.md on disk
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self._root = Path(root)
        # Scoped mutations run in a worker. Serialize this instance's other
        # reads and mutations with that worker, including across path aliases.
        self._io_lock = asyncio.Lock()

    def _resolve(self, path: str) -> Path:
        """Map virtual path to real filesystem path."""
        normalized = _normalize(path).lstrip("/")
        resolved = (self._root / normalized).resolve() if normalized else self._root.resolve()
        if not resolved.is_relative_to(self._root.resolve()):
            raise ValueError(f"Path traversal blocked: {path}")
        return resolved

    def _scoped_target(self, path: str, scope: KnowledgeMutationScope, *, recursive: bool = False) -> Path:
        if any(segment in (".", "..") for segment in path.split("/")):
            raise PermissionError("Use a path without '.' or '..' segments.")
        target = self._resolve(scope.check_path(path, recursive=recursive))
        protected = self._resolve(scope.protected_path)
        if _is_within_protected_path(target, protected) or (recursive and _is_within_protected_path(protected, target)):
            raise PermissionError(scope._denial_message())
        if _crosses_mount(self._root.resolve(), target, recursive=recursive):
            raise PermissionError("Scoped knowledge mutations cannot cross mounts inside the store.")
        if not recursive and target.is_file() and target.stat().st_nlink > 1:
            raise PermissionError("Files with multiple hard links cannot be written through this tool.")
        return target

    async def read(self, path: str) -> str | None:
        async with self._io_lock:
            target = self._resolve(path)
            if not target.is_file():
                return None
            return target.read_bytes().decode("utf-8")

    async def write(self, path: str, content: str) -> None:
        async with self._io_lock:
            self._write_target(self._resolve(path), content)

    async def write_scoped(self, path: str, content: str, *, scope: KnowledgeMutationScope) -> None:
        """Write a file after validating the resolved target against the mutation scope."""
        async with self._io_lock:
            await _run_scoped_mutation(partial(self._write_scoped, path, content, scope))

    def _write_scoped(self, path: str, content: str, scope: KnowledgeMutationScope) -> None:
        self._write_target(self._scoped_target(path, scope), content)

    def _write_target(self, target: Path, content: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))

    async def list(self, path: str = "/") -> list[str]:
        async with self._io_lock:
            target = self._resolve(path)
            if not target.is_dir():
                return []
            return [entry.name + "/" if entry.is_dir() else entry.name for entry in sorted(target.iterdir())]

    def _prune_empty_parents(self, start: Path, root: Path) -> None:
        """Remove empty directories from ``start`` up to, but never including, ``root``."""
        current = start
        while current != root and current.is_relative_to(root):
            try:
                current.rmdir()
            except OSError:
                break
            current = current.parent

    async def delete(self, path: str) -> None:
        async with self._io_lock:
            self._delete_target(self._resolve(path))

    async def delete_scoped(self, path: str, *, scope: KnowledgeMutationScope) -> None:
        """Delete a resolved subtree after checking the scope and mount boundaries."""
        async with self._io_lock:
            await _run_scoped_mutation(partial(self._delete_scoped, path, scope))

    def _delete_scoped(self, path: str, scope: KnowledgeMutationScope) -> None:
        self._delete_target(self._scoped_target(path, scope, recursive=True))

    def _delete_target(self, target: Path) -> None:
        if target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
        else:
            return
        self._prune_empty_parents(target.parent, self._root.resolve())

    async def exists(self, path: str) -> bool:
        async with self._io_lock:
            return self._resolve(path).exists()

    async def append(self, path: str, content: str) -> int:
        async with self._io_lock:
            target = self._resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = content.encode("utf-8")
            with target.open("ab") as fh:
                offset = fh.tell()
                fh.write(payload)
            return offset

    async def read_range(self, path: str, start: int, end: int | None = None) -> str:
        _validate_read_range(start, end)
        async with self._io_lock:
            target = self._resolve(path)
            if not target.is_file():
                return ""
            with target.open("rb") as fh:
                fh.seek(start)
                if end is None:
                    data = fh.read()
                else:
                    span = max(0, end - start)
                    data = fh.read(span)
            return data.decode("utf-8", errors="strict")

    async def on_change(self, path: str, callback: ChangeCallback) -> ChangeSubscription:
        """Subscribe to filesystem change notifications under ``path``.

        Uses the ``watchdog`` library to dispatch platform-native events
        (inotify on Linux, FSEvents on macOS, ReadDirectoryChangesW on
        Windows). Falls back to :class:`PollingObserver` if the native
        backend cannot be initialized, and to :class:`NoopChangeSubscription`
        if ``watchdog`` is not installed at all. File paths are supported
        by watching the parent directory and filtering events to the file.
        """

        async with self._io_lock:
            virtual_path = _normalize(path)
            physical_target = self._resolve(virtual_path)
            if physical_target.is_dir():
                watch_root = physical_target
            else:
                physical_target.parent.mkdir(parents=True, exist_ok=True)
                watch_root = physical_target.parent

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return NoopChangeSubscription()

        handler = _DiskChangeHandler(
            root=self._root.resolve(),
            virtual_prefix=virtual_path,
            loop=loop,
            callback=callback,
        )

        observer: Any
        try:
            observer = Observer()
            observer.schedule(handler, str(watch_root), recursive=True)
            observer.start()
        except Exception:
            observer = PollingObserver()
            observer.schedule(handler, str(watch_root), recursive=True)
            observer.start()

        return _DiskChangeSubscription(observer)
