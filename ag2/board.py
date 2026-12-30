# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""In-process shared task board. The caller dispatches the returned agent name."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from threading import Lock
from typing import Literal, TypedDict, Unpack, get_args

__all__ = ("BoardChange", "BoardStatus", "BoardTask", "TaskBoard")

BoardStatus = Literal["todo", "doing", "blocked", "done"]


@dataclass(frozen=True, slots=True)
class BoardTask:
    id: str
    owner: str
    title: str
    status: BoardStatus = "todo"
    next: str | None = None
    watchers: tuple[str, ...] = ()
    due: datetime | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        for name in ("id", "owner", "title"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.status not in get_args(BoardStatus):
            raise ValueError(f"Invalid task status: {self.status!r}")
        if self.next is not None and (not isinstance(self.next, str) or not self.next.strip()):
            raise ValueError("next must be a non-empty string or None")
        if not isinstance(self.watchers, tuple) or any(
            not isinstance(watcher, str) or not watcher.strip() for watcher in self.watchers
        ):
            raise ValueError("watchers must be a tuple of non-empty strings")
        if self.due is not None and not isinstance(self.due, datetime):
            raise ValueError("due must be a datetime or None")
        if self.note is not None and not isinstance(self.note, str):
            raise ValueError("note must be a string or None")


@dataclass(frozen=True, slots=True)
class BoardChange:
    """One successful write and the board snapshot immediately before it."""

    previous: tuple[BoardTask, ...]
    task: BoardTask


class _TaskUpdate(TypedDict, total=False):
    next: str | None
    note: str | None


class TaskBoard:
    """Share tasks within one process. Reads return immutable snapshots."""

    def __init__(self, *, history_limit: int = 20) -> None:
        if history_limit < 1:
            raise ValueError("history_limit must be positive")
        self._lock = Lock()
        self._tasks: dict[str, BoardTask] = {}
        self._history: deque[BoardChange] = deque(maxlen=history_limit)

    def add(
        self,
        task_id: str,
        *,
        owner: str,
        title: str,
        status: BoardStatus = "todo",
        next: str | None = None,
        watchers: Iterable[str] = (),
        due: datetime | None = None,
        note: str | None = None,
    ) -> BoardTask:
        if isinstance(watchers, str):
            raise ValueError("watchers must be a collection of agent names")
        watcher_names = tuple(watchers)
        with self._lock:
            task = BoardTask(task_id, owner, title, status, next, watcher_names, due, note)
            if task_id in self._tasks:
                raise ValueError(f"Task already exists: {task_id!r}")
            self._write(task)
            return task

    def set(self, task_id: str, *, status: BoardStatus, **changes: Unpack[_TaskUpdate]) -> str | None:
        """Update the task and return next only when the status changes."""
        with self._lock:
            previous = self._tasks[task_id]
            unknown = changes.keys() - _TaskUpdate.__annotations__.keys()
            if unknown:
                raise TypeError(f"Unsupported task updates: {sorted(unknown)}")
            updated = replace(previous, status=status, **changes)
            if updated == previous:
                return None
            self._write(updated)
            return updated.next if updated.status != previous.status else None

    def get(self, task_id: str) -> BoardTask:
        with self._lock:
            return self._tasks[task_id]

    def inbox(self, agent: str) -> tuple[BoardTask, ...]:
        return self.scope(agent, ())

    def scope(self, lead: str, members: Iterable[str]) -> tuple[BoardTask, ...]:
        if isinstance(members, str):
            raise ValueError("members must be a collection of agent names")
        group = {lead, *members}
        with self._lock:
            return tuple(
                task
                for task in self._tasks.values()
                if task.status != "done" and (task.owner in group or task.next in group)
            )

    def history(self) -> tuple[BoardChange, ...]:
        with self._lock:
            return tuple(self._history)

    def _write(self, task: BoardTask) -> None:
        self._history.append(BoardChange(previous=tuple(self._tasks.values()), task=task))
        self._tasks[task.id] = task
