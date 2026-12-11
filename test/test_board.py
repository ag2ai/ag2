# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from ag2.board import BoardChange, TaskBoard


def test_completion_wakes_only_next_and_open_tasks_appear_in_scope() -> None:
    board = TaskBoard()
    research = board.add("r", owner="researcher", title="Find facts", watchers=["reviewer"])
    draft = board.add("d", owner="editor", title="Write", next="writer")
    unrelated = board.add("u", owner="other", title="Unrelated")

    assert board.scope("editor", ["researcher"]) == (research, draft)
    assert board.inbox("writer") == (draft,)
    assert board.inbox("reviewer") == ()
    assert board.set("r", status="done", next="writer") == "writer"
    assert board.set("r", status="done", next="writer") is None
    assert board.inbox("writer") == (draft,)
    assert board.inbox("researcher") == ()
    assert board.history()[-1] == BoardChange(
        previous=(research, draft, unrelated),
        task=replace(research, status="done", next="writer"),
    )


def test_failed_and_repeated_writes_leave_bounded_history_intact() -> None:
    board = TaskBoard(history_limit=2)
    original = board.add("r", owner="researcher", title="Find facts", next="researcher")

    with pytest.raises(ValueError, match="already exists"):
        board.add("r", owner="other", title="Duplicate")
    with pytest.raises(ValueError, match="Invalid task status"):
        board.set("r", status="in progress")
    with pytest.raises(ValueError, match="next"):
        board.set("r", status="doing", next=" ")
    assert board.history() == (BoardChange(previous=(), task=original),)

    assert board.set("r", status="doing") == "researcher"
    assert board.set("r", status="doing", note="New note") is None
    assert board.set("r", status="blocked", next=None) is None
    doing = replace(original, status="doing")
    noted = replace(doing, note="New note")
    assert board.history() == (
        BoardChange(previous=(doing,), task=noted),
        BoardChange(previous=(noted,), task=replace(noted, status="blocked", next=None)),
    )


def test_competing_identical_transitions_wake_once() -> None:
    board = TaskBoard()
    board.add("r", owner="researcher", title="Find facts", next="writer")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(board.set, "r", status="done")
        second = pool.submit(board.set, "r", status="done")
        assert {first.result(), second.result()} == {"writer", None}
    assert len(board.history()) == 2


def test_four_agent_handoffs_match_the_broadcast_pipeline() -> None:
    stages = ("researcher", "writer", "reviewer", "integrator")
    outcomes = []
    for targeted in (False, True):
        board = TaskBoard() if targeted else None
        target = stages[0]
        if board is not None:
            board.add("notice", owner=target, title="Write a notice", next=target, watchers=["reviewer"])

        invocations = []
        handoff = ()
        for index, stage in enumerate(stages):
            assert target == stage
            if board is not None:
                board.set("notice", status="doing", next=None)
            recipients = (target,) if targeted or index == 0 else stages
            for recipient in recipients:
                invocations.append(recipient)
                if recipient == target:
                    handoff += (recipient,)
            following = stages[index + 1] if index + 1 < len(stages) else None
            if board is not None:
                target = board.set("notice", status="todo" if following else "done", next=following)
            else:
                target = following

        assert target is None
        if board is not None:
            assert board.get("notice").status == "done"
        outcomes.append((len(invocations), handoff))

    assert outcomes == [(13, stages), (4, stages)]
