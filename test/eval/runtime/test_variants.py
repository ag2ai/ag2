# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for run_variants — instance-based variant comparison + leaderboard."""

import pytest

pytest.importorskip("opentelemetry.sdk")

from ag2 import Agent
from ag2.eval import Suite, Variants, run_variants, scorer
from ag2.eval.scorers import final_answer_matches
from ag2.testing import TestConfig


def _build(*, config=None) -> Agent:
    return Agent("variant-agent", config=config)


@scorer
def got_reply(outputs) -> bool:
    return bool(outputs.get("body"))


@pytest.mark.asyncio()
async def test_runs_each_variant_and_ranks(tmp_path) -> None:
    variants = Variants(
        {
            "right": _build(config=TestConfig("The capital is Tokyo.")),
            "wrong": _build(config=TestConfig("The capital is Paris.")),
        },
        axis="config",
    )

    board = await run_variants(
        Suite.from_list([
            {"task_id": "t1", "inputs": {"input": "Capital of Japan?"}, "reference_outputs": {"answer": "Tokyo"}}
        ]),
        variants=variants,
        scorers=[final_answer_matches(field="answer", matcher="contains")],
        store_dir=tmp_path,
        repeats=2,
        label="caps-eval",
    )

    assert board.axis == "config"
    assert set(board.results) == {"right", "wrong"}
    for run in board.results.values():
        assert len(run.tasks) == 2
        assert run.label == "caps-eval"

    lb = board.leaderboard("final_answer_matches")
    assert [(row.variant, row.score) for row in lb] == [("right", 1.0), ("wrong", 0.0)]
    assert board.best("final_answer_matches") == "right"
    assert "ranked by final_answer_matches" in board.summary("final_answer_matches")


@pytest.mark.asyncio()
async def test_variants_are_agent_instances(tmp_path) -> None:
    variants = Variants({
        "a": Agent("a", config=TestConfig("hi from a")),
        "b": Agent("b", config=TestConfig("hi from b")),
    })

    board = await run_variants(
        Suite.from_list([{"task_id": "t1", "inputs": {"input": "say hi"}}]),
        variants=variants,
        scorers=[got_reply],
        store_dir=tmp_path,
    )

    assert board.axis == "variant"  # default axis label
    assert {name: run.pass_rate("got_reply") for name, run in board.results.items()} == {"a": 1.0, "b": 1.0}


@pytest.mark.asyncio()
async def test_errored_variant_does_not_abort_the_sweep(tmp_path) -> None:
    """A variant whose agent errors is recorded (ranked last), not fatal to the others."""
    # The "broken" agent has no config, so its ``ask`` raises — captured on the trace.
    variants = Variants({"ok": Agent("ok", config=TestConfig("hi")), "broken": Agent("broken")})

    board = await run_variants(
        Suite.from_list([{"task_id": "t1", "inputs": {"input": "hi"}}]),
        variants=variants,
        scorers=[got_reply],
        store_dir=tmp_path,
    )

    assert board.best("got_reply") == "ok"
    assert {name: run.aggregates.errors for name, run in board.results.items()} == {"ok": 0, "broken": 1}


@pytest.mark.asyncio()
async def test_tie_shares_a_rank_and_has_no_unique_best(tmp_path) -> None:
    """Variants tied on the top score share rank 1, and ``best()`` returns None."""
    variants = Variants(
        {
            "a": _build(config=TestConfig("Tokyo")),
            "b": _build(config=TestConfig("Tokyo")),
        },
        axis="config",
    )

    board = await run_variants(
        Suite.from_list([{"task_id": "t1", "inputs": {"input": "capital?"}, "reference_outputs": {"answer": "Tokyo"}}]),
        variants=variants,
        scorers=[final_answer_matches(field="answer", matcher="contains")],
        store_dir=tmp_path,
    )

    assert {row.rank for row in board.leaderboard("final_answer_matches")} == {1}  # both rank 1
    assert board.best("final_answer_matches") is None  # no unique winner


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    ("replies", "expected", "best"),
    [
        ({"a": "ungraded", "b": "-1"}, [("b", -1.0, 1, 1), ("a", 0.0, 0, 2)], "b"),
        ({"a": "ungraded", "b": "0"}, [("b", 0.0, 1, 1), ("a", 0.0, 0, 2)], "b"),
        (
            {"a": "ungraded", "b": "-1", "c": "-1"},
            [("b", -1.0, 1, 1), ("c", -1.0, 1, 1), ("a", 0.0, 0, 3)],
            None,
        ),
        ({"a": "ungraded"}, [("a", 0.0, 0, 1)], None),
        ({"a": "ungraded", "b": "ungraded"}, [("a", 0.0, 0, 1), ("b", 0.0, 0, 1)], None),
    ],
)
async def test_ungraded_numeric_variants_rank_last_and_never_win(
    tmp_path, replies: dict[str, str], expected: list[tuple[str, float, int, int]], best: str | None
) -> None:
    @scorer
    def reward(outputs) -> float:
        if outputs["body"] == "ungraded":
            raise ValueError("no grade available")
        return float(outputs["body"])

    board = await run_variants(
        "hi",
        variants=Variants({name: _build(config=TestConfig(reply)) for name, reply in replies.items()}),
        scorers=[reward],
        store_dir=tmp_path,
    )

    assert [(row.variant, row.score, row.n, row.rank) for row in board.leaderboard("reward")] == expected
    assert board.best("reward") == best

    summary = board.summary("reward")
    for name, score, n, rank in expected:
        value = f"{score:.3f}" if n else "n/a"
        assert f"{rank}. {name}  {value}  (n={n})" in summary


@pytest.mark.asyncio()
async def test_ungraded_boolean_variant_shows_na_in_summary(tmp_path) -> None:
    @scorer
    def passed(outputs) -> bool:
        if outputs["body"] == "ungraded":
            raise ValueError("no grade available")
        return True

    board = await run_variants(
        "hi",
        variants=Variants({"a": _build(config=TestConfig("ok")), "b": _build(config=TestConfig("ungraded"))}),
        scorers=[passed],
        store_dir=tmp_path,
    )

    assert board.best("passed") == "a"
    summary = board.summary("passed")
    assert "1. a  100.0%  (n=1)" in summary
    assert "2. b  n/a  (n=0)" in summary
