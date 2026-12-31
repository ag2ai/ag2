# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for run_variants — instance-based variant comparison + leaderboard."""

import pytest

pytest.importorskip("opentelemetry.sdk")

from ag2 import Agent
from ag2.eval import Suite, Variants, load_run, run_variants, scorer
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


@scorer
def variant_name(outputs: dict[str, str]) -> str:
    return outputs["body"]


@pytest.mark.asyncio()
async def test_variant_names_keep_distinct_saved_runs(tmp_path) -> None:
    names = ["local/a", "local:a", "LOCAL_A", "local_a-2", "baseline"]
    variants = Variants({name: _build(config=TestConfig(name)) for name in names})
    suite = Suite.from_list([{"inputs": {"input": "identify yourself"}}])

    board = await run_variants(suite, variants=variants, run_id="sweep", store_dir=tmp_path, scorers=[variant_name])

    assert len({run.run_id.lower() for run in board.results.values()}) == len(names)
    assert board.results["baseline"].run_id == "sweep-baseline"
    assert board.results["local_a-2"].run_id == "sweep-local_a-2"
    assert len(list(tmp_path.glob("*.json"))) == len(names)
    for name, run in board.results.items():
        saved = load_run(tmp_path / f"{run.run_id}.json")
        assert saved.run_id == run.run_id
        assert saved.tasks[0].feedback[0].value == name
