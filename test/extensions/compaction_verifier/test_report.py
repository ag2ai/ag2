# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from fractions import Fraction
from typing import Literal

import pytest
from dirty_equals import IsPartialDict

from ag2.extensions.compaction_verifier import (
    Action,
    BoundaryResult,
    ContextSize,
    Rollout,
    StrategyReport,
    VerificationReport,
    call_signature,
    exact_permutation_test,
    score_boundary,
)

HORIZON = 2
Arm = Literal["pre", "post"]


def ran(arm: Arm, sample: int) -> Rollout:
    actions = tuple(
        Action(
            call_id=f"{arm}{sample}{i}",
            name="f",
            arguments=f'{{"i": {i}}}',
            signature=call_signature("f", f'{{"i": {i}}}'),
            blocked=False,
        )
        for i in range(HORIZON)
    )
    return Rollout(arm=arm, sample=sample, actions=actions, ending="budget")


def failed(arm: Arm, sample: int, error: str = "BadRequestError: orphaned tool result") -> Rollout:
    return Rollout(arm=arm, sample=sample, actions=(), ending="error", error=error)


def wasted_once(arm: Arm, sample: int) -> Rollout:
    """A rollout whose single action was blocked: one wasted action."""
    action = Action(
        call_id=f"{arm}{sample}x", name="f", arguments="{}", signature=call_signature("f", "{}"), blocked=True
    )
    return Rollout(arm=arm, sample=sample, actions=(action,), ending="answer")


def arm(name: Arm, size: int, wasted: int) -> list[Rollout]:
    """``size`` scorable rollouts of which ``wasted`` waste one action each."""
    return [wasted_once(name, i) if i < wasted else ran(name, i) for i in range(size)]


def boundary(
    cut: int, pre: list[Rollout], post: list[Rollout], *, trajectory: int = 0, post_tokens: int = 100
) -> BoundaryResult:
    scorable_pre = [r.actions for r in pre if r.ending != "error"]
    scorable_post = [r.actions for r in post if r.ending != "error"]
    deltas = (
        score_boundary(scorable_pre, scorable_post, frozenset(), range(1, HORIZON + 1))
        if scorable_pre and scorable_post
        else ()
    )
    return BoundaryResult(
        trajectory=trajectory,
        cut=cut,
        strategy="s",
        deltas=deltas,
        pre_size=ContextSize(events=20, tokens=400),
        post_size=ContextSize(events=5, tokens=post_tokens),
        pre=tuple(pre),
        post=tuple(post),
        compaction_tokens=0,
        unchanged=False,
    )


def report(strategies: dict[str, list[BoundaryResult]], pre_failed: int = 0, pre_total: int = 0) -> VerificationReport:
    return VerificationReport(
        horizon=HORIZON,
        samples=3,
        strategies={name: StrategyReport.build(name, rs, HORIZON) for name, rs in strategies.items()},
        failed_pre_rollouts=pre_failed,
        pre_rollouts=pre_total,
    )


class TestStrategyReport:
    def test_counts_unscored_boundaries_and_both_arms(self) -> None:
        results = [
            boundary(10, [ran("pre", 0), ran("pre", 1)], [ran("post", 0), failed("post", 1)]),
            boundary(20, [ran("pre", 0), failed("pre", 1)], [failed("post", 0), failed("post", 1)]),
        ]

        s = StrategyReport.build("s", results, HORIZON)

        assert (s.post_rollouts, s.failed_rollouts) == (4, 3)
        assert (s.pre_rollouts, s.failed_pre_rollouts) == (4, 1)
        assert s.unscored_boundaries == 1
        assert s.post_errors == (("BadRequestError: orphaned tool result", 3),)

    @pytest.mark.parametrize(
        ("pre", "post", "expected"),
        [
            ([ran("pre", 0), ran("pre", 1)], [ran("post", 0), failed("post", 1)], "post"),
            (
                [ran("pre", 0), failed("pre", 1, "ContextWindowExceeded: too long")],
                [ran("post", 0), ran("post", 1)],
                "pre",
            ),
            ([ran("pre", 0), failed("pre", 1)], [ran("post", 0), failed("post", 1)], None),
            ([ran("pre", 0), failed("pre", 1)], [ran("post", 0), ran("post", 1), failed("post", 2)], "pre"),
        ],
    )
    def test_asymmetry_compares_failure_rates_not_counts(
        self, pre: list[Rollout], post: list[Rollout], expected: Arm | None
    ) -> None:
        s = StrategyReport.build("s", [boundary(10, pre, post)], HORIZON)

        assert s.failure_asymmetry == expected

    def test_errors_are_counted_most_common_first(self) -> None:
        post = [failed("post", 0, "A: x"), failed("post", 1, "B: y"), failed("post", 2, "B: y"), ran("post", 3)]

        s = StrategyReport.build("s", [boundary(10, [ran("pre", 0)], post)], HORIZON)

        assert s.post_errors == (("B: y", 2), ("A: x", 1))

    def test_a_recorded_horizon_is_found_and_an_unknown_one_raises(self) -> None:
        result = boundary(10, [ran("pre", 0)], [ran("post", 0)])
        s = StrategyReport.build("s", [result], HORIZON)

        assert result.at(HORIZON) == result.deltas[-1]
        assert s.at(HORIZON) == s.horizons[-1]
        assert result.at(HORIZON).horizon == s.at(HORIZON).horizon == HORIZON
        with pytest.raises(KeyError):
            result.at(HORIZON + 1)
        with pytest.raises(KeyError):
            s.at(0)


class TestPermutationP:
    def test_unequal_arms_past_the_old_denominator_cap_are_tested(self) -> None:
        # samples=101 and samples=1001, each with one failed PRE rollout; the second delta's
        # denominator (1000 * 1001) is past what a float can be recovered from, so only exact counts work
        results = [
            boundary(10, [*arm("pre", 100, 1), failed("pre", 100)], arm("post", 101, 1)),
            boundary(20, [*arm("pre", 1000, 1), failed("pre", 1000)], arm("post", 1001, 3)),
        ]

        s = StrategyReport.build("s", results, HORIZON)

        expected = exact_permutation_test([Fraction(1, 101) - Fraction(1, 100), Fraction(3, 1001) - Fraction(1, 1000)])
        assert s.permutation_p == expected
        assert s.permutation_error is None

    def test_a_p_value_too_large_to_compute_keeps_the_report(self) -> None:
        # 25 boundaries whose arms kept different numbers of rollouts: no exact grid fits
        results = [
            boundary(c, arm("pre", a, 1), arm("post", b, 2))
            for c, (a, b) in enumerate(zip(range(70, 95), range(75, 100), strict=True))
        ]

        r = report({"tail": results})
        s = r.strategies["tail"]
        lines = r.summary().splitlines()

        assert s.permutation_p is None
        assert s.permutation_error is not None and "25 non-zero differences" in s.permutation_error
        assert s.at(HORIZON).boundaries == 25
        assert next(line for line in lines if line.startswith("tail ")).endswith("   n/a")
        assert any(line.startswith("tail: p not computed, the exact test is too large (25 non-zero") for line in lines)
        assert json.loads(json.dumps(r.to_dict())) == IsPartialDict({
            "strategies": {"tail": IsPartialDict({"permutation_p": None, "permutation_error": s.permutation_error})}
        })


class TestSummary:
    def test_shows_failed_counts_unscored_boundaries_and_pre_failures(self) -> None:
        results = [
            boundary(10, [ran("pre", 0), ran("pre", 1)], [ran("post", 0), failed("post", 1)]),
            boundary(20, [ran("pre", 0), ran("pre", 1)], [failed("post", 0), failed("post", 1)]),
        ]

        lines = report({"tail": results}, pre_failed=0, pre_total=4).summary().splitlines()

        assert lines[1] == "PRE rollouts failed: 0 of 4 (shared by every strategy)"
        row = next(line for line in lines if line.startswith("tail "))
        assert " 1/2 " in row  # boundaries scored / tested
        assert "3/4!" in row  # POST failed / total, flagged
        assert (
            "! tail: failed more often after compaction (POST 3/4 vs PRE 0/4). Failed rollouts are not scored, "
            "so the delta covers only the POST samples that ran and may understate the harm."
        ) in lines
        assert "tail: most common POST error (3x): BadRequestError: orphaned tool result" in lines

    def test_a_strategy_with_every_post_rollout_failed_says_why(self) -> None:
        results = [boundary(10, [ran("pre", 0)], [failed("post", 0), failed("post", 1)])]

        text = report({"tail": results}, pre_total=1).summary()

        assert "no scorable boundaries: 2 of 2 POST and 0 of 1 PRE rollouts failed" in text
        assert "! tail: failed more often after compaction (POST 2/2 vs PRE 0/1). No boundary could be scored." in text
        assert "most common POST error (2x)" in text

    def test_failing_more_without_compaction_is_noted(self) -> None:
        too_long = "ContextWindowExceeded: too long"
        scored = [boundary(10, [ran("pre", 0), failed("pre", 1, too_long)], [ran("post", 0), ran("post", 1)])]
        unscored = [boundary(10, [failed("pre", 0, too_long)], [ran("post", 0)])]

        scored_lines = report({"tail": scored}, pre_failed=1, pre_total=2).summary().splitlines()
        unscored_text = report({"tail": unscored}, pre_failed=1, pre_total=1).summary()

        assert "0/2!" in next(line for line in scored_lines if line.startswith("tail "))
        assert (
            "! tail: failed more often without compaction (PRE 1/2 vs POST 0/2). Failed rollouts are not scored, "
            "so the delta covers only the PRE samples that ran and may understate what compaction saves."
        ) in scored_lines
        assert (
            "! tail: failed more often without compaction (PRE 1/1 vs POST 0/1). No boundary could be scored."
        ) in unscored_text

    def test_a_strategy_with_no_boundary_says_so(self) -> None:
        row = next(line for line in report({"tail": []}).summary().splitlines() if line.startswith("tail "))

        assert row.endswith("0  no boundaries tested")

    def test_a_clean_run_has_no_failure_notes(self) -> None:
        results = [boundary(10, [ran("pre", 0)], [ran("post", 0)])]

        lines = report({"control": results}, pre_total=1).summary().splitlines()

        row = next(line for line in lines if line.startswith("control "))
        assert "0/1" in row and "!" not in row
        assert not any(line.startswith(("!", "control:")) for line in lines)

    def test_pre_errors_are_reported_once(self) -> None:
        r = VerificationReport(
            horizon=HORIZON,
            samples=1,
            strategies={},
            failed_pre_rollouts=2,
            pre_rollouts=3,
            pre_errors=(("TimeoutError: slow", 2),),
        )

        assert "PRE: most common error (2x): TimeoutError: slow" in r.summary()

    def test_long_error_messages_are_normalized_and_clipped(self) -> None:
        error = "Failure:\n " + "x" * 200
        result = boundary(10, [ran("pre", 0)], [failed("post", 0, error)])

        lines = report({"tail": [result]}, pre_total=1).summary().splitlines()

        assert "tail: most common POST error (1x): Failure: " + "x" * 150 + "…" in lines

    def test_failed_compactions_are_counted_excluded_from_kept_and_flagged(self) -> None:
        ok = boundary(10, [ran("pre", 0)], [ran("post", 0)])
        broken = BoundaryResult(
            trajectory=0,
            cut=20,
            strategy="s",
            deltas=(),
            pre_size=ContextSize(events=20, tokens=400),
            post_size=None,
            pre=(ran("pre", 0),),
            post=(),
            compaction_tokens=0,
            unchanged=False,
            compaction_error="RateLimitError: 429",
        )

        s = StrategyReport.build("s", [ok, broken], HORIZON)

        assert (s.failed_compactions, s.unscored_boundaries) == (1, 1)
        assert s.compaction_errors == (("RateLimitError: 429", 1),)
        assert s.median_token_ratio == 0.25  # from the boundary that compacted only
        lines = report({"s": [ok, broken]}, pre_total=2).summary().splitlines()
        row = next(line for line in lines if line.startswith("s "))
        assert " 1/2 " in row and "0/1!" in row
        assert (
            "! s: compaction failed at 1 of 2 boundaries; no POST rollout ran there and those boundaries are not scored."
            in lines
        )
        assert "s: most common compaction error (1x): RateLimitError: 429" in lines
        expected = IsPartialDict({
            "failed_compactions": 1,
            "compaction_errors": [["RateLimitError: 429", 1]],
            "boundaries": [
                IsPartialDict({"cut": 10, "compaction_error": None}),
                IsPartialDict({"cut": 20, "post_size": None, "post": [], "compaction_error": "RateLimitError: 429"}),
            ],
        })
        assert report({"s": [ok, broken]}, pre_total=2).to_dict() == IsPartialDict({"strategies": {"s": expected}})


class TestSampleNote:
    def test_several_boundaries_per_recording_are_flagged(self) -> None:
        results = [
            boundary(cut, [ran("pre", 0)], [ran("post", 0)], trajectory=t) for cut, t in ((10, 0), (20, 0), (30, 1))
        ]

        r = report({"a": results, "b": results}, pre_total=3)

        assert (r.boundaries, r.recordings) == (3, 2)
        assert (
            "3 boundaries from 2 recordings; intervals and p treat boundaries as independent, but boundaries "
            "from one recording are correlated, so both are optimistic"
        ) in r.summary().splitlines()
        assert r.to_dict() == IsPartialDict({"boundaries": 3, "recordings": 2})

    def test_one_boundary_per_recording_needs_no_caveat(self) -> None:
        results = [boundary(10, [ran("pre", 0)], [ran("post", 0)], trajectory=t) for t in range(2)]

        lines = report({"a": results}, pre_total=2).summary().splitlines()

        assert "2 boundaries from 2 recordings" in lines
        assert not any("optimistic" in line for line in lines)

    def test_singular_wording(self) -> None:
        lines = report({"a": [boundary(10, [ran("pre", 0)], [ran("post", 0)])]}, pre_total=1).summary().splitlines()

        assert "1 boundary from 1 recording" in lines


class TestGrownContext:
    def test_a_strategy_that_lengthens_the_context_gets_a_note(self) -> None:
        results = [
            boundary(10, [ran("pre", 0)], [ran("post", 0)], post_tokens=600),
            boundary(20, [ran("pre", 0)], [ran("post", 0)], post_tokens=520),
            boundary(30, [ran("pre", 0)], [ran("post", 0)], post_tokens=100),
        ]

        s = StrategyReport.build("s", results, HORIZON)
        lines = report({"summarize": results}, pre_total=3).summary().splitlines()

        assert s.grown_boundaries == 2
        assert s.median_token_ratio == 1.3
        assert (
            "summarize: the compacted context was longer than the history it replaced at 2 of 3 boundaries "
            "(median kept 130%)"
        ) in lines
        assert report({"summarize": results}, pre_total=3).to_dict() == IsPartialDict({
            "strategies": {"summarize": IsPartialDict({"grown_boundaries": 2})}
        })

    def test_no_note_when_every_context_shrank(self) -> None:
        results = [boundary(10, [ran("pre", 0)], [ran("post", 0)])]

        lines = report({"tail": results}, pre_total=1).summary().splitlines()

        assert StrategyReport.build("tail", results, HORIZON).grown_boundaries == 0
        assert not any("longer than the history" in line for line in lines)

    def test_failed_compactions_are_not_counted(self) -> None:
        grown = boundary(10, [ran("pre", 0)], [ran("post", 0)], post_tokens=600)
        broken = BoundaryResult(
            trajectory=0,
            cut=20,
            strategy="s",
            deltas=(),
            pre_size=ContextSize(events=20, tokens=400),
            post_size=None,
            pre=(ran("pre", 0),),
            post=(),
            compaction_tokens=0,
            unchanged=False,
            compaction_error="RuntimeError: down",
        )

        lines = report({"s": [grown, broken]}, pre_total=2).summary().splitlines()

        assert (
            "s: the compacted context was longer than the history it replaced at 1 of 1 boundaries (median kept 150%)"
            in lines
        )


def test_failure_fields_are_serialized() -> None:
    results = [boundary(10, [ran("pre", 0)], [ran("post", 0), failed("post", 1)])]

    data = report({"tail": results}, pre_total=1).to_dict()

    assert json.loads(json.dumps(data)) == IsPartialDict({
        "pre_rollouts": 1,
        "strategies": {
            "tail": IsPartialDict({
                "post_rollouts": 2,
                "failed_rollouts": 1,
                "unscored_boundaries": 0,
                "failure_asymmetry": "post",
                "post_errors": [["BadRequestError: orphaned tool result", 1]],
            })
        },
    })
