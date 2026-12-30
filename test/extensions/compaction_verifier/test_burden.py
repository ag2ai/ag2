# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import pytest

from ag2.extensions.compaction_verifier import (
    Action,
    ArmBurden,
    BoundaryDelta,
    Burden,
    SignatureKey,
    arm_burden,
    burden,
    call_signature,
    history_signatures,
    score_boundary,
)


def act(name: str, args: str = "{}", *, blocked: bool = False) -> Action:
    return Action(f"{name}{args}", name, args, call_signature(name, args), blocked)


class TestBurden:
    @pytest.mark.parametrize(
        ("history", "rollout", "expected"),
        [
            pytest.param(
                [act("login", '{"u": "a"}')],
                [act("login", '{"u":"a"}'), act("fetch", '{"i": 1}')],
                Burden(0, 1, 1, 2, True),
                id="refetch-from-history",
            ),
            pytest.param([], [act("f", '{"i": 1}')] * 3, Burden(0, 2, 2, 3, True), id="loop"),
            pytest.param([act("f")], [act("f", blocked=True)], Burden(1, 1, 1, 1, True), id="wasted-once"),
            pytest.param([], [act("f", blocked=True), act("f")], Burden(1, 1, 2, 2, True), id="blocked-in-rollout"),
            pytest.param([act("f", blocked=True)], [act("f")], Burden(0, 1, 1, 1, True), id="blocked-in-history"),
            pytest.param([], [], Burden(0, 0, 0, 0, True), id="immediate-stop"),
        ],
    )
    def test_wasted_actions(self, history: list[Action], rollout: list[Action], expected: Burden) -> None:
        assert burden(rollout, history_signatures(history), 5) == expected

    @pytest.mark.parametrize(
        ("horizon", "expected"),
        [(1, Burden(0, 0, 0, 1, False)), (2, Burden(1, 0, 1, 2, False)), (5, Burden(2, 1, 2, 3, True))],
    )
    def test_only_the_first_horizon_actions_count(self, horizon: int, expected: Burden) -> None:
        rollout = [act("f", '{"i": 1}'), act("g", blocked=True), act("g", blocked=True)]

        assert burden(rollout, frozenset(), horizon) == expected

    @pytest.mark.parametrize(("key", "refetch"), [("tool", 1), ("call", 0)])
    def test_only_the_tool_key_ignores_arguments(self, key: SignatureKey, refetch: int) -> None:
        history = history_signatures([act("page", '{"n": 1}')], key)

        assert burden([act("page", '{"n": 2}')], history, 5, key=key) == Burden(0, refetch, refetch, 1, True)


class TestScoreBoundary:
    def test_delta_is_post_minus_pre_mean(self) -> None:
        history = history_signatures([act("login")])
        pre = [[act("fetch", '{"i": 1}')], [act("fetch", '{"i": 1}')]]
        post = [[act("login")], [act("fetch", '{"i": 1}', blocked=True)]]

        (d,) = score_boundary(pre, post, history, [1])

        assert d == BoundaryDelta(1, ArmBurden(0, 0, 0, 1, 0, 2), ArmBurden(0.5, 0.5, 1, 1, 0, 2))
        assert (d.blocked, d.refetch, d.wasted, d.stopped, d.harm) == (0.5, 0.5, 1, 0, 1)

    def test_harm_clips_each_channel_so_one_cannot_cancel_the_other(self) -> None:
        history = history_signatures([act("login")])
        pre = [[act("fetch", blocked=True)]]
        post = [[act("login")]]

        (d,) = score_boundary(pre, post, history, [1])

        assert (d.blocked, d.refetch, d.wasted, d.harm) == (-1, 1, 0, 1)

    def test_stopping_early_is_its_own_channel(self) -> None:
        pre = [[act("f", '{"i": 1}'), act("f", '{"i": 2}')]] * 2
        post = [[act("f", '{"i": 1}')], []]

        (d,) = score_boundary(pre, post, frozenset(), [2])

        assert d == BoundaryDelta(2, ArmBurden(0, 0, 0, 2, 0, 2), ArmBurden(0, 0, 0, 0.5, 1, 2))
        assert (d.wasted, d.stopped) == (0, 1)

    def test_exact_wasted_uses_each_arms_own_sample_size(self) -> None:
        blocked = [act("f", blocked=True)]

        (d,) = score_boundary([blocked, []], [blocked, [], []], frozenset(), [1])

        assert d.exact_wasted == Fraction(-1, 6)

    def test_one_delta_per_horizon(self) -> None:
        deltas = score_boundary([[act("a")]], [[act("a")]], frozenset(), range(1, 4))
        ran = ArmBurden(0, 0, 0, 1, 0, 1)
        stopped = ArmBurden(0, 0, 0, 1, 1, 1)

        assert deltas == (
            BoundaryDelta(1, ran, ran),
            BoundaryDelta(2, stopped, stopped),
            BoundaryDelta(3, stopped, stopped),
        )

    def test_an_empty_arm_cannot_be_scored(self) -> None:
        with pytest.raises(ValueError, match="at least one rollout"):
            arm_burden([], frozenset(), 1)
