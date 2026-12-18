# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from ag2.extensions.safari import Conversation, Event, localize


def test_temporal_readout_distinguishes_introduction_from_later_propagation() -> None:
    conversation = Conversation.sequential(
        "Add 12, 18 and 20",
        [
            Event("Planner", "Add the values"),
            Event("Calculator", "50"),
            Event("Analyst", "12+18+20=60"),
            Event("Writer", "Final answer: 60"),
        ],
    )
    result = localize(conversation, [1, 1, 3, 3], [0, 0, 4, 5])
    assert result.agent == "Analyst"
    assert result.step == result.owner_seed == 2
    assert result.alpha == pytest.approx(1 / math.sqrt(5.1875))
    assert result.event_scores[3] > result.event_scores[2]
    assert result.groups[2].affinity > result.groups[3].affinity


def test_final_event_is_reselected_within_the_chosen_owner() -> None:
    conversation = Conversation.sequential("task", [Event("A", "x"), Event("B", "y"), Event("A", "z")])
    result = localize(conversation, [3, 3.2, 1], [0, 0, 30])
    assert (result.owner_seed, result.agent, result.step) == (0, "A", 2)


def test_parallel_group_uses_each_predecessor_group_once() -> None:
    conversation = Conversation("task", (Event("A", "x"), Event("B", "y"), Event("C", "z")), ((), (), (0, 1)))
    result = localize(conversation, [1, 4, 1], [0, 0, 0])
    first, second = result.groups
    assert first.events == (0, 1)
    assert first.anomaly == pytest.approx(math.exp(4) / (math.exp(4) + math.exp(1)))
    assert second.affinity == pytest.approx(second.anomaly * (1 - first.anomaly))
    assert (result.agent, result.step) == ("B", 1)


@pytest.mark.parametrize(
    ("surprise", "evidence", "alpha"),
    [
        ([0, 2], [0, 4], 0.5),
        ([0, 4], [0, 2], 1),
        ([1, 1], [0, 2], 1),
        ([0, 2], [1, 1], 1),
    ],
)
def test_scale_bound_never_amplifies_d(surprise: list[float], evidence: list[float], alpha: float) -> None:
    conversation = Conversation.sequential("task", [Event("A", "x"), Event("B", "y")])
    assert localize(conversation, surprise, evidence).alpha == alpha


def test_extreme_scores_and_single_event_remain_defined() -> None:
    single = Conversation.sequential("task", [Event("A", "x")])
    assert localize(single, [1000], [-1000]).step == 0
    pair = Conversation.sequential("task", [Event("A", "x"), Event("B", "y")])
    result = localize(pair, [1000, -1000], [0, 0])
    assert result.step == 0
    assert all(math.isfinite(group.affinity) for group in result.groups)


@pytest.mark.parametrize("evidence", [[1], [0, math.nan], [0, math.inf]])
def test_incomplete_or_nonfinite_factors_do_not_name_an_agent(evidence: list[float]) -> None:
    conversation = Conversation.sequential("task", [Event("A", "x"), Event("B", "y")])
    with pytest.raises(ValueError, match="finite"):
        localize(conversation, [0, 1], evidence)


@pytest.mark.parametrize("parents", [((), (1,)), ((), (0,), (1,)), ((), (0, 0))])
def test_visibility_must_be_strict_unique_and_transitively_closed(parents: tuple[tuple[int, ...], ...]) -> None:
    events = tuple(Event(str(i), "x") for i in range(len(parents)))
    with pytest.raises(ValueError, match="predecessor"):
        Conversation("task", events, parents)


def test_duplicate_coordinates_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        Conversation.sequential("task", [Event("A", "x", "1"), Event("B", "y", "1")])


def test_original_scale_reduction_preserves_near_tie_owner() -> None:
    conversation = Conversation("task", (Event("A", "x"), Event("B", "y")), ((), ()))
    result = localize(conversation, [7.041013968006044, 2.1278462516851024], [-9.007430449934052, 2.716516759943401])
    assert (result.owner_seed, result.agent) == (0, "A")
