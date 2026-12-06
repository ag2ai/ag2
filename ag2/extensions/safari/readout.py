# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Threshold-free temporal responsibility and owner-conditional event readout."""

import math
from collections.abc import Sequence

from .types import Conversation, GroupScore, Localization

__all__ = ("localize",)


def localize(
    conversation: Conversation, surprise: Sequence[float], diagnostic_evidence: Sequence[float]
) -> Localization:
    """Compute temporal responsibility and select the decisive agent and event.

    ``F = S + min(1, std(S)/std(D))*D``. Group maxima of S define a softmax
    proposal h. A group g has affinity ``h[g] * product(1-h[p])`` over its
    declared predecessor groups. Choose the native-F owner in maximizing
    groups, then maximize F among that owner's recorded events.
    """
    count = len(conversation.events)
    if any(
        len(values) != count or any(not math.isfinite(v) for v in values) for values in (surprise, diagnostic_evidence)
    ):
        raise ValueError("one finite surprise and diagnostic score per observed event are required")
    s_spread, d_spread = _spread(surprise), _spread(diagnostic_evidence)
    alpha = 1.0 if s_spread == 0 or d_spread == 0 else min(1.0, s_spread / d_spread)
    scores = tuple(s + alpha * d for s, d in zip(surprise, diagnostic_evidence, strict=True))
    members: dict[tuple[int, ...], list[int]] = {}
    for index, parents in enumerate(conversation.predecessors):
        members.setdefault(parents, []).append(index)
    groups = tuple(members)
    lookup = {parents: index for index, parents in enumerate(groups)}
    maxima = [max(surprise[index] for index in members[parents]) for parents in groups]
    peak = max(maxima)
    shifted = [value - peak for value in maxima]
    log_z = math.log(math.fsum(math.exp(value) for value in shifted))
    log_h = [value - log_z for value in shifted]
    affinities = []
    for parents, proposal in zip(groups, log_h, strict=True):
        previous = {lookup[conversation.predecessors[index]] for index in parents}
        affinities.append(proposal + math.fsum(_log_complement(log_h[index]) for index in previous))
    maximum = max(affinities)
    eligible = [event for i, parents in enumerate(groups) if affinities[i] == maximum for event in members[parents]]
    seed = max(sorted(eligible), key=scores.__getitem__)
    agent = conversation.events[seed].agent
    same_agent = [i for i, event in enumerate(conversation.events) if event.agent == agent]
    step = max(same_agent, key=scores.__getitem__)
    return Localization(
        step=step,
        agent=agent,
        owner_seed=seed,
        alpha=alpha,
        event_scores=scores,
        groups=tuple(
            GroupScore(tuple(members[parents]), math.exp(log_h[i]), math.exp(affinities[i]))
            for i, parents in enumerate(groups)
        ),
    )


def _log_complement(log_probability: float) -> float:
    if log_probability == 0:
        return -math.inf
    if log_probability > -math.log(2):
        return math.log(-math.expm1(log_probability))
    return math.log1p(-math.exp(log_probability))


def _spread(values: Sequence[float]) -> float:
    # Use consistent summation for both spreads to preserve near-tie ordering.
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / len(values))
