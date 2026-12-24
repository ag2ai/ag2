# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Independent error-definition verification at the selected event."""

import math
from collections.abc import Mapping, Sequence
from operator import attrgetter

from .backend import Decoder
from .prompt import _PromptEncoder
from .types import Conversation, ErrorMode, ModeScore, StageUsage


class _ModeClassifier:
    def __init__(self, decoder: Decoder, encoder: _PromptEncoder, taxonomy: Sequence[ErrorMode]) -> None:
        self.decoder = decoder
        self.encoder = encoder
        self.taxonomy = tuple(sorted(taxonomy, key=attrgetter("id")))

    def score(self, conversation: Conversation, index: int) -> tuple[tuple[ModeScore, ...], StageUsage]:
        full, paths, positions = self._inputs(conversation, index, metadata=False)
        meta, meta_paths, meta_positions = self._inputs(conversation, index, metadata=True)
        if paths != meta_paths:
            raise ValueError("actual and metadata controls must score identical category-name tokens")
        choices, cuts = _grammar(paths)
        sequences = full + [
            sequence[: pp[cut - 1]] for sequence, pp, cut in zip(meta, meta_positions, cuts, strict=True)
        ]
        answer_ids = [self.encoder.tokenizer.encode(" " + answer, add_special_tokens=False) for answer in ("Yes", "No")]
        if any(len(ids) != 1 for ids in answer_ids) or answer_ids[0] == answer_ids[1]:
            raise ValueError("this readout needs distinct single-token ' Yes' and ' No' answers")
        queries: list[tuple[int, int, int]] = []
        count = len(self.taxonomy)
        for i, sequence in enumerate(full):
            queries.extend((i, len(sequence) - 1, ids[0]) for ids in answer_ids)
        for offset, pp in ((0, positions), (count, meta_positions)):
            for i, (path, cut) in enumerate(zip(paths, cuts, strict=True)):
                queries.extend((offset + i, pp[i][j] - 1, token) for j, token in enumerate(path[:cut]))
        values, usage = self.decoder.tree(sequences, queries, "what")
        margins = [values[2 * i] - values[2 * i + 1] for i in range(count)]
        offset = 2 * count
        proposals = []
        for _ in range(2):
            logs = []
            for cut in cuts:
                logs.append(values[offset : offset + cut])
                offset += cut
            proposals.append(_name_proposal(paths, logs, choices))
        return tuple(
            ModeScore(mode.id, margin, actual - prior, margin + (actual - prior))
            for mode, margin, actual, prior in zip(self.taxonomy, margins, *proposals, strict=True)
        ), usage

    def _inputs(
        self, conversation: Conversation, index: int, *, metadata: bool
    ) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
        sequences, paths, positions = [], [], []
        for mode in self.taxonomy:
            text = self.encoder.chat(self.encoder.template.mode_text(conversation, index, mode, metadata=metadata))
            marker = "\n\nERROR-MODE DEFINITION\n" + mode.name + ": "
            found = text.rfind(marker)
            if found < 0:
                raise ValueError("the chat template rewrote the category-name block")
            start = found + len("\n\nERROR-MODE DEFINITION\n")
            end = start + len(mode.name)
            # Category questions include the tokenizer's special tokens after chat rendering.
            encoded = self.encoder.tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
            ids = self.encoder.tokens(text, add_special_tokens=True)
            pp = [j for j, (a, b) in enumerate(encoded["offset_mapping"]) if a < end and b > start]
            if not pp or pp[0] == 0 or list(encoded["input_ids"]) != ids:
                raise ValueError("a fast tokenizer with exact category-name offsets is required")
            sequences.append(ids)
            positions.append(pp)
            paths.append([ids[j] for j in pp])
        return sequences, paths, positions


def _grammar(paths: Sequence[Sequence[int]]) -> tuple[dict[tuple[int, ...], set[int]], list[int]]:
    if len({tuple(path) for path in paths}) != len(paths):
        raise ValueError("category names must have distinct native token paths")
    children: dict[tuple[int, ...], set[int]] = {}
    for path in paths:
        for j, token in enumerate(path):
            children.setdefault(tuple(path[:j]), set()).add(token)
    if any(tuple(path) in children for path in paths):
        raise ValueError("category-name token paths must be prefix-free; use distinct complete category names")
    cuts = [max(j for j in range(len(path)) if len(children[tuple(path[:j])]) > 1) + 1 for path in paths]
    return children, cuts


def _name_proposal(
    paths: Sequence[Sequence[int]], logs: Sequence[Sequence[float]], choices: Mapping[tuple[int, ...], set[int]]
) -> list[float]:
    nodes: dict[tuple[int, ...], dict[int, float]] = {}
    for path, values in zip(paths, logs, strict=True):
        for j, value in enumerate(values):
            prefix, token = tuple(path[:j]), path[j]
            previous = nodes.setdefault(prefix, {}).setdefault(token, value)
            if abs(previous - value) > 2e-5:
                raise ValueError("shared native category prefixes have inconsistent token likelihoods")
    scores = []
    for path, values in zip(paths, logs, strict=True):
        parts = []
        for j, value in enumerate(values):
            allowed = choices[tuple(path[:j])]
            if len(allowed) > 1:
                options = nodes[tuple(path[:j])]
                if set(options) != allowed:
                    raise ValueError("every legal name-token choice must be scored")
                peak = max(options.values())
                log_z = peak + math.log(math.fsum(math.exp(v - peak) for v in options.values()))
                parts.append(value - log_z)
        scores.append(math.fsum(parts))
    if not math.isclose(math.fsum(math.exp(score) for score in scores), 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("category-name proposals must cover the complete supplied taxonomy")
    return scores
