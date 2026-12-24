# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Predictive surprise and matched diagnostic support for recorded events."""

import json
import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from .backend import Decoder
from .prompt import _PromptEncoder
from .types import Conversation, ErrorMode, StageUsage


@dataclass(frozen=True, slots=True)
class _EventEvidence:
    surprise: tuple[float, ...]
    diagnostic: tuple[float, ...]
    usage: tuple[StageUsage, StageUsage]


class _EventScorer:
    def __init__(self, decoder: Decoder, encoder: _PromptEncoder, taxonomy: Sequence[ErrorMode]) -> None:
        self.decoder = decoder
        self.encoder = encoder
        self.taxonomy = taxonomy

    def score(self, conversation: Conversation) -> _EventEvidence:
        ids, groups, body_queries, owners = self._body(conversation)
        prefixes, targets = self._diagnostic(conversation)
        content, body_usage = self.decoder.body(ids, groups, conversation.predecessors, body_queries)
        bodies: list[list[float]] = [[] for _ in conversation.events]
        for owner, value in zip(owners, content, strict=True):
            bodies[owner].append(value)
        surprise = tuple(-math.fsum(values) / len(values) for values in bodies)
        sequences = [prefix + target[:-1] for prefix, target in zip(prefixes, targets, strict=True)]
        queries = [
            (i, len(prefix) - 1 + j, token)
            for i, (prefix, target) in enumerate(zip(prefixes, targets, strict=True))
            for j, token in enumerate(target)
        ]
        values, diagnostic_usage = self.decoder.tree(sequences, queries, "diagnostic")
        means, offset = [], 0
        for target in targets:
            means.append(math.fsum(values[offset : offset + len(target)]) / len(target))
            offset += len(target)
        count = len(conversation.events)
        evidence = tuple(actual - meta for actual, meta in zip(means[:count], means[count:], strict=True))
        return _EventEvidence(surprise, evidence, (body_usage, diagnostic_usage))

    def _body(self, conversation: Conversation) -> tuple[list[int], list[int], list[tuple[int, int]], list[int]]:
        text = self.encoder.chat(self.encoder.template.predictive + conversation.task) + "RECORDED EXECUTION\n"
        spans: list[tuple[int, int]] = []
        starts: list[int] = []
        for i, event in enumerate(conversation.events):
            starts.append(len(text))
            text += self.encoder.template.header(conversation, i)
            begin = len(text)
            text += event.content.strip()
            spans.append((begin, len(text)))
            text += "\n\n"
        encoded = self.encoder.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(encoded["input_ids"])
        groups, queries, owners = [], [], []
        for position, (begin, end) in enumerate(encoded["offset_mapping"]):
            owner = _span_owner(begin, end, spans)
            group = owner if owner >= 0 else bisect_right(starts, max(begin, end - 1)) - 1
            groups.append(group)
            if owner >= 0:
                if position == 0 or groups[position - 1] != owner:
                    raise ValueError("a body token must have its own event header as a causal predecessor")
                queries.append((position - 1, ids[position]))
                owners.append(owner)
        if set(owners) != set(range(len(spans))):
            raise ValueError("the fast tokenizer must locate every recorded event body")
        last = queries[-1][0] + 1
        if last + 1 > self.encoder.max_context:
            raise ValueError("recorded execution exceeds max_context; no event is truncated")
        return ids[:last], groups[:last], queries, owners

    def _diagnostic(self, conversation: Conversation) -> tuple[list[list[int]], list[list[int]]]:
        prefixes, targets = [], []
        for metadata in (False, True):
            prefix = self.encoder.tokens(
                self.encoder.chat(self.encoder.template.diagnostic_text(conversation, self.taxonomy, metadata=metadata))
            )
            for i, event in enumerate(conversation.events):
                coordinate = event.coordinate if event.coordinate is not None else str(i)
                text = json.dumps({"step": coordinate, "agent": event.agent}, ensure_ascii=False, separators=(",", ":"))
                target = self.encoder.tokenizer.encode(text, add_special_tokens=False)
                if not target or len(prefix) + len(target) > self.encoder.max_context:
                    raise ValueError("complete diagnostic target exceeds max_context")
                prefixes.append(prefix)
                targets.append(target)
        return prefixes, targets


def _span_owner(begin: int, end: int, spans: Sequence[tuple[int, int]]) -> int:
    if end <= begin:
        return -1
    owners = [i for i, (a, b) in enumerate(spans) if begin < b and end > a]
    if len(owners) > 1:
        raise ValueError("a tokenizer token intersects two different event bodies")
    return owners[0] if owners else -1
