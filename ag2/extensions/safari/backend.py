# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exact-prefix, depth-aligned execution for Llama and Qwen causal decoders."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .types import StageUsage


@dataclass(slots=True)
class Tree:
    ids: list[int]
    positions: list[int]
    paths: list[list[int]]
    segments: list[tuple[int, int, list[int]]]
    independent_tokens: int


def compile_tree(sequences: Sequence[Sequence[int]], limit: int) -> Tree:
    """Share identical token prefixes within the packed-token budget."""
    children: dict[tuple[int, int], int] = {}
    ids: list[int] = []
    positions: list[int] = []
    paths: list[list[int]] = []
    segments: list[tuple[int, int, list[int]]] = []
    for sequence in sequences:
        if not sequence:
            raise ValueError("complete nonempty token sequences are required")
        path: list[int] = []
        parent, offset = -1, 0
        while offset < len(sequence) and (parent, sequence[offset]) in children:
            parent = children[parent, sequence[offset]]
            path.append(parent)
            offset += 1
        if offset < len(sequence):
            begin, ancestors = len(ids), list(path)
            for token in sequence[offset:]:
                if len(ids) >= limit:
                    raise ValueError("packed token budget exceeded; increase max_nodes, never truncate candidates")
                node = len(ids)
                children[parent, token] = node
                ids.append(token)
                positions.append(0 if parent == -1 else positions[parent] + 1)
                path.append(node)
                parent = node
            segments.append((begin, len(ids), ancestors))
        paths.append(path)
    return Tree(ids, positions, paths, segments, sum(map(len, sequences)))


class Decoder:
    """One decoder execution per stage, with tiled vocabulary projections."""

    def __init__(self, model: Any, *, max_nodes: int, projection_tile: int) -> None:
        self.model = model
        self.max_nodes = max_nodes
        self.projection_tile = projection_tile

    def validate(self) -> None:
        if self.model.training:
            raise ValueError("SAFARI requires evaluation mode; call model.eval() first")
        if getattr(self.model.config, "model_type", None) not in {"llama", "qwen2", "qwen3"}:
            raise ValueError("the packed backend supports Hugging Face Llama, Qwen2 and Qwen3 causal LMs")
        if getattr(self.model.config, "_attn_implementation", None) not in {"eager", "sdpa"}:
            raise ValueError("packed 4-D masks require attn_implementation='eager' or 'sdpa'")
        if getattr(self.model.config, "final_logit_softcapping", None):
            raise ValueError("a softcapped output head is not supported by the native likelihood scorer")

    def tree(
        self, sequences: Sequence[Sequence[int]], queries: Sequence[tuple[int, int, int]], stage: str
    ) -> tuple[list[float], StageUsage]:
        """Queries are (sequence index, causal predecessor offset, target token)."""
        tree = compile_tree(sequences, self.max_nodes)
        size = len(tree.ids)
        mask = torch.full(
            (1, 1, size, size), torch.finfo(self.model.dtype).min, device=self.model.device, dtype=self.model.dtype
        )
        for begin, end, ancestors in tree.segments:
            if ancestors:
                indices = torch.tensor(ancestors, device=self.model.device)
                mask[0, 0, begin:end, indices] = 0
            block = torch.full(
                (end - begin, end - begin),
                torch.finfo(self.model.dtype).min,
                device=self.model.device,
                dtype=self.model.dtype,
            ).triu_(1)
            mask[0, 0, begin:end, begin:end] = block
        requests = [(tree.paths[sequence][offset], target) for sequence, offset, target in queries]
        return self._execute(tree.ids, tree.positions, mask, requests, stage, tree.independent_tokens)

    def body(
        self,
        ids: list[int],
        groups: list[int],
        predecessors: tuple[tuple[int, ...], ...],
        queries: list[tuple[int, int]],
    ) -> tuple[list[float], StageUsage]:
        size = len(ids)
        if size > self.max_nodes:
            raise ValueError("body token budget exceeded; no recorded event is truncated")
        count = len(predecessors)
        relation = torch.eye(count + 1, device=self.model.device, dtype=torch.bool)
        relation[:, 0] = True
        for event, parents in enumerate(predecessors):
            if parents:
                relation[event + 1, torch.tensor(parents, device=self.model.device) + 1] = True
        group = torch.tensor(groups, device=self.model.device) + 1
        positions = torch.arange(size, device=self.model.device)
        visible = relation[group[:, None], group[None, :]] & (positions[:, None] >= positions[None, :])
        mask = torch.full(
            (1, 1, size, size), torch.finfo(self.model.dtype).min, device=self.model.device, dtype=self.model.dtype
        )
        mask[0, 0].masked_fill_(visible, 0)
        return self._execute(ids, list(range(size)), mask, queries, "predictive", size)

    def _execute(
        self,
        ids: list[int],
        positions: list[int],
        mask: Any,
        queries: Sequence[tuple[int, int]],
        stage: str,
        independent: int,
    ) -> tuple[list[float], StageUsage]:
        requests: dict[int, list[tuple[int, int]]] = {}
        for index, (node, token) in enumerate(queries):
            requests.setdefault(node, []).append((index, token))
        nodes = list(requests)
        values = [math.nan] * len(queries)
        with torch.inference_mode():
            tokens = torch.tensor([ids], device=self.model.device)
            position_ids = torch.tensor([positions], device=self.model.device)
            hidden = self.model.model(
                input_ids=tokens, position_ids=position_ids, attention_mask=mask, use_cache=False
            ).last_hidden_state[0]
            for begin in range(0, len(nodes), self.projection_tile):
                selected = nodes[begin : begin + self.projection_tile]
                logits = self.model.lm_head(
                    hidden.index_select(0, torch.tensor(selected, device=self.model.device))
                ).float()
                log_z = torch.logsumexp(logits, dim=-1)
                wanted = [(index, row, token) for row, node in enumerate(selected) for index, token in requests[node]]
                rows = torch.tensor([row for _, row, _ in wanted], device=self.model.device)
                targets = torch.tensor([token for _, _, token in wanted], device=self.model.device)
                logs = (logits[rows, targets] - log_z[rows]).tolist()
                for (index, _, _), value in zip(wanted, logs, strict=True):
                    values[index] = value
        if any(not math.isfinite(value) for value in values):
            raise ValueError("non-finite token likelihood; no agent can be attributed")
        return values, StageUsage(stage, len(ids), independent, len(queries))
