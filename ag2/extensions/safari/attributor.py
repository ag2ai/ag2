# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Compose event localization and error classification into an attribution."""

import threading
from collections.abc import Mapping, Sequence
from typing import Any

from ag2.eval.scorers import Attribution

from .backend import Decoder
from .classification import _ModeClassifier
from .evidence import _EventScorer
from .prompt import PromptTemplate, _PromptEncoder
from .readout import localize
from .types import Conversation, Diagnosis, ErrorMode

__all__ = ("SAFARIAttributor",)


class SAFARIAttributor:
    """Training-free attribution with one Llama or Qwen model.

    Event evidence and temporal responsibility locate Who/When. Independent
    definition verification classifies What at the selected event. Both use
    the same model and shared-prefix scoring backend.

    Pass an already-loaded Hugging Face causal LM in eval mode and its fast
    chat tokenizer. Inference is serialized for this attributor instance.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        taxonomy: Sequence[ErrorMode],
        *,
        template: PromptTemplate | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        max_context: int = 16384,
        max_nodes: int = 16384,
        projection_tile: int = 512,
    ) -> None:
        modes = tuple(taxonomy)
        if len(modes) < 2 or len({mode.id for mode in modes}) != len(modes):
            raise ValueError("at least two distinct error-mode ids are required")
        if len({mode.name for mode in modes}) != len(modes):
            raise ValueError("error-mode names must be distinct")
        if any(type(value) is not int or value < 1 for value in (max_context, max_nodes, projection_tile)):
            raise ValueError("context, packed-node and projection bounds must be positive integers")
        chat_options = {"date_string": "01 Oct 2026", "enable_thinking": False, **(chat_template_kwargs or {})}
        if {"tokenize", "add_generation_prompt", "return_tensors"} & chat_options.keys():
            raise ValueError("chat_template_kwargs must not override tokenization or generation-prompt controls")
        declared = getattr(model.config, "max_position_embeddings", max_context)
        encoder = _PromptEncoder(tokenizer, template or PromptTemplate(), chat_options, min(max_context, declared))
        self._decoder = Decoder(model, max_nodes=max_nodes, projection_tile=projection_tile)
        self._event_scorer = _EventScorer(self._decoder, encoder, modes)
        self._classifier = _ModeClassifier(self._decoder, encoder, modes)
        self._lock = threading.Lock()

    def attribute(self, conversation: Conversation) -> Attribution:
        """Return Who/When/What for a known-failed execution.

        ``decisive_step`` is a zero-based index into ``conversation.events``.
        """
        return self.diagnose(conversation).attribution

    def diagnose(self, conversation: Conversation) -> Diagnosis:
        """Return the attribution, event/category evidence and stage input work."""
        with self._lock:
            self._decoder.validate()
            evidence = self._event_scorer.score(conversation)
            location = localize(conversation, evidence.surprise, evidence.diagnostic)
            modes, mode_usage = self._classifier.score(conversation, location.step)
            totals = [mode.total for mode in modes]
            winner = modes[max(range(len(totals)), key=totals.__getitem__)].mode
            attribution = Attribution(
                failed=True,
                decisive_step=location.step,
                responsible_agent=location.agent,
                error_mode=winner,
                reasoning=(
                    f"SAFARI selected {location.agent!r} at event {location.step} using visible-history "
                    "surprise, matched diagnostic evidence and temporal responsibility; "
                    f"independent definition verification selected {winner!r}."
                ),
            )
            return Diagnosis(
                attribution,
                location,
                evidence.surprise,
                evidence.diagnostic,
                modes,
                (*evidence.usage, mode_usage),
            )
