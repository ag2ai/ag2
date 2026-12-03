# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Inspectable prompts for observed content, native diagnoses and definitions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .types import Conversation, ErrorMode

__all__ = ("PromptTemplate",)


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """Task instructions; category names and definitions are supplied by the caller."""

    predictive: str = (
        "Predict the recorded multi-agent execution for the supplied task. "
        "Reproduce the recorded text; do not repair the execution or add explanations.\n\n"
    )
    diagnostic: str = (
        "Diagnose the earliest recorded event that introduces an error in this multi-agent execution. "
        "Judge the event against the task and the recorded evidence. Later propagation, correction, "
        "or additional errors do not change the first-error target. "
        "Use the following official error definitions to understand what constitutes an error. "
        "Identify the actual event coordinate and its recorded agent, not an option letter. "
        "Return only a compact JSON object with string fields in this order: step, agent.\n\n"
    )
    definition: str = (
        "Judge whether the error at the selected first decisive failure matches "
        "the supplied error-mode definition. Use the task and exact step evidence. "
        "Answer Yes if this mode describes that error, otherwise No. Return only Yes or No.\n\n"
    )

    def header(self, conversation: Conversation, index: int) -> str:
        """Render one public event identity, preserving its original coordinate."""
        event = conversation.events[index]
        coordinate = event.coordinate if event.coordinate is not None else str(index)
        return f"=== Candidate {coordinate} | Agent: {event.agent} ===\n"

    def event(self, conversation: Conversation, index: int, *, metadata: bool = False) -> str:
        """The header and either the actual body or the matched placeholder."""
        body = "[Recorded event content not provided.]" if metadata else conversation.events[index].content
        return self.header(conversation, index) + body

    def diagnostic_text(
        self, conversation: Conversation, taxonomy: Sequence[ErrorMode], *, metadata: bool = False
    ) -> str:
        """Full/metadata contexts differ only in recorded event bodies."""
        definitions = "\n".join(f"{mode.id}: {mode.name}: {mode.definition}" for mode in taxonomy)
        events = "\n\n".join(self.event(conversation, i, metadata=metadata) for i in range(len(conversation.events)))
        return (
            self.diagnostic
            + conversation.task
            + "\n\nERROR DEFINITIONS\n"
            + definitions
            + "\n\nRECORDED EXECUTION\n"
            + events
            + "\n\nFIRST ERROR (JSON):"
        )

    def mode_text(self, conversation: Conversation, index: int, mode: ErrorMode, *, metadata: bool = False) -> str:
        """An independent definition question, with the observed record scope."""
        count = len(conversation.events)
        scope = (
            "\n\nOBSERVED RECORD SCOPE\n"
            f"Position of the selected event in recorded order: {index + 1} of {count}.\n"
            f"Number of recorded events after the selected event: {count - index - 1}.\n"
            "The end of the supplied record is an observation boundary, not proof of task completion."
        )
        return (
            self.definition
            + conversation.task
            + "\n\nSELECTED STEP\n"
            + self.event(conversation, index, metadata=metadata)
            + scope
            + "\n\nERROR-MODE DEFINITION\n"
            + mode.name
            + ": "
            + mode.definition
            + "\n\nDoes this definition describe the error at the selected step?\nANSWER:"
        )


class _PromptEncoder:
    """Render all scoring prompts with one tokenizer configuration."""

    def __init__(
        self,
        tokenizer: Any,
        template: PromptTemplate,
        chat_template_kwargs: Mapping[str, Any],
        max_context: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.template = template
        self.chat_template_kwargs = dict(chat_template_kwargs)
        self.max_context = max_context

    def chat(self, text: str) -> str:
        rendered: str = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            **self.chat_template_kwargs,
        )
        return rendered

    def tokens(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        tokens: list[int] = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        if not tokens or len(tokens) > self.max_context:
            raise ValueError("complete prompt exceeds max_context; evidence and candidates are never truncated")
        return tokens
