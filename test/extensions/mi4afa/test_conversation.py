# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2.extensions.mi4afa import Conversation, PromptTemplate, Turn


class TestConversation:
    def test_from_who_and_when_record(self) -> None:
        record = {
            "question": "Q",
            "ground_truth": 55,
            "history": [{"name": "Planner", "content": "c", "role": "assistant"}, {"content": "no name"}],
            "mistake_step": "1",
            "mistake_agent": "Planner",
            "mistake_reason": "ignored",
        }
        assert Conversation.from_who_and_when(record) == Conversation(
            "Q", "55", (Turn("Planner", "c"), Turn("Unknown Agent", "no name")), 1, "Planner"
        )

    def test_unlabelled_history_is_a_snapshot(self) -> None:
        history = [{"name": "A"}]
        conversation = Conversation.from_who_and_when({"question": "q", "ground_truth": "a", "history": history})
        history.clear()
        assert conversation == Conversation("q", "a", (Turn("A", ""),))
        assert isinstance(conversation.history, tuple)

    def test_empty_history(self) -> None:
        with pytest.raises(ValueError, match="at least one turn"):
            Conversation("q", "a", ())

    @pytest.mark.parametrize("step", [-1, 1])
    def test_mistake_step_outside_history(self, step: int) -> None:
        with pytest.raises(ValueError, match=f"mistake_step {step} is outside the 1-turn history"):
            Conversation("q", "a", (Turn("A", "x"),), mistake_step=step)


class TestPromptTemplate:
    def test_reference_wording(self) -> None:
        conversation = Conversation("Q?", "42", (Turn(" Planner ", " plan it \n"), Turn("Coder", "code")))
        assert PromptTemplate().messages(conversation) == [
            {
                "role": "system",
                "content": (
                    "You are a precise judge that identifies the most critical mistake in multi-agent conversations "
                    "that fail to derive the correct answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    "You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a "
                    "real world problem.\n"
                    "Your task is to predict the step with the mistake that should be directly responsible for the "
                    "wrong solution.\n"
                    "The problem is: Q?\n"
                    "The answer for the problem is: 42\n"
                    "Here's the conversation history:\n"
                    "0 - Planner: plan it\n"
                    "1 - Coder: code\n"
                    "Focus on errors that clearly derail the process.\n"
                    "Respond ONLY with a number\n"
                ),
            },
        ]

    def test_custom_wording_without_indices(self) -> None:
        template = PromptTemplate(prefix="Task:\n", postfix="Choose.", with_step=False)
        conversation = Conversation("Q?", "42", (Turn(" Planner ", " plan it \n"), Turn("Coder", "code")))
        assert template.chunks(conversation) == [
            "Task:\nThe problem is: Q?\nThe answer for the problem is: 42\nHere's the conversation history:",
            "Planner: plan it",
            "Coder: code",
            "Choose.",
        ]
