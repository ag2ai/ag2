# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
pytest.importorskip("jinja2")

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from ag2.extensions.mi4afa import Conversation, Turn

CHATML_TEMPLATE = (
    "{% if date_string %}{{ date_string }}|{% endif %}"
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def build_tokenizer(directory: Path, template: str = CHATML_TEMPLATE) -> PreTrainedTokenizerFast:
    """Use a fixed byte vocabulary and merges, not a random trainer or a Hub checkpoint."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    merges = [("t", "h"), ("th", "e"), ("e", "d"), ("s", "t"), ("s", "s")]
    vocab = {token: index for index, token in enumerate([*alphabet, *(a + b for a, b in merges)])}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    backend.add_special_tokens(["<|bos|>", "<|im_start|>", "<|im_end|>"])
    backend.save(str(directory / "tokenizer.json"))
    tokenizer = PreTrainedTokenizerFast.from_pretrained(directory, local_files_only=True, chat_template=template)
    assert isinstance(tokenizer, PreTrainedTokenizerFast)
    return tokenizer


def make_conversation(turns: int = 4, *, mistake_step: int | None = 1, tag: str = "") -> Conversation:
    agents = ("Planner", "Coder", "Verification_Expert")
    history = tuple(Turn(agents[i % len(agents)], f"step {i} {tag}: the pass costs ${i * 10}.") for i in range(turns))
    return Conversation(
        question=f"How much did I save {tag}?",
        ground_truth="$55",
        history=history,
        mistake_step=mistake_step,
        mistake_agent=None if mistake_step is None else history[mistake_step].name,
    )
