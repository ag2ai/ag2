# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import suppress
from typing import Any

import pytest

from ag2.extensions.safari import Conversation, ErrorMode, Event

with suppress(ImportError):
    import tokenizers
    import torch
    import transformers


def make_tokenizer(*, add_bos: bool = False) -> Any:
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE())
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = tokenizers.decoders.ByteLevel()
    tokenizer.post_processor = tokenizers.processors.ByteLevel(trim_offsets=False)
    trainer = tokenizers.trainers.BpeTrainer(
        vocab_size=800,
        special_tokens=["<bos>", "<end>", "<user>", "<assistant>"],
        initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(
        [
            "Predict the recorded multi-agent execution. Diagnose the decisive event against the task.",
            "Recorded event content not provided. ERROR DEFINITIONS SELECTED STEP OBSERVED RECORD SCOPE.",
            "Agent Planner Calculator Analyst Writer Arithmetic error Constraint violation Yes No",
            'Return JSON {"step":"1","agent":"Analyst"}. Add 12 18 and 20. The total is 60.',
            "Does this definition describe the error at the selected step? ANSWER:",
        ],
        trainer,
    )
    fast_class: Any = transformers.PreTrainedTokenizerFast
    fast = fast_class(tokenizer_object=tokenizer, bos_token="<bos>", eos_token="<end>")
    fast.add_tokens([" Yes", " No", "Arithmetic error", "Constraint violation"])
    fast.chat_template = (
        "{% for message in messages %}<user>{{ message['content'] }}<end>{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    if add_bos:
        fast.backend_tokenizer.post_processor = tokenizers.processors.Sequence([
            tokenizers.processors.ByteLevel(trim_offsets=False),
            tokenizers.processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", fast.bos_token_id)]),
        ])
        fast.chat_template = "<bos>" + fast.chat_template
    return fast


def make_model(vocab: int, family: str = "llama", attention: str = "eager") -> Any:
    classes: dict[str, tuple[Any, Any]] = {
        "llama": (transformers.LlamaConfig, transformers.LlamaForCausalLM),
        "qwen2": (transformers.Qwen2Config, transformers.Qwen2ForCausalLM),
        "qwen3": (transformers.Qwen3Config, transformers.Qwen3ForCausalLM),
    }
    config_class, model_class = classes[family]
    with torch.random.fork_rng():
        torch.manual_seed(12)
        config = config_class(
            vocab_size=vocab,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=4096,
            attn_implementation=attention,
        )
        return model_class(config).eval()


@pytest.fixture(scope="session")
def tokenizer() -> Any:
    return make_tokenizer()


@pytest.fixture(scope="session")
def model(tokenizer: Any) -> Any:
    return make_model(len(tokenizer))


@pytest.fixture
def taxonomy() -> tuple[ErrorMode, ...]:
    return (
        ErrorMode("arithmetic", "Arithmetic error", "The calculation or numerical result is incorrect."),
        ErrorMode("constraint", "Constraint violation", "The action violates an explicit task constraint."),
    )


@pytest.fixture
def conversation() -> Conversation:
    return Conversation.sequential(
        "Add 12, 18 and 20", [Event("Calculator", "The total is 50"), Event("Analyst", "12+18+20=60")]
    )
