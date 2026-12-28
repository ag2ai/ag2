# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ag2.extensions.mi4afa import ActivationExtractor

from ._helpers import build_tokenizer


def build_model(
    vocab_size: int, *, layers: int = 2, max_position_embeddings: int = 4096, name: str = ""
) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=max_position_embeddings,
    )
    config.name_or_path = name
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7)
        model = LlamaForCausalLM(config)
    model.train(False)
    return model


def build_extractor(directory: Path) -> ActivationExtractor:
    tokenizer = build_tokenizer(directory)
    return ActivationExtractor(build_model(len(tokenizer)), tokenizer)
