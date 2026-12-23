# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from ag2.config import LiteLLMConfig, ModelProvider
from ag2.config.input_acceptance import accepts_input, input_modalities
from ag2.config.litellm import LiteLLMClient
from ag2.events import BinaryInput, BinaryType


def test_provider() -> None:
    assert LiteLLMConfig(model="anthropic/claude-sonnet-4-5").provider is ModelProvider.LITELLM


def test_create_returns_client() -> None:
    assert isinstance(LiteLLMConfig(model="openai/gpt-4.1-mini").create(), LiteLLMClient)


def test_copy_overrides_only_given_fields() -> None:
    base = LiteLLMConfig(model="openai/gpt-4.1-mini", temperature=0.1)

    copied = base.copy(model="gemini/gemini-2.5-flash")

    assert copied.model == "gemini/gemini-2.5-flash"
    assert copied.temperature == 0.1
    assert base.model == "openai/gpt-4.1-mini"


def test_drop_params_defaults_on() -> None:
    assert LiteLLMConfig(model="openai/gpt-4.1-mini").drop_params is True


def test_media_acceptance_follows_the_chat_completions_mapper() -> None:
    config = LiteLLMConfig(model="openai/gpt-4.1-mini")

    assert input_modalities(config) == {"image": True, "audio": True, "video": False, "pdf": True}
    wav = BinaryInput(b"", media_type="audio/wav", kind=BinaryType.AUDIO)
    ogg = BinaryInput(b"", media_type="audio/ogg", kind=BinaryType.AUDIO)
    assert accepts_input(config, "user", wav)
    assert not accepts_input(config, "user", ogg)
    assert not accepts_input(config, "tool", wav)
