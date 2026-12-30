# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2.config import ModelProvider, OllamaConfig
from ag2.config.ollama import OllamaClient
from ag2.exceptions import FilesAPIUnsupportedError


def test_copy_preserves_client_and_applies_overrides_without_mutation(ollama_config: OllamaConfig) -> None:
    client = ollama_config.http_client
    assert client is not None
    config = OllamaConfig(model="m1", api_key="original", temperature=0.2, http_client=client)

    copied = config.copy()
    changed = config.copy(model="m2", api_key="other", temperature=0.8, streaming=True)

    assert copied is not config
    assert copied == config == OllamaConfig(model="m1", api_key="original", temperature=0.2, http_client=client)
    assert changed == OllamaConfig(model="m2", api_key="other", temperature=0.8, streaming=True, http_client=client)


def test_default_client_and_provider() -> None:
    config = OllamaConfig(model="qwen3.5:latest")

    assert config.provider is ModelProvider.OLLAMA
    assert config.host == "http://localhost:11434"
    assert config.streaming is False
    assert config.temperature is None
    assert config.max_tokens is None
    assert isinstance(config.create(), OllamaClient)


def test_files_api_is_unsupported() -> None:
    config = OllamaConfig(model="qwen3.5:latest")

    with pytest.raises(FilesAPIUnsupportedError, match="OllamaConfig does not support Files API"):
        config.create_files_client()
