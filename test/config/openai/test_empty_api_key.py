# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2.config.openai import OpenAIClient


def test_empty_api_key_falls_back_to_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty api_key is the same as not providing one: the SDK must fall
    back to OPENAI_API_KEY instead of raising "Missing credentials"."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-env-key")

    client = OpenAIClient(api_key="")

    assert client._client.api_key == "sk-test-env-key"
