# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2.config.mistral import MistralClient


def test_empty_api_key_falls_back_to_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty api_key is the same as not providing one: the SDK must not
    receive Security(api_key="") — with no key passed it reads
    MISTRAL_API_KEY from the environment instead."""
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-env-key")

    client = MistralClient(model="mistral-large", api_key="")

    assert client._get_client().sdk_configuration.security is None
