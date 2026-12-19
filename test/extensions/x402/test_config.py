# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from ag2.extensions.x402 import X402Config

_VALID: dict[str, Any] = {
    "pay_to": "0x209693Bc6afc0C5328bA36FaF03C514EF312287C",
    "network": "eip155:84532",
    "facilitator_url": "https://facilitator.example",
}


def test_a_non_evm_network_is_accepted() -> None:
    config = X402Config(**{**_VALID, "network": "cosmos:cosmoshub-4"})

    assert config.network == "cosmos:cosmoshub-4"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pay_to", "", "pay_to"),
        ("network", "84532", "CAIP-2"),
        ("network", "eip155:", "CAIP-2"),
        ("facilitator_url", "", "facilitator_url"),
        ("max_timeout_seconds", 0, "max_timeout_seconds"),
    ],
)
def test_an_invalid_field_is_refused(field: str, value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        X402Config(**{**_VALID, field: value})
