# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class X402Config:
    """Who gets paid, on which network, and which facilitator checks the payments.

    Shared by every server boundary that charges; the price and the wire format
    belong to each boundary, not to this config.

    Attributes:
        pay_to: The address that receives payments.
        network: A CAIP-2 network id, such as ``"eip155:84532"`` (Base Sepolia).
            Nothing here assumes an EVM chain.
        facilitator_url: The facilitator that verifies and settles payments.
        max_timeout_seconds: How long a client's payment stays valid for this
            server, advertised in every payment requirement.
    """

    pay_to: str
    network: str
    facilitator_url: str
    max_timeout_seconds: int = 60

    def __post_init__(self) -> None:
        if not self.pay_to:
            raise ValueError("X402Config.pay_to must not be empty")
        namespace, _, reference = self.network.partition(":")
        if not namespace or not reference:
            raise ValueError(f"X402Config.network must be a CAIP-2 id like 'eip155:84532', got {self.network!r}")
        if not self.facilitator_url:
            raise ValueError("X402Config.facilitator_url must not be empty")
        if self.max_timeout_seconds <= 0:
            raise ValueError(f"X402Config.max_timeout_seconds must be positive, got {self.max_timeout_seconds!r}")
