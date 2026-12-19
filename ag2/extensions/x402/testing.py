# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A facilitator and payments for tests: no network, no real money."""

import secrets
from collections.abc import Collection

from x402.schemas import PaymentPayload, PaymentRequirements, SettleResponse, VerifyResponse

from ag2.extensions.x402.gate import X402_VERSION

# The payer every fake payment comes from.
FAKE_PAYER = "0x000000000000000000000000000000000000fa4e"


class FakeFacilitator:
    """A :class:`~ag2.extensions.x402.gate.Facilitator` that accepts listed signatures.

    A payment is valid when its ``payload["signature"]`` is one of
    ``valid_payments`` and it accepted the exact requirements it is checked
    against. ``settle_fails`` makes every settlement fail, as a chain rejecting
    the transfer would.
    """

    def __init__(self, valid_payments: Collection[str] = (), *, settle_fails: bool = False) -> None:
        self.valid_payments = valid_payments  # payments it will accept
        self.settle_fails = settle_fails
        self.verified: list[PaymentPayload] = []  # payments it was asked to check
        self.settled: list[PaymentPayload] = []  # payments it has taken money for

    async def verify(self, payload: PaymentPayload, requirements: PaymentRequirements) -> VerifyResponse:
        self.verified.append(payload)
        if payload.payload.get("signature") not in self.valid_payments:
            return VerifyResponse(is_valid=False, invalid_reason="invalid_signature")
        if payload.accepted != requirements:
            return VerifyResponse(is_valid=False, invalid_reason="requirements_mismatch")
        return VerifyResponse(is_valid=True, payer=FAKE_PAYER)

    async def settle(self, payload: PaymentPayload, requirements: PaymentRequirements) -> SettleResponse:
        if self.settle_fails:
            return SettleResponse(
                success=False, error_reason="settlement_failed", transaction="", network=requirements.network
            )
        self.settled.append(payload)
        return SettleResponse(
            success=True,
            transaction=f"0xfa4e{len(self.settled):060x}",
            network=requirements.network,
            payer=FAKE_PAYER,
        )


def fake_payment(
    requirements: PaymentRequirements,
    *,
    signature: str = "fake-payment",
    nonce: str | None = None,
    include_nonce: bool = True,
) -> PaymentPayload:
    """A payment for ``requirements``, shaped like an EVM ``exact`` one.

    Each call gets a fresh random nonce unless ``nonce`` is given;
    ``include_nonce=False`` leaves the authorization out, as schemes without a
    nonce do.
    """
    payload: dict[str, object] = {"signature": signature}
    if include_nonce:
        payload["authorization"] = {
            "from": FAKE_PAYER,
            "to": requirements.pay_to,
            "value": requirements.amount,
            "nonce": nonce if nonce is not None else f"0x{secrets.token_hex(32)}",
        }
    return PaymentPayload(x402_version=X402_VERSION, payload=payload, accepted=requirements)
