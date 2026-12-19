# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dirty_equals import IsPartialDict
from x402.schemas import PaymentRequirements

from ag2.extensions.x402.testing import FakeFacilitator, fake_payment

REQUIREMENTS = PaymentRequirements(
    scheme="exact",
    network="eip155:84532",
    asset="0x036CbD53842c5426634e7929541eC2318f3dCF7e",
    amount="50000",
    pay_to="0x209693Bc6afc0C5328bA36FaF03C514EF312287C",
    max_timeout_seconds=60,
    extra={"name": "USDC", "version": "2"},
)


@pytest.mark.asyncio
class TestFakeFacilitator:
    async def test_accepts_a_listed_payment(self) -> None:
        facilitator = FakeFacilitator(["fake-payment"])

        verification = await facilitator.verify(fake_payment(REQUIREMENTS), REQUIREMENTS)

        assert verification.is_valid is True

    async def test_rejects_an_unlisted_payment(self) -> None:
        facilitator = FakeFacilitator(["fake-payment"])

        verification = await facilitator.verify(fake_payment(REQUIREMENTS, signature="bad-payment"), REQUIREMENTS)

        assert (verification.is_valid, verification.invalid_reason) == (False, "invalid_signature")

    async def test_rejects_a_payment_for_other_requirements(self) -> None:
        facilitator = FakeFacilitator(["fake-payment"])
        cheaper = REQUIREMENTS.model_copy(update={"amount": "1"})

        verification = await facilitator.verify(fake_payment(cheaper), REQUIREMENTS)

        assert (verification.is_valid, verification.invalid_reason) == (False, "requirements_mismatch")

    async def test_settle_records_the_payment(self) -> None:
        facilitator = FakeFacilitator(["fake-payment"])
        payment = fake_payment(REQUIREMENTS)

        settlement = await facilitator.settle(payment, REQUIREMENTS)

        assert settlement.model_dump() == IsPartialDict({"success": True, "network": "eip155:84532"})
        assert facilitator.settled == [payment]

    async def test_settle_can_be_made_to_fail(self) -> None:
        facilitator = FakeFacilitator(["fake-payment"], settle_fails=True)

        settlement = await facilitator.settle(fake_payment(REQUIREMENTS), REQUIREMENTS)

        assert settlement.success is False
        assert facilitator.settled == []
