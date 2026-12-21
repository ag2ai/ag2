# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dirty_equals import IsPartialDict
from x402.schemas import PaymentRequirements

from ag2.extensions.x402 import X402Config
from ag2.extensions.x402.pricing import Price, price_for, requirements_for


def test_listed_tool_has_its_price():
    assert price_for("report", {"report": "$0.05"}) == "$0.05"


def test_unlisted_tool_is_free():
    assert price_for("add", {"report": "$0.05"}) is None


def test_unlisted_tool_uses_default_price():
    assert price_for("add", {"report": "$0.05"}, "$0.01") == "$0.01"


BASE_SEPOLIA = "eip155:84532"
BASE_SEPOLIA_USDC = "0x036CbD53842c5426634e7929541eC2318f3dCF7e"
PAY_TO = "0x209693Bc6afc0C5328bA36FaF03C514EF312287C"


def _config(network: str = BASE_SEPOLIA) -> X402Config:
    return X402Config(pay_to=PAY_TO, network=network, facilitator_url="https://facilitator.example")


class TestRequirementsFor:
    def test_money_on_an_evm_network_uses_its_default_usdc(self) -> None:
        assert requirements_for(_config(), "$0.05") == PaymentRequirements(
            scheme="exact",
            network=BASE_SEPOLIA,
            asset=BASE_SEPOLIA_USDC,
            amount="50000",
            pay_to=PAY_TO,
            max_timeout_seconds=60,
            extra={"name": "USDC", "version": "2"},
        )

    def test_an_explicit_asset_works_on_any_network(self) -> None:
        price = {"asset": "uatom", "amount": "200000", "extra": {"invoiceId": "abc"}}

        requirements = requirements_for(_config("cosmos:cosmoshub-4"), price)

        assert requirements.model_dump() == IsPartialDict({
            "network": "cosmos:cosmoshub-4",
            "asset": "uatom",
            "amount": "200000",
            "extra": {"invoiceId": "abc"},
        })

    def test_money_on_a_network_without_a_default_asset_is_refused(self) -> None:
        with pytest.raises(ValueError, match="only for EVM"):
            requirements_for(_config("cosmos:cosmoshub-4"), "$0.05")

    def test_money_on_an_unknown_evm_chain_is_refused(self) -> None:
        with pytest.raises(ValueError, match="No default asset"):
            requirements_for(_config("eip155:999999"), "$0.05")

    @pytest.mark.parametrize("price", ["$0", {"asset": "uatom", "amount": "0"}])
    def test_a_zero_price_is_refused(self, price: Price) -> None:
        with pytest.raises(ValueError, match="more than zero"):
            requirements_for(_config(), price)

    @pytest.mark.parametrize(
        "price",
        ["abc", "$-1", {"amount": "100"}, {"asset": "uatom", "amount": "0.5"}, {"asset": "uatom", "amount": 100}],
    )
    def test_a_malformed_price_is_refused(self, price: Price) -> None:
        with pytest.raises(ValueError):
            requirements_for(_config(), price)
