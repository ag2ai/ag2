# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Any

from x402.mechanisms.evm.exact import ExactEvmServerScheme
from x402.schemas import AssetAmount, PaymentRequirements

from ag2.extensions.x402.config import X402Config

# A price: money such as ``"$0.05"``, resolved to the network's default USD
# stablecoin (EVM networks only), or an explicit amount of a named asset in its
# smallest unit, such as ``{"asset": "0x...", "amount": "50000", "extra": {...}}``.
Price = str | Mapping[str, Any]

# The x402 payment scheme every requirement uses: pay exactly the stated amount.
SCHEME = "exact"


def price_for(tool_name: str, prices: Mapping[str, Price], default_price: Price | None = None) -> Price | None:
    if tool_name in prices:
        return prices[tool_name]
    return default_price


def requirements_for(config: X402Config, price: Price) -> PaymentRequirements:
    """The ``exact`` payment requirement for ``price`` under ``config``.

    Raises:
        ValueError: The price is malformed, zero, or money on a network with no
            default asset.
    """
    amount = _asset_amount(price, config.network)
    if int(amount.amount) == 0:
        raise ValueError(f"A price must be more than zero, got {price!r}; leave a free tool out of prices instead")
    return PaymentRequirements(
        scheme=SCHEME,
        network=config.network,
        asset=amount.asset,
        amount=amount.amount,
        pay_to=config.pay_to,
        max_timeout_seconds=config.max_timeout_seconds,
        extra=dict(amount.extra or {}),
    )


def _asset_amount(price: Price, network: str) -> AssetAmount:
    if isinstance(price, Mapping):
        asset = price.get("asset")
        amount = price.get("amount")
        if not isinstance(asset, str) or not asset:
            raise ValueError(f"An explicit price needs a non-empty 'asset', got {price!r}")
        if not isinstance(amount, str) or not amount.isdigit():
            raise ValueError(
                f"An explicit price needs 'amount' as a whole number in the asset's smallest unit, got {price!r}"
            )
        return AssetAmount(amount=amount, asset=asset, extra=dict(price.get("extra") or {}))
    if network.startswith("eip155:"):
        # x402 leaves this constructor unannotated; ``parse_price`` itself is typed.
        return ExactEvmServerScheme().parse_price(price, network)  # type: ignore[no-untyped-call]
    raise ValueError(
        f"A money price like {price!r} needs a default asset for {network}, which AG2 knows only for EVM "
        "(eip155:*) networks. Give the price as {'asset': ..., 'amount': ...} instead."
    )
