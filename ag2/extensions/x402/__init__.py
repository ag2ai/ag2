# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Opt-in x402 payments for AG2 servers.

The shared configuration lives here; each server boundary prices and speaks its
own wire format (MCP: :mod:`ag2.extensions.x402.mcp`).
"""

from ag2.exceptions import missing_additional_dependency

from .config import X402Config

try:
    from .gate import Facilitator, PaymentGuard
    from .pricing import Price
except ImportError as e:
    Facilitator = missing_additional_dependency("Facilitator", "x402[httpx,evm]>=2.31.0,<3", e)  # type: ignore[misc]
    PaymentGuard = missing_additional_dependency("PaymentGuard", "x402[httpx,evm]>=2.31.0,<3", e)  # type: ignore[misc]
    Price = missing_additional_dependency("Price", "x402[httpx,evm]>=2.31.0,<3", e)  # type: ignore[misc]

__all__ = (
    "Facilitator",
    "PaymentGuard",
    "Price",
    "X402Config",
)
