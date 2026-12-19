# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from ag2.extensions.x402.pricing import price_for


class Facilitator(Protocol):
    def verify(self, payment: str) -> bool: ...

    def settle(self, payment: str) -> bool: ...


def check(tool_name: str, prices: Mapping[str, str], payment: str | None, default_price: str | None = None) -> str:
    price = price_for(tool_name, prices, default_price)
    if price is None:
        return "free"
    if payment is None:
        return "payment_required"
    return "verify"


def handle_call(
    tool_name: str,
    prices: Mapping[str, str],
    payment: str | None,
    facilitator: Facilitator,
    run_tool: Callable[[], dict[str, Any]],
    default_price: str | None = None,
) -> dict[str, Any]:
    decision = check(tool_name, prices, payment, default_price)
    if decision == "free":
        return run_tool()
    if decision == "payment_required":
        return {"is_error": True, "text": "payment required"}
    assert payment is not None  # check() returned "verify", so a payment was given
    if not facilitator.verify(payment):
        return {"is_error": True, "text": "invalid payment"}
    result = run_tool()
    if result["is_error"]:
        return result
    facilitator.settle(payment)
    return result
