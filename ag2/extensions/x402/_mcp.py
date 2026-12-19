# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""x402 payments for MCP tools, over the x402 v2 MCP transport.

Wire format (``specs/transports-v2/mcp.md`` in the x402 repository):

- the client sends its payment in ``params._meta["x402/payment"]``;
- a missing, invalid or unusable payment is answered with a tool result that has
  ``isError: true`` and the ``PaymentRequired`` object both as
  ``structuredContent`` and, JSON-encoded, as ``content[0].text``;
- a paid result carries the settlement in ``_meta["x402/payment-response"]``;
- a failed settlement is answered like a missing payment, without the tool's
  content.
"""

import json
from collections.abc import Mapping
from functools import partial

from mcp.types import CallToolResult, TextContent
from pydantic import ValidationError
from x402.http import FacilitatorConfig, HTTPFacilitatorClient
from x402.schemas import PaymentPayload, PaymentRequired, PaymentRequirements, ResourceInfo

from ag2.extensions.x402.config import X402Config
from ag2.extensions.x402.gate import (
    X402_VERSION,
    Challenge,
    Charged,
    Facilitator,
    Free,
    NotCharged,
    PaymentGuard,
    SettlementFailed,
    handle_call,
)
from ag2.extensions.x402.pricing import Price, requirements_for
from ag2.mcp.middleware import CallNextTool, ToolCall, ToolCallMiddleware, ToolCallResult

# Where a request carries its payment, and where a result carries its receipt.
PAYMENT_META_KEY = "x402/payment"
PAYMENT_RESPONSE_META_KEY = "x402/payment-response"

PAUSED_NOT_SUPPORTED = (
    "This paid tool asked for more input, which paid tools do not support yet. "
    "The call was stopped and you were not charged."
)


def mcp_x402(
    config: X402Config,
    prices: Mapping[str, Price],
    default_price: Price | None = None,
    *,
    facilitator: Facilitator | None = None,
) -> ToolCallMiddleware:
    """Charge for MCP tools with x402: pass the result to ``MCPServer(middleware=[...])``.

    Only ``tools/call`` is priced; discovery stays free. Put it **last** in the
    ``middleware`` list, so no middleware after it can change which tool runs.

    Args:
        config: Who is paid, on which network, through which facilitator.
        prices: A price per tool name, such as ``{"report": "$0.05"}``.
        default_price: The price of every tool not in ``prices``. ``None`` (the
            default) leaves them free.
        facilitator: Verifies and settles payments. Defaults to an
            ``x402.http.HTTPFacilitatorClient`` for ``config.facilitator_url``,
            created on the first paid call.

    Raises:
        ValueError: A price is malformed or zero. Checked here, so a bad price
            fails when the server is built rather than on a customer's call.
    """
    return _X402Middleware(
        config,
        {name: requirements_for(config, price) for name, price in prices.items()},
        requirements_for(config, default_price) if default_price is not None else None,
        facilitator,
    )


class _X402Middleware:
    """The ``ToolCallMiddleware`` :func:`mcp_x402` returns."""

    __slots__ = ("_config", "_requirements", "_default", "_facilitator", "_guard")

    def __init__(
        self,
        config: X402Config,
        requirements: dict[str, PaymentRequirements],
        default: PaymentRequirements | None,
        facilitator: Facilitator | None,
    ) -> None:
        self._config = config
        self._requirements = requirements
        self._default = default
        self._facilitator = facilitator
        # One guard per middleware: a payment spent here is refused here, whichever
        # priced tool it is presented to.
        self._guard = PaymentGuard()

    async def __call__(self, call: ToolCall, call_next: CallNextTool) -> ToolCallResult:
        requirements = self._requirements.get(call.name, self._default)
        if requirements is None:
            return await call_next(call)
        try:
            payment = _payment_in(call)
        except ValidationError:
            return _payment_required(call.name, requirements, f"The {PAYMENT_META_KEY} value is not a valid payment")
        if payment is not None and payment.resource is not None and payment.resource.url != _resource_url(call.name):
            # Two tools at one price have identical requirements; the resource is
            # what tells a payment for one from a payment for the other.
            return _payment_required(call.name, requirements, "The payment is for a different tool")
        outcome = await handle_call(
            requirements=requirements,
            payment=payment,
            facilitator=self._get_facilitator(),
            guard=self._guard,
            run_tool=partial(call_next, call),
            delivered=_delivered,
        )
        if isinstance(outcome, (Challenge, SettlementFailed)):
            return _payment_required(call.name, requirements, outcome.reason)
        if isinstance(outcome, Charged):
            assert isinstance(outcome.result, CallToolResult)  # only a CallToolResult is delivered
            receipt = outcome.settlement.model_dump(by_alias=True, exclude_none=True)
            return outcome.result.model_copy(
                update={"meta": {**(outcome.result.meta or {}), PAYMENT_RESPONSE_META_KEY: receipt}}
            )
        if isinstance(outcome, NotCharged) and not isinstance(outcome.result, CallToolResult):
            # A paused call (SEP-2322): resuming it would run paid work with no
            # payment left to settle, so it is stopped here.
            return CallToolResult(content=[TextContent(type="text", text=PAUSED_NOT_SUPPORTED)], is_error=True)
        assert isinstance(outcome, (NotCharged, Free))
        return outcome.result

    def _get_facilitator(self) -> Facilitator:
        if self._facilitator is None:
            self._facilitator = HTTPFacilitatorClient(FacilitatorConfig(url=self._config.facilitator_url))
        return self._facilitator


def _payment_in(call: ToolCall) -> PaymentPayload | None:
    raw = call.meta.get(PAYMENT_META_KEY)
    if raw is None:
        return None
    return PaymentPayload.model_validate(raw)


def _resource_url(tool_name: str) -> str:
    return f"mcp://tool/{tool_name}"


def _delivered(result: ToolCallResult) -> bool:
    return isinstance(result, CallToolResult) and not result.is_error


def _payment_required(tool_name: str, requirements: PaymentRequirements, reason: str) -> CallToolResult:
    challenge = PaymentRequired(
        x402_version=X402_VERSION,
        error=reason,
        resource=ResourceInfo(url=_resource_url(tool_name)),
        accepts=[requirements],
    ).model_dump(by_alias=True, exclude_none=True)
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(challenge, separators=(",", ":")))],
        structured_content=challenge,
        is_error=True,
    )
