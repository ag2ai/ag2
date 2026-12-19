# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""The payment rules, independent of any wire format.

:func:`handle_call` decides whether a call may run and whether it is charged; a
transport adapter (see :mod:`ag2.extensions.x402.mcp`) turns its outcome into that
protocol's messages. The rules:

- no valid payment, no run;
- a result the adapter does not count as delivered (a failed tool, a paused one) is
  not settled;
- a failed settlement is reported instead of the result;
- a payment runs paid work at most once, concurrent submissions included.
"""

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from x402.schemas import PaymentPayload, PaymentRequirements, SettleResponse, VerifyResponse

from ag2.extensions.x402.pricing import Price, price_for

logger = logging.getLogger(__name__)

# The x402 protocol version this package speaks.
X402_VERSION = 2

# The challenge text the x402 MCP transport spec uses for a missing payment.
PAYMENT_REQUIRED = "Payment required to access this resource"

T = TypeVar("T")


class Facilitator(Protocol):
    """Verifies and settles payments. ``x402.http.HTTPFacilitatorClient`` satisfies it."""

    async def verify(self, payload: PaymentPayload, requirements: PaymentRequirements) -> VerifyResponse: ...

    async def settle(self, payload: PaymentPayload, requirements: PaymentRequirements) -> SettleResponse: ...


def check(
    tool_name: str, prices: Mapping[str, Price], payment: PaymentPayload | None, default_price: Price | None = None
) -> str:
    price = price_for(tool_name, prices, default_price)
    if price is None:
        return "free"
    if payment is None:
        return "payment_required"
    return "verify"


def payment_key(payment: PaymentPayload) -> str:
    """What identifies ``payment`` for replay protection.

    Scoped by the network and asset paid in, since a nonce is unique only within
    one token on one chain. Within that scope: the authorization's nonce when the
    scheme carries one (EVM ``exact`` does), so the same signed authorization is
    recognised however the rest of the message is dressed; otherwise a hash of the
    signed ``payload`` only, since the ``resource`` and ``extensions`` fields are
    not signed and a replay could change them freely.

    The parts are joined with ``|``, which CAIP-2 ids and asset ids do not use
    (``:`` is part of every network id).
    """
    scope = f"{payment.accepted.network}|{payment.accepted.asset}"
    authorization = payment.payload.get("authorization")
    if isinstance(authorization, Mapping):
        nonce = authorization.get("nonce")
        if isinstance(nonce, str) and nonce:
            # Hex nonces name the same value in either case; other encodings may be
            # case-sensitive, so only hex is folded.
            return f"nonce|{scope}|{nonce.lower() if nonce.startswith('0x') else nonce}"
    canonical = json.dumps(payment.payload, sort_keys=True, separators=(",", ":"))
    return f"sha256|{scope}|{hashlib.sha256(canonical.encode()).hexdigest()}"


class PaymentGuard:
    """In-memory replay protection for one process.

    A key is *reserved* while a call uses it, so a concurrent submission of the same
    payment is refused. It is then either *released* (the call ended without
    delivering, so the payment may be retried) or *consumed* (paid work ran, so the
    payment is refused from then on, for ``retention_seconds``).

    Consumed keys are kept at most ``max_consumed`` at a time, the oldest dropped
    first. Deployments with several workers need a shared store instead.
    """

    __slots__ = ("_retention", "_max_consumed", "_clock", "_lock", "_in_flight", "_consumed")

    def __init__(
        self,
        *,
        retention_seconds: float = 86_400.0,
        max_consumed: int = 100_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._retention = retention_seconds
        self._max_consumed = max_consumed
        self._clock = clock
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._consumed: OrderedDict[str, float] = OrderedDict()

    def reserve(self, key: str) -> bool:
        """Claim ``key`` for one call; ``False`` if it is in use or already consumed."""
        with self._lock:
            self._expire()
            if key in self._in_flight or key in self._consumed:
                return False
            self._in_flight.add(key)
            return True

    def release(self, key: str) -> None:
        """Give ``key`` back: the call it was reserved for delivered nothing."""
        with self._lock:
            self._in_flight.discard(key)

    def consume(self, key: str) -> None:
        """Retire ``key``: paid work ran under it."""
        with self._lock:
            self._in_flight.discard(key)
            self._consumed[key] = self._clock()
            self._consumed.move_to_end(key)
            while len(self._consumed) > self._max_consumed:
                self._consumed.popitem(last=False)

    def _expire(self) -> None:
        cutoff = self._clock() - self._retention
        while self._consumed:
            key, at = next(iter(self._consumed.items()))
            if at > cutoff:
                return
            del self._consumed[key]


@dataclass(frozen=True, slots=True)
class Free(Generic[T]):
    """The call is not priced; it ran."""

    result: T


@dataclass(frozen=True, slots=True)
class Challenge:
    """The call was refused before running: no payment, or not one that pays for it."""

    reason: str


@dataclass(frozen=True, slots=True)
class NotCharged(Generic[T]):
    """The call ran but did not deliver, so the payment was not settled."""

    result: T


@dataclass(frozen=True, slots=True)
class SettlementFailed:
    """The call ran, but the payment did not settle; the result must be withheld."""

    reason: str


@dataclass(frozen=True, slots=True)
class Charged(Generic[T]):
    """The call ran and the payment settled."""

    result: T
    settlement: SettleResponse


Outcome = Free[T] | Challenge | NotCharged[T] | SettlementFailed | Charged[T]


async def handle_call(
    *,
    requirements: PaymentRequirements | None,
    payment: PaymentPayload | None,
    facilitator: Facilitator,
    guard: PaymentGuard,
    run_tool: Callable[[], Awaitable[T]],
    delivered: Callable[[T], bool],
) -> "Outcome[T]":
    """Run a call under the payment rules.

    Args:
        requirements: What the call costs, or ``None`` when it is free.
        payment: What the client sent, or ``None``.
        facilitator: Verifies and settles the payment.
        guard: Refuses a payment already used or in use.
        run_tool: Runs the call. An exception from it propagates, uncharged.
        delivered: Whether a result counts as delivered work. Only a delivered
            result is settled.
    """
    if requirements is None:
        return Free(await run_tool())
    if payment is None:
        return Challenge(PAYMENT_REQUIRED)
    if payment.x402_version != X402_VERSION:
        return Challenge(f"Unsupported x402 version {payment.x402_version}; this server accepts {X402_VERSION}")
    if payment.accepted != requirements:
        return Challenge("The payment does not match this operation's requirements")
    key = payment_key(payment)
    if not guard.reserve(key):
        return Challenge("This payment has already been used")
    consumed = False
    try:
        try:
            verification = await facilitator.verify(payment, requirements)
        except Exception:
            logger.exception("x402: the facilitator could not verify a payment")
            return Challenge("The payment could not be verified")
        if not verification.is_valid:
            detail = verification.invalid_message or verification.invalid_reason or "invalid payment"
            return Challenge(f"Payment verification failed: {detail}")
        result = await run_tool()
        if not delivered(result):
            return NotCharged(result)
        # The work is done, so this payment must never run it again, whatever the
        # settlement says: a failed or unknown settlement still retires it.
        consumed = True
        try:
            settlement = await facilitator.settle(payment, requirements)
        except Exception:
            logger.exception("x402: the facilitator could not settle a payment")
            return SettlementFailed("Settlement failed")
        if not settlement.success:
            detail = settlement.error_message or settlement.error_reason or "unknown error"
            return SettlementFailed(f"Settlement failed: {detail}")
        return Charged(result, settlement)
    finally:
        if consumed:
            guard.consume(key)
        else:
            guard.release(key)
