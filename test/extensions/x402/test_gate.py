# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from x402.schemas import PaymentPayload, PaymentRequirements, ResourceInfo, SettleResponse, VerifyResponse

from ag2.extensions.x402.gate import (
    PAYMENT_REQUIRED,
    Challenge,
    Charged,
    Free,
    NotCharged,
    Outcome,
    PaymentGuard,
    SettlementFailed,
    check,
    handle_call,
    payment_key,
)
from ag2.extensions.x402.testing import FakeFacilitator, fake_payment

REPORT = PaymentRequirements(
    scheme="exact",
    network="eip155:84532",
    asset="0x036CbD53842c5426634e7929541eC2318f3dCF7e",
    amount="50000",
    pay_to="0x209693Bc6afc0C5328bA36FaF03C514EF312287C",
    max_timeout_seconds=60,
    extra={"name": "USDC", "version": "2"},
)


def test_free_tool_passes():
    assert check("add", {"report": "$0.05"}, None) == "free"


def test_paid_call_goes_to_verify():
    assert check("report", {"report": "$0.05"}, fake_payment(REPORT)) == "verify"


def test_paid_call_without_payment_fails():
    assert check("report", {"report": "$0.05"}, None) == "payment_required"


class _Tool:
    """A tool that counts its runs and returns ``(ok, text)``."""

    def __init__(self, *, ok: bool = True) -> None:
        self.ok = ok
        self.runs = 0

    async def __call__(self) -> tuple[bool, str]:
        self.runs += 1
        return (self.ok, "report")


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _VerifyRaises(FakeFacilitator):
    async def verify(self, payload: PaymentPayload, requirements: PaymentRequirements) -> VerifyResponse:
        raise ConnectionError("facilitator unreachable")


class _SettleRaises(FakeFacilitator):
    async def settle(self, payload: PaymentPayload, requirements: PaymentRequirements) -> SettleResponse:
        raise ConnectionError("facilitator unreachable")


def _delivered(result: tuple[bool, str]) -> bool:
    return result[0]


async def _call(
    tool: _Tool,
    payment: PaymentPayload | None,
    *,
    facilitator: FakeFacilitator | None = None,
    guard: PaymentGuard | None = None,
    requirements: PaymentRequirements | None = REPORT,
) -> Outcome[tuple[bool, str]]:
    return await handle_call(
        requirements=requirements,
        payment=payment,
        facilitator=facilitator if facilitator is not None else FakeFacilitator(["fake-payment"]),
        guard=guard if guard is not None else PaymentGuard(),
        run_tool=tool,
        delivered=_delivered,
    )


@pytest.mark.asyncio
class TestHandleCall:
    async def test_a_free_call_runs_without_payment(self) -> None:
        tool = _Tool()

        outcome = await _call(tool, None, requirements=None)

        assert outcome == Free((True, "report"))
        assert tool.runs == 1

    async def test_unpaid_call_does_not_run_the_tool(self) -> None:
        tool = _Tool()

        outcome = await _call(tool, None)

        assert outcome == Challenge(PAYMENT_REQUIRED)
        assert tool.runs == 0

    async def test_an_invalid_payment_does_not_run_the_tool(self) -> None:
        tool = _Tool()
        facilitator = FakeFacilitator(["fake-payment"])

        outcome = await _call(tool, fake_payment(REPORT, signature="forged"), facilitator=facilitator)

        assert outcome == Challenge("Payment verification failed: invalid_signature")
        assert (tool.runs, facilitator.settled) == (0, [])

    async def test_a_payment_for_other_requirements_is_refused_before_verify(self) -> None:
        tool = _Tool()
        facilitator = FakeFacilitator(["fake-payment"])
        cheaper = REPORT.model_copy(update={"amount": "1"})

        outcome = await _call(tool, fake_payment(cheaper), facilitator=facilitator)

        assert outcome == Challenge("The payment does not match this operation's requirements")
        assert (tool.runs, facilitator.verified) == (0, [])

    async def test_an_unsupported_x402_version_is_refused(self) -> None:
        tool = _Tool()
        payment = fake_payment(REPORT).model_copy(update={"x402_version": 1})

        outcome = await _call(tool, payment)

        assert isinstance(outcome, Challenge)
        assert "Unsupported x402 version 1" in outcome.reason
        assert tool.runs == 0

    async def test_a_valid_payment_runs_the_tool_and_settles(self) -> None:
        tool = _Tool()
        facilitator = FakeFacilitator(["fake-payment"])
        payment = fake_payment(REPORT)

        outcome = await _call(tool, payment, facilitator=facilitator)

        assert isinstance(outcome, Charged)
        assert (outcome.result, outcome.settlement.success) == ((True, "report"), True)
        assert (tool.runs, facilitator.settled) == (1, [payment])

    async def test_failed_tool_is_not_charged(self) -> None:
        tool = _Tool(ok=False)
        facilitator = FakeFacilitator(["fake-payment"])

        outcome = await _call(tool, fake_payment(REPORT), facilitator=facilitator)

        assert outcome == NotCharged((False, "report"))
        assert facilitator.settled == []

    async def test_a_payment_not_charged_can_be_retried(self) -> None:
        guard = PaymentGuard()
        facilitator = FakeFacilitator(["fake-payment"])
        payment = fake_payment(REPORT)

        await _call(_Tool(ok=False), payment, facilitator=facilitator, guard=guard)
        outcome = await _call(_Tool(), payment, facilitator=facilitator, guard=guard)

        assert isinstance(outcome, Charged)
        assert facilitator.settled == [payment]

    async def test_a_failed_settlement_withholds_the_result(self) -> None:
        facilitator = FakeFacilitator(["fake-payment"], settle_fails=True)

        outcome = await _call(_Tool(), fake_payment(REPORT), facilitator=facilitator)

        assert outcome == SettlementFailed("Settlement failed: settlement_failed")

    async def test_a_raising_settlement_withholds_the_result(self) -> None:
        outcome = await _call(_Tool(), fake_payment(REPORT), facilitator=_SettleRaises(["fake-payment"]))

        assert outcome == SettlementFailed("Settlement failed")

    async def test_a_payment_whose_settlement_failed_cannot_run_the_tool_again(self) -> None:
        guard = PaymentGuard()
        tool = _Tool()
        facilitator = FakeFacilitator(["fake-payment"], settle_fails=True)
        payment = fake_payment(REPORT)

        await _call(tool, payment, facilitator=facilitator, guard=guard)
        facilitator.settle_fails = False
        outcome = await _call(tool, payment, facilitator=facilitator, guard=guard)

        assert outcome == Challenge("This payment has already been used")
        assert (tool.runs, facilitator.settled) == (1, [])

    async def test_an_unreachable_facilitator_does_not_run_the_tool(self) -> None:
        tool = _Tool()
        guard = PaymentGuard()
        payment = fake_payment(REPORT)

        outcome = await _call(tool, payment, facilitator=_VerifyRaises(["fake-payment"]), guard=guard)

        assert outcome == Challenge("The payment could not be verified")
        assert tool.runs == 0
        assert guard.reserve(payment_key(payment)) is True

    async def test_a_raising_tool_is_not_charged_and_frees_the_payment(self) -> None:
        guard = PaymentGuard()
        facilitator = FakeFacilitator(["fake-payment"])
        payment = fake_payment(REPORT)

        async def boom() -> tuple[bool, str]:
            raise RuntimeError("tool broke")

        with pytest.raises(RuntimeError, match="tool broke"):
            await handle_call(
                requirements=REPORT,
                payment=payment,
                facilitator=facilitator,
                guard=guard,
                run_tool=boom,
                delivered=_delivered,
            )

        assert facilitator.settled == []
        assert guard.reserve(payment_key(payment)) is True

    async def test_the_same_payment_cannot_run_twice(self) -> None:
        guard = PaymentGuard()
        tool = _Tool()
        facilitator = FakeFacilitator(["fake-payment"])
        payment = fake_payment(REPORT)

        await _call(tool, payment, facilitator=facilitator, guard=guard)
        outcome = await _call(tool, payment, facilitator=facilitator, guard=guard)

        assert outcome == Challenge("This payment has already been used")
        assert (tool.runs, facilitator.settled) == (1, [payment])

    async def test_the_same_payment_twice_concurrently_runs_once(self) -> None:
        guard = PaymentGuard()
        facilitator = FakeFacilitator(["fake-payment"])
        payment = fake_payment(REPORT)
        release = asyncio.Event()
        runs: list[str] = []

        async def slow_tool() -> tuple[bool, str]:
            runs.append("run")
            await release.wait()
            return (True, "report")

        async def submit() -> Outcome[tuple[bool, str]]:
            return await handle_call(
                requirements=REPORT,
                payment=payment,
                facilitator=facilitator,
                guard=guard,
                run_tool=slow_tool,
                delivered=_delivered,
            )

        first = asyncio.create_task(submit())
        second = asyncio.create_task(submit())
        await asyncio.sleep(0)
        release.set()
        outcomes = await asyncio.gather(first, second)

        assert sorted(type(o).__name__ for o in outcomes) == ["Challenge", "Charged"]
        assert (runs, facilitator.settled) == (["run"], [payment])

    async def test_a_reused_nonce_is_refused_even_with_a_different_signature(self) -> None:
        guard = PaymentGuard()
        tool = _Tool()
        facilitator = FakeFacilitator(["fake-payment", "other-signature"])

        await _call(tool, fake_payment(REPORT, nonce="0xabc"), facilitator=facilitator, guard=guard)
        outcome = await _call(
            tool, fake_payment(REPORT, nonce="0xabc", signature="other-signature"), facilitator=facilitator, guard=guard
        )

        assert outcome == Challenge("This payment has already been used")
        assert tool.runs == 1

    async def test_a_reused_nonce_for_another_asset_is_not_a_replay(self) -> None:
        guard = PaymentGuard()
        tool = _Tool()
        other_asset = REPORT.model_copy(update={"asset": "0x0000000000000000000000000000000000000001"})

        await _call(tool, fake_payment(REPORT, nonce="0xabc"), guard=guard)
        outcome = await _call(tool, fake_payment(other_asset, nonce="0xabc"), guard=guard, requirements=other_asset)

        assert isinstance(outcome, Charged)
        assert tool.runs == 2

    async def test_without_a_nonce_the_signed_payload_is_the_key(self) -> None:
        guard = PaymentGuard()
        tool = _Tool()
        payment = fake_payment(REPORT, include_nonce=False)
        # ``resource`` is not signed, so changing it must not make a new payment.
        redressed = payment.model_copy(update={"resource": ResourceInfo(url="mcp://tool/other")})

        await _call(tool, payment, guard=guard)
        outcome = await _call(tool, redressed, guard=guard)

        assert outcome == Challenge("This payment has already been used")
        assert tool.runs == 1


SCOPE = f"{REPORT.network}|{REPORT.asset}"


class TestPaymentKey:
    def test_it_is_the_nonce_when_there_is_one(self) -> None:
        assert payment_key(fake_payment(REPORT, nonce="0xabc")) == f"nonce|{SCOPE}|0xabc"

    def test_a_hex_nonce_is_matched_in_either_case(self) -> None:
        assert payment_key(fake_payment(REPORT, nonce="0xABC")) == payment_key(fake_payment(REPORT, nonce="0xabc"))

    def test_a_non_hex_nonce_keeps_its_case(self) -> None:
        assert payment_key(fake_payment(REPORT, nonce="AbC")) == f"nonce|{SCOPE}|AbC"

    def test_it_falls_back_to_a_hash_of_the_signed_payload(self) -> None:
        first = payment_key(fake_payment(REPORT, include_nonce=False))
        other = payment_key(fake_payment(REPORT, include_nonce=False, signature="different"))

        assert first.startswith(f"sha256|{SCOPE}|")
        assert first != other

    @pytest.mark.parametrize(
        "change", [{"network": "eip155:8453"}, {"asset": "0x0000000000000000000000000000000000000001"}]
    )
    def test_the_same_nonce_on_another_network_or_asset_is_another_payment(self, change: dict[str, str]) -> None:
        elsewhere = REPORT.model_copy(update=change)

        assert payment_key(fake_payment(REPORT, nonce="0xabc")) != payment_key(fake_payment(elsewhere, nonce="0xabc"))


class TestPaymentGuard:
    def test_a_reserved_key_is_refused_until_released(self) -> None:
        guard = PaymentGuard()

        assert guard.reserve("k") is True
        assert guard.reserve("k") is False
        guard.release("k")
        assert guard.reserve("k") is True

    def test_a_consumed_key_is_refused_until_its_retention_ends(self) -> None:
        clock = _Clock()
        guard = PaymentGuard(retention_seconds=10, clock=clock)
        guard.reserve("k")
        guard.consume("k")

        clock.now = 9.0
        assert guard.reserve("k") is False
        clock.now = 10.5
        assert guard.reserve("k") is True

    def test_the_oldest_consumed_key_is_dropped_past_the_cap(self) -> None:
        guard = PaymentGuard(max_consumed=2)
        for key in ("a", "b", "c"):
            guard.reserve(key)
            guard.consume(key)

        assert [guard.reserve(key) for key in ("a", "b", "c")] == [True, False, False]
