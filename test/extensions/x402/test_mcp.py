# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from typing import Any

import pytest
from dirty_equals import IsPartialDict, IsStr
from mcp.types import CallToolResult, TextContent
from x402.schemas import PaymentPayload, PaymentRequirements, ResourceInfo

from ag2.extensions.x402 import Price, X402Config
from ag2.extensions.x402.gate import PAYMENT_REQUIRED
from ag2.extensions.x402.mcp import PAYMENT_META_KEY, PAYMENT_RESPONSE_META_KEY, mcp_x402
from ag2.extensions.x402.pricing import requirements_for
from ag2.extensions.x402.testing import FAKE_PAYER, FakeFacilitator, fake_payment
from ag2.mcp import MCPFunctionTool, MCPServer
from ag2.mcp.testing import connect, connect_modern
from ag2.mcp.tools import ToolContext

from ...mcp._helpers import asking_agent, declares_elicitation, greeter, text_of

CONFIG = X402Config(
    pay_to="0x209693Bc6afc0C5328bA36FaF03C514EF312287C",
    network="eip155:84532",
    facilitator_url="https://facilitator.invalid",
)
PRICES: dict[str, Price] = {"report": "$0.05", "summary": "$0.05", "broken": "$0.05", "slow": "$0.05"}
REPORT = requirements_for(CONFIG, "$0.05")
DEFAULT = requirements_for(CONFIG, "$0.01")


class _Tools:
    """The served tools, recording which ran."""

    def __init__(self) -> None:
        self.runs: list[str] = []
        self.slow_entered = asyncio.Event()
        self.slow_release = asyncio.Event()

    async def report(self, args: dict[str, Any], _ctx: ToolContext) -> TextContent:
        self.runs.append("report")
        return TextContent(type="text", text="the report")

    async def summary(self, args: dict[str, Any], _ctx: ToolContext) -> TextContent:
        self.runs.append("summary")
        return TextContent(type="text", text="the summary")

    async def add(self, args: dict[str, Any], _ctx: ToolContext) -> TextContent:
        self.runs.append("add")
        return TextContent(type="text", text="3")

    async def broken(self, args: dict[str, Any], _ctx: ToolContext) -> TextContent:
        self.runs.append("broken")
        raise RuntimeError("the tool broke")

    async def slow(self, args: dict[str, Any], _ctx: ToolContext) -> TextContent:
        self.runs.append("slow")
        self.slow_entered.set()
        await self.slow_release.wait()
        return TextContent(type="text", text="slow report")

    def served(self) -> list[MCPFunctionTool]:
        return [
            MCPFunctionTool(name, f"The {name} tool", getattr(self, name))
            for name in ("report", "summary", "add", "broken", "slow")
        ]


def _server(tools: _Tools, facilitator: FakeFacilitator, *, default_price: Price | None = None) -> MCPServer:
    return MCPServer(
        greeter(),
        tools=tools.served(),
        middleware=[mcp_x402(CONFIG, prices=PRICES, default_price=default_price, facilitator=facilitator)],
    )


def _paying(payment: PaymentPayload) -> dict[str, Any]:
    return {PAYMENT_META_KEY: payment.model_dump(by_alias=True, exclude_none=True)}


def _for_tool(payment: PaymentPayload, tool_name: str) -> PaymentPayload:
    return payment.model_copy(update={"resource": ResourceInfo(url=f"mcp://tool/{tool_name}")})


def _challenge(tool_name: str, requirements: PaymentRequirements, error: str) -> dict[str, Any]:
    return {
        "x402Version": 2,
        "error": error,
        "resource": {"url": f"mcp://tool/{tool_name}"},
        "accepts": [requirements.model_dump(by_alias=True, exclude_none=True)],
    }


def _assert_challenge(result: CallToolResult, tool_name: str, requirements: PaymentRequirements, error: str) -> None:
    """The x402 MCP challenge: ``isError``, and ``PaymentRequired`` in both places."""
    expected = _challenge(tool_name, requirements, error)
    assert result.is_error is True
    assert result.structured_content == expected
    assert json.loads(text_of(result)) == expected
    assert PAYMENT_RESPONSE_META_KEY not in (result.meta or {})


@pytest.mark.asyncio
class TestMcpX402:
    async def test_a_free_tool_runs_without_payment(self) -> None:
        tools = _Tools()

        async with connect(_server(tools, FakeFacilitator(["fake-payment"]))) as session:
            result = await session.call_tool("add", {})

        assert (result.is_error, text_of(result), result.meta) == (False, "3", None)
        assert tools.runs == ["add"]

    async def test_a_priced_tool_without_payment_is_challenged_and_does_not_run(self) -> None:
        tools = _Tools()

        async with connect(_server(tools, FakeFacilitator(["fake-payment"]))) as session:
            result = await session.call_tool("report", {})

        _assert_challenge(result, "report", REPORT, PAYMENT_REQUIRED)
        assert tools.runs == []

    async def test_an_invalid_payment_is_challenged_and_does_not_run(self) -> None:
        tools = _Tools()
        facilitator = FakeFacilitator(["fake-payment"])

        async with connect(_server(tools, facilitator)) as session:
            result = await session.call_tool("report", {}, meta=_paying(fake_payment(REPORT, signature="forged")))

        _assert_challenge(result, "report", REPORT, "Payment verification failed: invalid_signature")
        assert (tools.runs, facilitator.settled) == ([], [])

    async def test_a_malformed_payment_is_challenged_and_does_not_run(self) -> None:
        tools = _Tools()

        async with connect(_server(tools, FakeFacilitator(["fake-payment"]))) as session:
            result = await session.call_tool("report", {}, meta={PAYMENT_META_KEY: {"not": "a payment"}})

        _assert_challenge(result, "report", REPORT, "The x402/payment value is not a valid payment")
        assert tools.runs == []

    async def test_a_valid_payment_runs_the_tool_and_returns_a_receipt(self) -> None:
        tools = _Tools()
        facilitator = FakeFacilitator(["fake-payment"])
        payment = _for_tool(fake_payment(REPORT), "report")

        async with connect(_server(tools, facilitator)) as session:
            result = await session.call_tool("report", {}, meta=_paying(payment))

        assert (result.is_error, text_of(result)) == (False, "the report")
        assert result.meta == {
            PAYMENT_RESPONSE_META_KEY: IsPartialDict({
                "success": True,
                "network": CONFIG.network,
                "payer": FAKE_PAYER,
                "transaction": IsStr(regex=r"0x[0-9a-f]+"),
            })
        }
        assert (tools.runs, facilitator.settled) == (["report"], [payment])

    async def test_a_failing_tool_is_not_charged(self) -> None:
        tools = _Tools()
        facilitator = FakeFacilitator(["fake-payment"])

        async with connect(_server(tools, facilitator)) as session:
            result = await session.call_tool("broken", {}, meta=_paying(fake_payment(REPORT)))

        assert (result.is_error, text_of(result)) == (True, "the tool broke")
        assert PAYMENT_RESPONSE_META_KEY not in (result.meta or {})
        assert (tools.runs, facilitator.settled) == (["broken"], [])

    async def test_a_failed_settlement_withholds_the_result(self) -> None:
        tools = _Tools()

        async with connect(_server(tools, FakeFacilitator(["fake-payment"], settle_fails=True))) as session:
            result = await session.call_tool("report", {}, meta=_paying(fake_payment(REPORT)))

        _assert_challenge(result, "report", REPORT, "Settlement failed: settlement_failed")
        assert "the report" not in text_of(result)
        assert tools.runs == ["report"]

    async def test_the_same_payment_twice_concurrently_runs_and_charges_once(self) -> None:
        tools = _Tools()
        facilitator = FakeFacilitator(["fake-payment"])
        meta = _paying(fake_payment(REPORT))

        async with connect(_server(tools, facilitator)) as session:
            first = asyncio.create_task(session.call_tool("slow", {}, meta=meta))
            await tools.slow_entered.wait()
            second = await session.call_tool("slow", {}, meta=meta)
            tools.slow_release.set()
            first_result = await first

        _assert_challenge(second, "slow", REPORT, "This payment has already been used")
        assert (first_result.is_error, text_of(first_result)) == (False, "slow report")
        assert (tools.runs, len(facilitator.settled)) == (["slow"], 1)

    async def test_a_payment_for_one_tool_does_not_unlock_another_at_the_same_price(self) -> None:
        tools = _Tools()
        facilitator = FakeFacilitator(["fake-payment"])

        async with connect(_server(tools, facilitator)) as session:
            result = await session.call_tool("summary", {}, meta=_paying(_for_tool(fake_payment(REPORT), "report")))

        _assert_challenge(result, "summary", REPORT, "The payment is for a different tool")
        assert (tools.runs, facilitator.verified) == ([], [])

    async def test_a_payment_for_another_price_does_not_unlock_the_tool(self) -> None:
        tools = _Tools()
        cheaper = REPORT.model_copy(update={"amount": "1"})

        async with connect(_server(tools, FakeFacilitator(["fake-payment"]))) as session:
            result = await session.call_tool("report", {}, meta=_paying(fake_payment(cheaper)))

        _assert_challenge(result, "report", REPORT, "The payment does not match this operation's requirements")
        assert tools.runs == []

    async def test_a_paid_tool_that_pauses_is_stopped_and_not_charged(self) -> None:
        facilitator = FakeFacilitator(["fake-payment"])
        server = MCPServer(
            asking_agent(), middleware=[mcp_x402(CONFIG, prices={"ask": "$0.05"}, facilitator=facilitator)]
        )

        async with connect_modern(server, elicitation_callback=declares_elicitation) as session:
            result = await session.call_tool("ask", {"message": "go"}, meta=_paying(fake_payment(REPORT)))

        assert isinstance(result, CallToolResult)
        assert result.is_error is True
        assert "you were not charged" in text_of(result)
        assert facilitator.settled == []

    async def test_an_unlisted_tool_is_free_without_a_default_price(self) -> None:
        tools = _Tools()

        async with connect(_server(tools, FakeFacilitator(["fake-payment"]))) as session:
            agent_reply = await session.call_tool("ask", {"message": "hi"})
            add = await session.call_tool("add", {})

        assert (agent_reply.is_error, add.is_error) == (False, False)

    async def test_an_unlisted_tool_pays_the_default_price_when_one_is_set(self) -> None:
        tools = _Tools()
        facilitator = FakeFacilitator(["fake-payment"])

        async with connect(_server(tools, facilitator, default_price="$0.01")) as session:
            unpaid = await session.call_tool("add", {})
            paid = await session.call_tool("add", {}, meta=_paying(fake_payment(DEFAULT)))

        _assert_challenge(unpaid, "add", DEFAULT, PAYMENT_REQUIRED)
        assert (paid.is_error, text_of(paid)) == (False, "3")
        assert tools.runs == ["add"]

    async def test_a_listed_price_wins_over_the_default(self) -> None:
        tools = _Tools()

        async with connect(_server(tools, FakeFacilitator(["fake-payment"]), default_price="$0.01")) as session:
            result = await session.call_tool("report", {})

        _assert_challenge(result, "report", REPORT, PAYMENT_REQUIRED)

    async def test_discovery_stays_free(self) -> None:
        facilitator = FakeFacilitator(["fake-payment"])

        async with connect(_server(_Tools(), facilitator, default_price="$0.01")) as session:
            listed = await session.list_tools()

        assert [tool.name for tool in listed.tools] == ["ask", "report", "summary", "add", "broken", "slow"]
        assert facilitator.verified == []

    async def test_a_server_without_x402_is_unchanged(self) -> None:
        tools = _Tools()
        server = MCPServer(greeter(), tools=tools.served())

        async with connect(server) as session:
            result = await session.call_tool("report", {}, meta=_paying(fake_payment(REPORT)))

        assert (result.is_error, text_of(result), result.meta) == (False, "the report", None)
        assert tools.runs == ["report"]


def test_a_bad_price_fails_when_the_server_is_built() -> None:
    with pytest.raises(ValueError, match="more than zero"):
        mcp_x402(CONFIG, prices={"report": "$0"})
