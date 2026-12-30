# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated

import pytest
from dirty_equals import IsPartialDataclass

from ag2 import Agent, Inject
from ag2.events import BinaryInput, TextInput, ToolCallEvent, ToolErrorEvent, ToolResult, ToolResultEvent
from ag2.extensions.tealtiger import (
    GovernanceDecision,
    GovernanceMode,
    GovernancePolicy,
    OutputAction,
    TealTigerMiddleware,
)
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import results_sent_to_model

SSN = "123-45-6789"
AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
EMAIL = "ada@example.com"


async def lookup(record: Annotated[object, Inject()]) -> object:
    if isinstance(record, Exception):
        raise record
    return record


async def read_record(governance: TealTigerMiddleware, record: object) -> tuple[ToolCallEvent, ToolResultEvent]:
    request = ToolCallEvent("lookup")
    config = TrackingConfig(TestConfig(request, "Done", raise_tool_errors=False))
    agent = Agent("assistant", config=config, tools=[lookup], middleware=[governance])

    reply = await agent.ask("Look up Ada", dependencies={"record": record})

    assert reply.body == "Done"
    first, follow_up = config.calls
    assert first.input_texts == ("Look up Ada",)
    [result] = results_sent_to_model(follow_up)
    # The model also sees the individual event before the result batch.
    individual = follow_up.messages[-2]
    assert isinstance(individual, ToolResultEvent)
    assert type(individual) is type(result)
    assert individual == result
    assert individual.result == result.result
    return request, result


class TestOutputScanPolicy:
    def test_scanning_nothing_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="must scan something"):
            GovernancePolicy.output_scan(scan_pii=False, scan_secrets=False)

    @pytest.mark.parametrize(
        ("pii", "secret", "error"), [("NUKE", "BLOCK", "pii_action"), ("FLAG", "NUKE", "secret_action")]
    )
    def test_invalid_action_is_rejected(self, pii: str, secret: str, error: str) -> None:
        with pytest.raises(ValueError, match=f"Invalid {error}"):
            GovernancePolicy.output_scan(pii_action=pii, secret_action=secret)

    @pytest.mark.parametrize(
        ("categories", "error"), [(["ssn", "passport"], "Unknown PII category"), ([], "at least one PII category")]
    )
    def test_invalid_categories(self, categories: list[str], error: str) -> None:
        with pytest.raises(ValueError, match=error):
            GovernancePolicy.output_scan(categories=categories)

    def test_defaults_and_enum_actions(self) -> None:
        assert GovernancePolicy.output_scan() == GovernancePolicy(
            "output_scan",
            {
                "scan_pii": True,
                "scan_secrets": True,
                "pii_action": "REDACT",
                "secret_action": "BLOCK",
                "categories": ["ssn", "credit_card", "email", "phone"],
            },
        )
        assert GovernancePolicy.output_scan(pii_action=OutputAction.BLOCK) == GovernancePolicy.output_scan(
            pii_action="BLOCK"
        )


@pytest.mark.asyncio
class TestDeliveredResults:
    @pytest.mark.parametrize(
        ("policy", "mode", "record", "reason"),
        [
            (GovernancePolicy.output_scan(), GovernanceMode.ENFORCE, "Sunny, 22C", "POLICY_ALLOW"),
            (GovernancePolicy.output_scan(), GovernanceMode.ENFORCE, {"id": 1234567890}, "POLICY_ALLOW"),
            (
                GovernancePolicy.output_scan(),
                GovernanceMode.ENFORCE,
                BinaryInput(b"bytes", media_type="application/octet-stream"),
                "POLICY_ALLOW",
            ),
            (GovernancePolicy.output_scan(), GovernanceMode.OBSERVE, SSN, "OBSERVE_PASSTHROUGH"),
            (GovernancePolicy.tool_allowlist(["*"]), GovernanceMode.ENFORCE, SSN, "POLICY_ALLOW"),
        ],
    )
    async def test_unscanned_or_clean_result_has_no_findings(
        self, policy: GovernancePolicy, mode: GovernanceMode, record: object, reason: str
    ) -> None:
        governance = TealTigerMiddleware([policy], mode=mode)

        request, result = await read_record(governance, record)

        assert type(result) is ToolResultEvent
        assert result == ToolResultEvent.from_call(request, record)
        assert governance.decisions == [IsPartialDataclass(action="ALLOW", reason_codes=[reason])]

    @pytest.mark.parametrize(
        ("policy", "record", "expected", "reasons"),
        [
            (
                GovernancePolicy.output_scan(),
                f"Ada SSN {SSN}",
                "Ada SSN [REDACTED:ssn]",
                ["OUTPUT_PII_DETECTED:ssn", "OUTPUT_REDACTED"],
            ),
            (
                GovernancePolicy.output_scan(pii_action="FLAG", scan_secrets=False),
                SSN,
                SSN,
                ["OUTPUT_PII_DETECTED:ssn"],
            ),
            (
                GovernancePolicy.output_scan(scan_pii=False, categories=[], secret_action="REDACT"),
                f"owner {EMAIL} key={AWS_KEY}",
                f"owner {EMAIL} key=[REDACTED:secret]",
                ["OUTPUT_SECRET_DETECTED", "OUTPUT_REDACTED"],
            ),
            (
                GovernancePolicy.output_scan(pii_action="FLAG", secret_action="REDACT"),
                f"ssn {SSN} key={AWS_KEY}",
                f"ssn {SSN} key=[REDACTED:secret]",
                ["OUTPUT_PII_DETECTED:ssn", "OUTPUT_SECRET_DETECTED", "OUTPUT_REDACTED"],
            ),
            (
                GovernancePolicy.output_scan(),
                {"name": "Ada", "ssn": SSN, "records": [(EMAIL, 1234567890), {SSN}]},
                {
                    "name": "Ada",
                    "ssn": "[REDACTED:ssn]",
                    "records": [("[REDACTED:email]", 1234567890), {"[REDACTED:ssn]"}],
                },
                ["OUTPUT_PII_DETECTED:ssn", "OUTPUT_PII_DETECTED:email", "OUTPUT_REDACTED"],
            ),
        ],
    )
    async def test_detectors_rewrite_only_the_requested_values(
        self, policy: GovernancePolicy, record: object, expected: object, reasons: list[str]
    ) -> None:
        governance = TealTigerMiddleware([policy])

        request, result = await read_record(governance, record)

        assert type(result) is ToolResultEvent
        assert result == ToolResultEvent.from_call(request, expected)
        assert governance.decisions == [
            IsPartialDataclass(action="ALLOW", reason_codes=["POLICY_ALLOW"]),
            IsPartialDataclass(action="ALLOW", reason_codes=reasons),
        ]
        assert governance.total_cost == governance.cost_per_call

    @pytest.mark.parametrize(
        ("record", "expected", "reasons"),
        [
            (
                f"aws_key={AWS_KEY}",
                ToolResult("aws_key=[REDACTED:secret]"),
                ["OUTPUT_SECRET_DETECTED", "OUTPUT_REDACTED"],
            ),
            (
                ToolResult("card 4111", "1111 1111 1111 on file"),
                ToolResult("[REDACTED:unredactable]", "[REDACTED:unredactable]"),
                ["OUTPUT_PII_DETECTED:credit_card", "OUTPUT_REDACTED", "OUTPUT_REDACTION_INCOMPLETE"],
            ),
        ],
    )
    async def test_monitor_sanitizes_instead_of_blocking(
        self, record: object, expected: ToolResult, reasons: list[str]
    ) -> None:
        governance = TealTigerMiddleware([GovernancePolicy.output_scan()], mode=GovernanceMode.MONITOR)

        request, result = await read_record(governance, record)

        assert type(result) is ToolResultEvent
        assert result == ToolResultEvent.from_call(request, expected)
        assert governance.decisions[-1] == IsPartialDataclass(action="MONITOR", reason_codes=reasons)
        assert governance.deny_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policies", "record", "reasons", "outcome"),
    [
        ([GovernancePolicy.output_scan()], f"aws_key={AWS_KEY}", ["OUTPUT_SECRET_DETECTED"], "executed"),
        ([GovernancePolicy.output_scan()], {"credentials": [{"aws": AWS_KEY}]}, ["OUTPUT_SECRET_DETECTED"], "executed"),
        (
            [GovernancePolicy.output_scan()],
            RuntimeError(f"connection string aws_key={AWS_KEY}"),
            ["OUTPUT_SECRET_DETECTED"],
            "error",
        ),
        (
            [GovernancePolicy.output_scan(pii_action="BLOCK"), GovernancePolicy.output_scan(pii_action="FLAG")],
            SSN,
            ["OUTPUT_PII_DETECTED:ssn"],
            "executed",
        ),
        (
            [GovernancePolicy.output_scan()],
            ToolResult("card 4111", "1111 1111 1111 on file"),
            ["OUTPUT_PII_DETECTED:credit_card", "OUTPUT_REDACTED", "OUTPUT_REDACTION_INCOMPLETE"],
            "executed",
        ),
    ],
)
async def test_sensitive_results_are_replaced_with_a_governance_error(
    policies: list[GovernancePolicy], record: object, reasons: list[str], outcome: str
) -> None:
    decisions: list[GovernanceDecision] = []
    governance = TealTigerMiddleware(policies, on_decision=decisions.append)

    request, result = await read_record(governance, record)

    codes = [*reasons, "OUTPUT_BLOCKED"]
    assert governance.deny_count == 1
    assert decisions == governance.decisions
    allowed, denied = decisions
    assert denied == IsPartialDataclass(action="DENY", reason_codes=codes, tool_name="lookup")
    assert governance.receipts == [
        IsPartialDataclass(decision_id=allowed.decision_id, execution_outcome=outcome),
        IsPartialDataclass(decision_id=denied.decision_id, execution_outcome="blocked", reason_codes=codes),
    ]
    message = (
        "[GOVERNANCE DENIED] Result of tool 'lookup' withheld — sensitive data detected. "
        f"Reason: {', '.join(codes)}. Decision ID: {denied.decision_id}"
    )
    expected = ToolErrorEvent.from_call(request, error=Exception(message))
    assert type(result) is ToolErrorEvent
    assert result == expected
    assert result.result == expected.result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected", "redacted"),
    [
        (RuntimeError("customer not found"), RuntimeError("customer not found"), False),
        (RuntimeError(f"lookup failed for SSN {SSN}"), RuntimeError("lookup failed for SSN [REDACTED:ssn]"), True),
        (
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, SSN),
            Exception("'utf-8' codec can't decode byte 0xff in position 0: [REDACTED:ssn]"),
            True,
        ),
    ],
)
async def test_exceptions_and_traceback_parts_are_both_sanitized(
    error: Exception, expected: Exception, redacted: bool
) -> None:
    governance = TealTigerMiddleware([GovernancePolicy.output_scan()])

    request, result = await read_record(governance, error)

    assert type(result) is ToolErrorEvent
    assert result == ToolErrorEvent.from_call(request, error=expected)
    [part] = result.result.parts
    assert isinstance(part, TextInput)
    assert SSN not in part.content
    assert str(expected) in part.content
    assert governance.receipts[0] == IsPartialDataclass(execution_outcome="error")
    assert [decision.reason_codes for decision in governance.decisions] == (
        [["POLICY_ALLOW"], ["OUTPUT_PII_DETECTED:ssn", "OUTPUT_REDACTED"]] if redacted else [["POLICY_ALLOW"]]
    )
