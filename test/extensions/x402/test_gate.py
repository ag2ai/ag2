# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from ag2.extensions.x402.gate import check, handle_call
from ag2.extensions.x402.testing import FakeFacilitator


def test_free_tool_passes():
    assert check("add", {"report": "$0.05"}, None) == "free"


def test_paid_call_goes_to_verify():
    assert check("report", {"report": "$0.05"}, "fake-payment") == "verify"


def test_paid_call_without_payment_fails():
    assert check("report", {"report": "$0.05"}, None) == "payment_required"


def test_failed_tool_is_not_charged():
    facilitator = FakeFacilitator(["fake-payment"])

    def broken_tool():
        return {"is_error": True, "text": "boom"}

    handle_call("report", {"report": "$0.05"}, "fake-payment", facilitator, broken_tool)
    assert facilitator.settled == []


def test_unpaid_call_does_not_run_the_tool():
    ran = []

    def tool():
        ran.append(True)
        return {"is_error": False, "text": "report"}

    result = handle_call("report", {"report": "$0.05"}, None, FakeFacilitator([]), tool)
    assert ran == []
    assert result["is_error"] is True
