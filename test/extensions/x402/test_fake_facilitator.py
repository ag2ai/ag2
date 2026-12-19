# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from ag2.extensions.x402.testing import FakeFacilitator


def test_accepts_a_listed_payment():
    facilitator = FakeFacilitator(["fake-payment"])
    assert facilitator.verify("fake-payment") is True


def test_rejects_an_unlisted_payment():
    facilitator = FakeFacilitator(["fake-payment"])
    assert facilitator.verify("bad-payment") is False


def test_settle_records_the_payment():
    facilitator = FakeFacilitator(["fake-payment"])
    facilitator.settle("fake-payment")
    assert facilitator.settled == ["fake-payment"]
