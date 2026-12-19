# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from ag2.extensions.x402.pricing import price_for


def test_listed_tool_has_its_price():
    assert price_for("report", {"report": "$0.05"}) == "$0.05"


def test_unlisted_tool_is_free():
    assert price_for("add", {"report": "$0.05"}) is None


def test_unlisted_tool_uses_default_price():
    assert price_for("add", {"report": "$0.05"}, "$0.01") == "$0.01"
