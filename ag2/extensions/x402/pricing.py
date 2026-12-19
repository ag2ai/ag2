# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping


def price_for(tool_name: str, prices: Mapping[str, str], default_price: str | None = None) -> str | None:
    if tool_name in prices:
        return prices[tool_name]
    return default_price
