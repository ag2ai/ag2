# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""x402 payments for tools served by :class:`ag2.mcp.MCPServer`.

::

    from ag2.extensions.x402 import X402Config
    from ag2.extensions.x402.mcp import mcp_x402
    from ag2.mcp import MCPServer

    server = MCPServer(agent, tools=[report], middleware=[mcp_x402(config, prices={"report": "$0.05"})])
"""

from ag2.exceptions import missing_additional_dependency, missing_optional_dependency

try:
    from ._mcp import PAYMENT_META_KEY, PAYMENT_RESPONSE_META_KEY, mcp_x402
except ImportError as e:
    if (e.name or "").split(".")[0] == "mcp":
        mcp_x402 = missing_optional_dependency("mcp_x402", "mcp", e)
    else:
        mcp_x402 = missing_additional_dependency("mcp_x402", "x402[httpx,evm]>=2.31.0,<3", e)
    PAYMENT_META_KEY = "x402/payment"
    PAYMENT_RESPONSE_META_KEY = "x402/payment-response"

__all__ = (
    "PAYMENT_META_KEY",
    "PAYMENT_RESPONSE_META_KEY",
    "mcp_x402",
)
