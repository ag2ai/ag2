# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""PC Place sandbox extension for AG2.

Runs AG2 shell and code tools on PC Place PCs: full Linux VMs with a
persistent disk, driven over PC Place's REST API with ``httpx`` (no extra
dependency).

Maintainer: PC Place (@kay-pcplace)
Docs: https://docs.ag2.ai/latest/docs/user-guide/extensions/pcplace
"""

from ._client import PCPlaceError
from .environment import PCPlaceEnvironment
from .sandbox import PCPlaceSandbox

__all__ = (
    "PCPlaceEnvironment",
    "PCPlaceError",
    "PCPlaceSandbox",
)
