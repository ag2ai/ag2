# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""ClickHouse Loom memory extension for AG2.

Gives an agent a search tool and a save tool over a self-hosted Loom server,
plus an assembly policy that adds the memories matching the latest user
message to the prompt. Calls go through the ``clickhouse-loom`` client
(``memory.search`` and ``memory.set``).

Maintainer: zlareb1
Docs: https://docs.ag2.ai/docs/user-guide/extensions/loom/
"""

from ag2.exceptions import missing_additional_dependency

_LOOM = "clickhouse-loom>=1.4.2,<1.5"

try:
    from .memory import LoomMemoryHit, LoomMemoryToolkit, LoomRecallPolicy, LoomSaveResponse, LoomSearchResponse
except ImportError as e:
    LoomMemoryHit = missing_additional_dependency("LoomMemoryHit", _LOOM, e)  # type: ignore[misc]
    LoomMemoryToolkit = missing_additional_dependency("LoomMemoryToolkit", _LOOM, e)  # type: ignore[misc]
    LoomRecallPolicy = missing_additional_dependency("LoomRecallPolicy", _LOOM, e)  # type: ignore[misc]
    LoomSaveResponse = missing_additional_dependency("LoomSaveResponse", _LOOM, e)  # type: ignore[misc]
    LoomSearchResponse = missing_additional_dependency("LoomSearchResponse", _LOOM, e)  # type: ignore[misc]

__all__ = (
    "LoomMemoryHit",
    "LoomMemoryToolkit",
    "LoomRecallPolicy",
    "LoomSaveResponse",
    "LoomSearchResponse",
)
