# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""supermemory extension for AG2.

Gives an agent long-term memory with :class:`SupermemoryPlugin`: each turn it
reads the user's profile and the memories and source passages that match the
user's message, and after the reply it saves the exchange, all in one
supermemory namespace per end user.

Maintained by @muskanships and supermemory.
"""

from ag2.exceptions import missing_additional_dependency

try:
    from .plugin import SupermemoryPlugin
except ImportError as e:
    SupermemoryPlugin = missing_additional_dependency("SupermemoryPlugin", "supermemory>=5.0.1,<6", e)  # type: ignore[misc]

__all__ = ("SupermemoryPlugin",)
