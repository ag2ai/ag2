# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from ag2.exceptions import missing_additional_dependency
from ag2.extensions._compat import warn_moved_extension

warn_moved_extension(__name__, has_extra=True)

try:
    from .environment import MontyEnvironment, MontyMount
except ImportError as e:
    MontyEnvironment = missing_additional_dependency("MontyEnvironment", "pydantic-monty>=1.7.0,<2", e)  # type: ignore[misc]
    MontyMount = missing_additional_dependency("MontyMount", "pydantic-monty>=1.7.0,<2", e)  # type: ignore[misc]

__all__ = (
    "MontyEnvironment",
    "MontyMount",
)
