# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Bead sandbox extension for AG2."""

from ag2.exceptions import missing_additional_dependency

try:
    from .environment import BeadEnvironment
except ImportError as e:
    BeadEnvironment = missing_additional_dependency("BeadEnvironment", "beadrun>=0.2.0,<0.3", e)  # type: ignore[misc]

__all__ = ("BeadEnvironment",)
