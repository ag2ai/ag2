# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Deprecated bundled extensions. All modules move to ``ag2_extensions`` in AG2 1.6.0."""

import warnings

warnings.warn(
    "ag2.extensions and all its submodules are deprecated and will be removed in AG2 1.6.0. "
    "Extensions are moving to ag2_extensions in the ag2-extensions package. "
    "See https://docs.ag2.ai/latest/docs/user-guide/extensions/extensions/#migrate-existing-imports "
    "for availability and installation instructions.",
    DeprecationWarning,
    stacklevel=2,
)
