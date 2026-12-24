# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Floo Sandbox extension for AG2.

Runs agent shell commands and code in Floo sandboxes through
:class:`FlooEnvironment`, a backend for :class:`~ag2.tools.SandboxShellTool`
and :class:`~ag2.tools.SandboxCodeTool`. Floo sandboxes keep their files in
a workspace that needs no machine, and attach a micro-VM only while a
command runs.

Floo offers a 7-day free trial.
"""

from ag2.exceptions import missing_additional_dependency

try:
    from .environment import FlooEnvironment
    from .sandbox import FlooSandbox
except ImportError as e:
    FlooEnvironment = missing_additional_dependency("FlooEnvironment", "floo-sandbox>=0.2.0,<1", e)  # type: ignore[misc]
    FlooSandbox = missing_additional_dependency("FlooSandbox", "floo-sandbox>=0.2.0,<1", e)  # type: ignore[misc]

__all__ = (
    "FlooEnvironment",
    "FlooSandbox",
)
