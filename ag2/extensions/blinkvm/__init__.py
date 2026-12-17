# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""BlinkVM sandbox extension for AG2.

Runs agent shell commands and code in BlinkVM cloud sandboxes (one Linux
microVM per sandbox) through :class:`BlinkVMEnvironment`, a backend for
:class:`~ag2.tools.SandboxShellTool` and :class:`~ag2.tools.SandboxCodeTool`.

Maintained by BlinkVM <support@blinkvm.dev>.
"""

from ag2.exceptions import missing_additional_dependency

try:
    from .environment import BlinkVMEnvironment
except ImportError as e:
    BlinkVMEnvironment = missing_additional_dependency(  # type: ignore[misc]
        "BlinkVMEnvironment", "blinkvm>=1.0.4,<2", e
    )

__all__ = ("BlinkVMEnvironment",)
