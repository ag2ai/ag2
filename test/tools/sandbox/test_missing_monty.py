# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys


def test_tools_without_monty() -> None:
    # Import in a clean process so the optional dependency isn't already cached.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["pydantic_monty"] = None

from ag2.tools import LocalEnvironment, MontyEnvironment, SandboxCodeTool

SandboxCodeTool(LocalEnvironment("."))
try:
    MontyEnvironment()
except ImportError as exc:
    assert 'pip install "ag2[monty]"' in str(exc)
else:
    raise AssertionError("Expected an installation hint")
""",
        ],
        check=True,
    )
