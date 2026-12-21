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
import asyncio
import sys
sys.modules["pydantic_monty"] = None

from ag2.tools import LocalEnvironment, SandboxCodeTool
assert "ag2.extensions.monty" not in sys.modules
from ag2.extensions.monty import MontyEnvironment, MontyMount
from ag2.tools.sandbox import LanguageRunner

async def main():
    env = LocalEnvironment(".")
    try:
        runner = LanguageRunner(inline_argv=(sys.executable, "-c"))
        tool = SandboxCodeTool(env, runners={"python": runner})
        result = await tool.environment.run("print(21 * 2)", "python")
        assert result.exit_code == 0 and result.output.strip() == "42"
    finally:
        await env.aclose()

asyncio.run(main())
for export in (MontyEnvironment, MontyMount):
    try:
        export()
    except ImportError as exc:
        assert 'pip install "pydantic-monty>=1.7.0,<2"' in str(exc)
    else:
        raise AssertionError("Expected an installation hint")
""",
        ],
        check=True,
    )
