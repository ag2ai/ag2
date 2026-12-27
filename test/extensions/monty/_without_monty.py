# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the local backend and both Monty exports with SDK imports denied."""

import asyncio
import sys

import pytest


def deny_monty(event: str, args: tuple[object, ...]) -> None:
    if event == "import" and str(args[0]).partition(".")[0] == "pydantic_monty":
        raise ModuleNotFoundError("No module named 'pydantic_monty'", name="pydantic_monty")


if __name__ == "__main__":
    sys.addaudithook(deny_monty)

from ag2.tools import LocalEnvironment, SandboxCodeTool
from ag2.tools.code import CodeRunResult
from ag2.tools.sandbox import LanguageRunner

if __name__ == "__main__":
    assert "ag2.extensions.monty" not in sys.modules

from ag2.extensions.monty import MontyEnvironment, MontyMount


async def main() -> None:
    env = LocalEnvironment()
    try:
        runner = LanguageRunner(inline_argv=(sys.executable, "-c"))
        tool = SandboxCodeTool(env, runners={"python": runner})
        assert await tool.environment.run("print(21 * 2)", "python") == CodeRunResult("42", 0)
    finally:
        await env.aclose()

    with pytest.raises(ImportError) as environment:
        MontyEnvironment()
    with pytest.raises(ImportError) as mount:
        MontyMount(host_path=".", virtual_path="/work")
    for name, error in (("MontyEnvironment", environment.value), ("MontyMount", mount.value)):
        assert (
            str(error)
            == f'{name} requires optional dependencies. Install with `pip install "pydantic-monty>=1.7.0,<2"`'
        )
        cause = error.__cause__
        assert isinstance(cause, ModuleNotFoundError)
        assert cause.name == "pydantic_monty"


if __name__ == "__main__":
    asyncio.run(main())
