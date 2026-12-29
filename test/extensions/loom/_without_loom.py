# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Import the Loom extension with the clickhouse-loom package denied."""

import asyncio
import sys

import pytest

_INSTALL = 'pip install "clickhouse-loom>=1.4.2,<1.5"'


def deny_loom(event: str, args: tuple[object, ...]) -> None:
    if event == "import" and str(args[0]).partition(".")[0] == "loom":
        raise ModuleNotFoundError("No module named 'loom'", name="loom")


if __name__ == "__main__":
    sys.addaudithook(deny_loom)

from ag2.extensions.loom import LoomMemoryToolkit, LoomRecallPolicy  # noqa: E402

if __name__ == "__main__":
    assert "ag2.extensions.loom.memory" not in sys.modules


async def main() -> None:
    with pytest.raises(ImportError) as toolkit:
        LoomMemoryToolkit(object())  # type: ignore[arg-type]
    with pytest.raises(ImportError) as policy:
        LoomRecallPolicy(object())  # type: ignore[arg-type]
    for name, error in (("LoomMemoryToolkit", toolkit.value), ("LoomRecallPolicy", policy.value)):
        assert str(error) == f"{name} requires optional dependencies. Install with `{_INSTALL}`"
        cause = error.__cause__
        assert isinstance(cause, ModuleNotFoundError)
        assert cause.name == "loom"


if __name__ == "__main__":
    asyncio.run(main())
