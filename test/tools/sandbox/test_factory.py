# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path, PurePosixPath

import pytest

from ag2.tools.sandbox import ExecResult, SandboxFactory
from ag2.tools.sandbox.factory import SingletonFactory
from ag2.tools.sandbox.local import LocalSandbox


def test_singleton_factory_satisfies_protocol_and_exposes_sandbox(tmp_path: Path) -> None:
    sandbox = LocalSandbox(tmp_path)
    factory = SingletonFactory(sandbox)
    assert isinstance(factory, SandboxFactory)
    assert factory.sandbox is sandbox


@pytest.mark.asyncio
class TestSingletonFactory:
    async def test_open_reuses_the_wrapped_sandbox(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        factory: SandboxFactory = SingletonFactory(sandbox)
        async with factory.open() as first:
            assert first is sandbox
            await first.put_file(PurePosixPath("note.txt"), b"hello")

        async with factory.open() as second:
            assert second is first
            result = await second.exec([sys.executable, "-c", "print(open('note.txt').read())"])
            assert result == ExecResult("hello", 0)

    async def test_only_the_owner_closes_the_sandbox(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        factory = SingletonFactory(sandbox)
        command = [sys.executable, "-c", "print('ready')"]
        async with factory.open() as active:
            assert await active.exec(command) == ExecResult("ready", 0)

        assert await sandbox.exec(command) == ExecResult("ready", 0)
        await sandbox.aclose()
        async with factory.open() as closed:
            with pytest.raises(RuntimeError, match="closed"):
                await closed.exec(command)
