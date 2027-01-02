# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import socket
from collections.abc import AsyncGenerator, Callable, Generator

import pytest
import pytest_asyncio

from test.extensions.docker._engine import Engine


def pytest_asyncio_loop_factories() -> dict[str, Callable[[], asyncio.AbstractEventLoop]]:
    # Windows cannot attach duplicates of the same listening socket to
    # successive proactor loops. Selectors don't bind the socket to an IOCP.
    return {"selector": asyncio.SelectorEventLoop}


@pytest.fixture(scope="session")
def docker_listener() -> Generator[socket.socket]:
    """Keep the isolated SDK's port reserved across the per-test asyncio loops."""
    # Fail closed if a case file is explicitly collected outside the launcher.
    port = os.environ.get("AG2_TEST_DOCKER_PORT")
    if not port or os.environ.get("DOCKER_HOST") != f"tcp://127.0.0.1:{port}":
        raise RuntimeError("Run Docker cases via test_docker_sdk.py")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", int(port)))
        listener.listen()
        yield listener


@pytest_asyncio.fixture
async def engine(docker_listener: socket.socket) -> AsyncGenerator[Engine]:
    api = Engine(docker_listener.getsockname()[1])
    async with await asyncio.start_server(api.handle, sock=docker_listener.dup()):
        try:
            yield api
        finally:
            if api.create_gate:
                api.create_gate.release()
            if api.exec_gate:
                api.exec_gate.release()
            if api.stop_gate:
                api.stop_gate.release()
    assert api.unexpected == []
