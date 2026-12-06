# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

# The gRPC C-core (pulled in by `test/a2a`) installs pthread_atfork handlers. On macOS it
# runs the poll engine, whose post-fork child handler logs "FD from fork parent still in
# poll list" at INFO to fd 2 — so every later test that spawns a subprocess with stderr
# merged into stdout (LocalSandbox, the ACP terminal) captures that noise and its
# exact-output assertions fail. Silence gRPC's INFO chatter before the core initialises.
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

# ag2 imports gRPC, so it may only load once the verbosity above is set.
from ag2 import Context, MemoryStream  # noqa: E402


@pytest.fixture()
def mock() -> MagicMock:
    return MagicMock()


@pytest.fixture()
def async_mock() -> AsyncMock:
    return AsyncMock()


@pytest.fixture()
def signal() -> asyncio.Event:
    return asyncio.Event()


@pytest.fixture()
def context() -> Context:
    return Context(stream=MemoryStream())


@pytest.fixture(scope="module")
def redis_socket() -> Iterator[str]:
    redis = pytest.importorskip("redis")
    executable = shutil.which("redis-server")
    if executable is None:
        pytest.skip("redis-server is required for Redis integration tests")

    # Keep the socket path short on macOS and do not listen on a TCP port.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ag2-redis-") as directory:
        socket = str(Path(directory) / "server.sock")
        process = subprocess.Popen(
            [executable, "--port", "0", "--unixsocket", socket, "--save", "", "--appendonly", "no"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with redis.Redis(unix_socket_path=socket) as client:
                deadline = time.monotonic() + 5
                while True:
                    try:
                        client.ping()
                        break
                    except redis.ConnectionError:
                        if process.poll() is not None or time.monotonic() >= deadline:
                            pytest.fail("the owned Redis server did not start")
                        time.sleep(0.01)
            yield socket
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
