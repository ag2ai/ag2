# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import os
import sys


def sdk_env() -> dict[str, str]:
    # Daytona consults .env and .env.local even with an explicit API URL.
    # Process variables take precedence, including in the endpoint test's child.
    return {
        "DAYTONA_OTEL_ENABLED": "false",
        "DAYTONA_EXPERIMENTAL_OTEL_ENABLED": "false",
        "OTEL_SDK_DISABLED": "true",
        "DAYTONA_TARGET": "local",
        "PYTEST_PLUGINS": "test.extensions.daytona",
    }


def _only_local_daytona(event: str, args: tuple[object, ...]) -> None:
    if event == "socket.getaddrinfo" and args[0] != "127.0.0.1":
        raise RuntimeError("Daytona must not resolve external hosts")
    if event == "socket.connect" and isinstance(args[1], tuple) and args[1][0] != "127.0.0.1":
        raise RuntimeError("Daytona must use the loopback test server")


def require_isolated_sdk() -> None:
    if not sdk_env().items() <= os.environ.items():
        raise RuntimeError("Run test_daytona_sdk.py to isolate the Daytona SDK before import")
    sys.addaudithook(_only_local_daytona)


def pytest_configure() -> None:
    # Loaded only in the SDK subprocess, before collection imports Daytona.
    require_isolated_sdk()
