# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from test.extensions._helpers import grpc_needs_isolation


def pytest_ignore_collect(collection_path: Path) -> bool | None:
    """Collect gRPC cases directly unless a proxy requires the isolated launcher instead."""
    if collection_path.parent.name in {"boxd", "tenki"} and collection_path.name.startswith("test_"):
        launcher = collection_path.name == "test_proxy.py"
        if launcher != grpc_needs_isolation():
            return True
    return None
