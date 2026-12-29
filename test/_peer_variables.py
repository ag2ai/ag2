# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Any

from ag2 import Scope, ScopedValue


@dataclass(frozen=True, slots=True)
class PeerVariableScenario:
    server_defaults: dict[str, Any]
    client_defaults: dict[str, Any]
    request_variables: dict[str, Any]
    expected_server: dict[str, Any]
    expected_client: dict[str, Any]


def scoped_peer_scenario() -> PeerVariableScenario:
    """Two agents exchange notes while keeping their own drafts and checklists."""
    return PeerVariableScenario(
        server_defaults={
            "server_draft": ScopedValue("server notes", Scope.LOCAL),
            "server_outline": ScopedValue("server outline", Scope.LOCAL),
            "client_draft": "starter client draft",
            "checklist": ScopedValue(["server task"], Scope.SHARED),
            "units": "metric",
            "greeting": "hello",
        },
        client_defaults={
            "client_draft": ScopedValue("client notes", Scope.LOCAL),
            "client_outline": ScopedValue("client outline", Scope.LOCAL),
            "server_draft": "starter server draft",
            "checklist": ScopedValue(["client task"], Scope.SHARED),
        },
        request_variables={"units": "imperial"},
        expected_server={
            "server_draft": "server notes",
            "server_outline": "server outline",
            "client_draft": "starter client draft",
            "checklist": ["server task"],
            "units": "imperial",
            "greeting": "hello",
        },
        expected_client={
            "client_draft": "client notes",
            "client_outline": "client outline",
            "server_draft": "starter server draft",
            "checklist": ["client task"],
            "units": "imperial",
            "greeting": "hello",
        },
    )
