# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Scope-aware variable sync at remote agent and server-action boundaries."""

from collections.abc import Mapping, MutableMapping
from typing import Any

from .context import strip_reserved_variables
from .scopes import Scope, ScopedVariables, merge_variables


def init_peer_variables(
    defaults: Mapping[str, Any], payload: Mapping[str, Any], *, source: str
) -> MutableMapping[str, Any]:
    """Initialize locally declared scopes before accepting any peer updates."""
    variables = merge_variables(defaults)
    apply_peer_variables(variables, payload, source=source)
    return variables


def apply_peer_variables(variables: MutableMapping[str, Any], payload: Mapping[str, Any], *, source: str) -> None:
    """Accept conversation state without giving the peer ownership of local or shared bindings."""
    declared = _declared_scopes(variables)
    for key, value in strip_reserved_variables(payload, source=source).items():
        if declared.get(key) not in (Scope.LOCAL, Scope.SHARED):
            variables[key] = value


def export_peer_variables(variables: Mapping[str, Any]) -> dict[str, Any]:
    """Export conversation state without branch-local or control-plane bindings."""
    declared = _declared_scopes(variables)
    return {
        key: value
        for key, value in strip_reserved_variables(variables, source="an outgoing peer payload", warn=False).items()
        if declared.get(key) != Scope.LOCAL
    }


def _declared_scopes(variables: Mapping[str, Any]) -> Mapping[str, Scope]:
    return variables.declared if isinstance(variables, ScopedVariables) else {}
