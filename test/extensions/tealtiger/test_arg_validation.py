# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
# SPDX-License-Identifier: Apache-2.0

import re

import pytest
from dirty_equals import IsPartialDataclass

from ag2 import Context
from ag2.events import ClientToolCallEvent, ToolCallEvent
from ag2.extensions.tealtiger import GovernancePolicy, TealTigerMiddleware
from ag2.extensions.tealtiger.types import ARG_CHECKS
from ag2.tools.types import ClientTool

from ._helpers import call, check_call


def violations() -> dict[str, tuple[object, object]]:
    return {
        "max_length": (5, "far too long"),
        "min_length": (5, "hi"),
        "type": ("int", "not a number"),
        "blocked_terms": (["DROP", ";--"], "drop table users"),
        "blocked_patterns": ([r"\.\.[\\/]"], "../../etc/passwd"),
        "allowed_values": (["read", "list"], "write"),
    }


def test_every_advertised_check_has_a_case() -> None:
    assert violations().keys() == ARG_CHECKS


@pytest.mark.asyncio
class TestArgumentValidation:
    @pytest.mark.parametrize("check", violations())
    async def test_violation_stops_execution(self, check: str) -> None:
        constraint, value = violations()[check]
        policy = GovernancePolicy.arg_validation("search", {"query": {check: constraint}})

        await check_call([policy], call("search", query=value), denial=f"ARG_VALIDATION:query:{check}", risk=85)

    @pytest.mark.parametrize(
        ("spec", "value"),
        [
            ({"type": "int"}, 10),
            ({"max_length": 5, "min_length": 5}, "hello"),
            ({"allowed_values": ["read", "list"]}, "read"),
            ({"blocked_patterns": [r"\.\.[\\/]"]}, "reports/q3.txt"),
            ({"max_length": 500, "blocked_terms": ["DROP"]}, "SELECT name FROM users"),
        ],
    )
    async def test_valid_argument_reaches_tool(self, spec: dict[str, object], value: object) -> None:
        policy = GovernancePolicy.arg_validation("search", {"query": spec})

        await check_call([policy], call("search", query=value))

    async def test_boolean_is_not_an_integer_and_type_is_checked_first(self) -> None:
        policy = GovernancePolicy.arg_validation("fetch", {"query": {"type": "int", "allowed_values": [10]}})

        await check_call([policy], call("fetch", query=True), denial="ARG_VALIDATION:query:type", risk=85)

    async def test_only_matching_tools_and_present_constrained_arguments_are_checked(self) -> None:
        policy = GovernancePolicy.arg_validation(
            "sql_*", {"query": {"blocked_terms": ["DROP"]}, "schema": {"allowed_values": ["public"]}}
        )

        await check_call(
            [policy], call("sql_exec", query="DROP TABLE users"), denial="ARG_VALIDATION:query:blocked_terms", risk=85
        )
        await check_call([policy], call("search", query="DROP TABLE users"))
        await check_call([policy], call("sql_query", query="SELECT 1", label="DROP this label"))

    @pytest.mark.parametrize(
        ("arguments", "check"),
        [('["DROP TABLE users"]', "blocked_terms"), ('["../reports"]', "blocked_patterns")],
    )
    async def test_non_mapping_is_scanned_as_a_whole(self, arguments: str, check: str) -> None:
        policy = GovernancePolicy.arg_validation(
            "search", {"query": {"blocked_terms": ["DROP"], "blocked_patterns": [r"\.\./"]}}
        )
        request = ToolCallEvent("search", arguments=arguments)

        await check_call([policy], request, denial=f"ARG_VALIDATION:*:{check}", risk=85)

    async def test_clean_non_mapping_is_forwarded_to_client_without_named_checks(self, context: Context) -> None:
        policy = GovernancePolicy.arg_validation(
            "search", {"query": {"type": "int", "blocked_terms": ["DROP"], "blocked_patterns": [r"\.\./"]}}
        )
        governance = TealTigerMiddleware([policy])
        request = ToolCallEvent("search", arguments='["reports"]')
        client_tool = ClientTool({"function": {"name": "search"}})

        result = await governance(request, context).on_tool_execution(client_tool, request, context)

        assert result == ClientToolCallEvent.from_call(request)
        assert governance.decisions == [IsPartialDataclass(action="ALLOW", reason_codes=["POLICY_ALLOW"])]


class TestArgumentPolicy:
    @pytest.mark.parametrize(
        ("name", "constraints", "error"),
        [
            ("", {"query": {"max_length": 10}}, "`tool` must not be empty"),
            ("search", {}, "`constraints` must not be empty"),
        ],
    )
    def test_invalid_constraints(self, name: str, constraints: dict[str, dict[str, object]], error: str) -> None:
        with pytest.raises(ValueError, match=error):
            GovernancePolicy.arg_validation(name, constraints)

    @pytest.mark.parametrize(
        ("spec", "error"),
        [
            ({}, "Constraint spec for argument 'query' must not be empty"),
            ({"max_len": 10}, r"Unknown constraint\(s\) for argument 'query': max_len"),
            ({"type": "complex"}, "Unsupported type 'complex'"),
            ({"type": ["int"]}, "Unsupported type"),
            ({"blocked_patterns": ["[unclosed"]}, "Invalid regex in `blocked_patterns`"),
            ({"blocked_patterns": []}, "`blocked_patterns`.*non-empty list"),
            ({"max_length": "ten"}, "`max_length`.*non-negative integer"),
            ({"min_length": -1}, "`min_length`.*non-negative integer"),
            ({"max_length": True}, "`max_length`.*non-negative integer"),
            ({"max_length": 2, "min_length": 5}, "no value could satisfy both"),
            ({"blocked_terms": []}, "`blocked_terms`.*non-empty list"),
            ({"blocked_terms": [42]}, "must contain only strings"),
            ({"allowed_values": "read"}, "`allowed_values`.*non-empty list"),
        ],
    )
    def test_invalid_argument_spec(self, spec: dict[str, object], error: str) -> None:
        with pytest.raises(ValueError, match=error):
            GovernancePolicy.arg_validation("search", {"query": spec})

    def test_patterns_are_compiled_without_mutating_the_callers_constraints(self) -> None:
        constraints: dict[str, dict[str, object]] = {"path": {"blocked_patterns": [r"\.\.[\\/]"]}}

        policy = GovernancePolicy.arg_validation("read_file", constraints)

        assert constraints == {"path": {"blocked_patterns": [r"\.\.[\\/]"]}}
        assert policy == GovernancePolicy(
            "arg_validation",
            {"tool": "read_file", "constraints": {"path": {"blocked_patterns": [re.compile(r"\.\.[\\/]")]}}},
        )
