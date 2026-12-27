# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2.extensions.tealtiger import GovernancePolicy

from ._helpers import call, check_call


@pytest.mark.asyncio
class TestToolBlocklist:
    @pytest.mark.parametrize(
        ("patterns", "blocked", "allowed"),
        [
            (["delete_all", "shell"], "delete_all", "search"),
            (["delete_*"], "delete_database", "read_file"),
            (["shell"], "shell", "shell_info"),
        ],
    )
    async def test_only_matching_tools_are_blocked(self, patterns: list[str], blocked: str, allowed: str) -> None:
        policy = GovernancePolicy.tool_blocklist(patterns)

        await check_call([policy], call(blocked), denial="TOOL_BLOCKED", risk=80)
        await check_call([policy], call(allowed))

    @pytest.mark.parametrize("block_first", [True, False])
    async def test_blocklist_carves_an_exception_out_of_allowlist_in_either_order(self, block_first: bool) -> None:
        allow = GovernancePolicy.tool_allowlist(["read_*"])
        block = GovernancePolicy.tool_blocklist(["read_secrets"])
        policies = [block, allow] if block_first else [allow, block]

        await check_call(policies, call("read_file"))
        await check_call(policies, call("read_secrets"), denial="TOOL_BLOCKED", risk=80)
        await check_call(policies, call("shell"), denial="TOOL_NOT_ALLOWED", risk=80)


def test_empty_blocklist_raises() -> None:
    with pytest.raises(ValueError, match="`blocked` must not be empty"):
        GovernancePolicy.tool_blocklist([])
