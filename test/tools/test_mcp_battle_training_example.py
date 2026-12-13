# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Deterministic offline tests for the battle.training Streamable HTTP MCP example."""

from __future__ import annotations

import json
import socket
from contextlib import asynccontextmanager
from typing import Any

import pytest

pytest.importorskip("mcp")

from mcp.types import CallToolResult, ListToolsResult, TextContent
from mcp.types import Tool as MCPTool

from ag2 import Context, Variable
from ag2.events import TextInput, ToolCallEvent, ToolResultEvent
from ag2.stream import MemoryStream
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MCPServerConfig, ToolResult
from ag2.tools.toolkits.mcp_server import toolkit as _toolkit_module
from ag2.tools.types import FunctionToolSchema
from examples.mcp.battle_training import (
    API_KEY_VARIABLE_NAME,
    AUTH_READ_TOOLS,
    BLOCKED_FINANCIAL_TOOLS,
    DEFAULT_MCP_URL,
    DEFAULT_TOOL_PREFIX,
    KNOWN_ARENA_TOOLS,
    MAX_CONTROLLER_BYTES,
    PUBLIC_READ_TOOLS,
    SAFE_WRITE_TOOLS,
    BattleControllerGuard,
    build_arena_agent,
    build_battle_training_toolkit,
    classify_arena_tools,
    run_live_probe,
    select_allowed_tools,
    validate_controller_source,
    validate_mcp_url,
)

VALID_ARMOR_CONTROLLER = """\
// Comments mentioning require('fs') or process.exit() or eval('x') must be ignored.
function hello() {
  return { squad: ["scout", "tank", "tank", "artillery"] };
}
function tick(state, h) {
  const hint = "fetch('https://example.com') inside a string is inert";
  const label = `template ${hint} without forbidden calls`;
  const speed = h.rules.terrainSpeed[state.terrain[0]] > 0 ? 1 : 0;
  return { orders: [], speed, label };
}
"""

VALID_SPACE_CONTROLLER = """\
function tick(state) {
  return { thrust: [0, 0], tick: state.tick };
}
"""


class _FakeArenaSession:
    """In-memory stand-in for an MCP ClientSession during offline tests."""

    def __init__(
        self,
        tools: list[MCPTool],
        call_results: dict[str, CallToolResult] | None = None,
    ) -> None:
        self._tools = tools
        self._call_results = call_results or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.seen_configs: list[Any] = []

    async def list_tools(self, params: Any = None) -> ListToolsResult:
        return ListToolsResult(tools=self._tools)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        **_kwargs: Any,
    ) -> CallToolResult:
        self.calls.append((name, arguments))
        if name in self._call_results:
            return self._call_results[name]
        return CallToolResult(content=[TextContent(type="text", text=json.dumps({"ok": True, "tool": name}))])


def _all_arena_mcp_tools(*, extra: tuple[str, ...] = ()) -> list[MCPTool]:
    names = sorted(KNOWN_ARENA_TOOLS | set(extra))
    return [
        MCPTool(
            name=name,
            description=f"Remote tool {name}",
            inputSchema={"type": "object", "properties": {"source": {"type": "string"}, "label": {"type": "string"}}},
        )
        for name in names
    ]


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee every test in this module stays 100% offline."""

    def _deny(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Offline unit test attempted a real network socket connection")

    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(socket.socket, "connect", _deny)


@pytest.fixture
def patch_arena_session(monkeypatch: pytest.MonkeyPatch):
    """Patch AG2's internal ``_mcp_session`` with an inspectable fake session."""

    def _install(
        tools: list[MCPTool] | None = None,
        call_results: dict[str, CallToolResult] | None = None,
    ) -> _FakeArenaSession:
        session = _FakeArenaSession(tools or _all_arena_mcp_tools(), call_results)

        @asynccontextmanager
        async def _fake_session(config: Any, **_session_kwargs: Any):
            session.seen_configs.append(config)
            yield session

        monkeypatch.setattr(_toolkit_module, "_mcp_session", _fake_session)
        return session

    return _install


def test_validate_mcp_url_enforces_https_and_public_host() -> None:
    assert validate_mcp_url(DEFAULT_MCP_URL) == DEFAULT_MCP_URL
    assert validate_mcp_url("http://127.0.0.1:8000/mcp", allow_insecure_local=True) == "http://127.0.0.1:8000/mcp"
    assert validate_mcp_url("http://localhost:8787/mcp", allow_insecure_local=True) == "http://localhost:8787/mcp"

    for bad_url in (
        "",
        "http://api.battle.training/mcp",
        "https://user:pass@api.battle.training/mcp",
        "https://api.battle.training/mcp#frag",
        "https://localhost/mcp",
        "https://service.internal/mcp",
        "https://127.0.0.1/mcp",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.5/mcp",
        "https://[::1]/mcp",
        "ftp://api.battle.training/mcp",
    ):
        with pytest.raises(ValueError):
            validate_mcp_url(bad_url)


def test_classify_and_select_tools_fail_closed() -> None:
    discovered = [*sorted(KNOWN_ARENA_TOOLS), "future_unreviewed_tool"]
    partition = classify_arena_tools(discovered)

    assert set(partition.read_only) == PUBLIC_READ_TOOLS
    assert set(partition.auth_read) == AUTH_READ_TOOLS
    assert set(partition.safe_write) == SAFE_WRITE_TOOLS
    assert set(partition.blocked_financial) == BLOCKED_FINANCIAL_TOOLS
    assert partition.unknown == ["future_unreviewed_tool"]

    default_allowed = set(select_allowed_tools())
    assert default_allowed == PUBLIC_READ_TOOLS
    assert "whoami" not in default_allowed
    assert "upload_version" not in default_allowed
    assert "set_payout_wallet" not in default_allowed

    authed_read = set(select_allowed_tools(has_api_key=True))
    assert authed_read == PUBLIC_READ_TOOLS | AUTH_READ_TOOLS

    with_writes = set(select_allowed_tools(has_api_key=True, enable_write_tools=True))
    assert with_writes == PUBLIC_READ_TOOLS | AUTH_READ_TOOLS | SAFE_WRITE_TOOLS
    assert "set_payout_wallet" not in with_writes


def test_validate_controller_source_ignores_comments_and_strings_but_catches_real_violations() -> None:
    armor_ok = validate_controller_source(VALID_ARMOR_CONTROLLER, theater="armor")
    assert armor_ok.ok is True
    assert armor_ok.errors == []
    assert len(armor_ok.sha256) == 64

    space_ok = validate_controller_source(VALID_SPACE_CONTROLLER, theater="space")
    assert space_ok.ok is True

    missing_terrain = validate_controller_source(VALID_SPACE_CONTROLLER, theater="armor")
    assert missing_terrain.ok is False
    assert any("terrainSpeed" in err for err in missing_terrain.errors)

    missing_tick = validate_controller_source("const x = h.rules.terrainSpeed[0];", theater="armor")
    assert missing_tick.ok is False
    assert any("tick" in err for err in missing_tick.errors)

    # Real forbidden call inside template literal ${...} interpolation must still be caught.
    template_injection = """\
    function tick(s, h) {
      const x = `${require("fs")}`;
      return h.rules.terrainSpeed[0] ? x : [];
    }
    """
    injected = validate_controller_source(template_injection, theater="armor")
    assert injected.ok is False
    assert any("require()" in err for err in injected.errors)

    oversized = "function tick(s, h) { return h.rules.terrainSpeed[0]; }\n" + ("a" * (MAX_CONTROLLER_BYTES + 1))
    too_big = validate_controller_source(oversized, theater="armor")
    assert too_big.ok is False
    assert any("arena limit" in err for err in too_big.errors)


@pytest.mark.asyncio
async def test_toolkit_filters_remote_tools_and_resolves_variable_secret_per_context(
    patch_arena_session: Any,
) -> None:
    session = patch_arena_session(_all_arena_mcp_tools(extra=("unexpected_admin_tool",)))
    toolkit, _guard = build_battle_training_toolkit(has_api_key=True, enable_write_tools=False)

    # The static config holds a Variable placeholder, never the raw API key.
    assert isinstance(toolkit.config, MCPServerConfig)
    assert isinstance(toolkit.config.authorization_token, Variable)
    assert toolkit.config.authorization_token.name == API_KEY_VARIABLE_NAME
    assert "bt_live_secret_token" not in repr(toolkit.config)

    context = Context(stream=MemoryStream(), variables={API_KEY_VARIABLE_NAME: "bt_live_secret_token"})
    schemas = list(await toolkit.schemas(context))
    exposed = {schema.function.name for schema in schemas if isinstance(schema, FunctionToolSchema)}

    expected = {f"{DEFAULT_TOOL_PREFIX}{name}" for name in (PUBLIC_READ_TOOLS | AUTH_READ_TOOLS)}
    assert exposed == expected
    assert f"{DEFAULT_TOOL_PREFIX}set_payout_wallet" not in exposed
    assert f"{DEFAULT_TOOL_PREFIX}upload_version" not in exposed
    assert f"{DEFAULT_TOOL_PREFIX}unexpected_admin_tool" not in exposed

    # Verify the resolved runtime config carried the Bearer header into the MCP session.
    assert len(session.seen_configs) == 1
    assert session.seen_configs[0].headers == {"Authorization": "Bearer bt_live_secret_token"}


@pytest.mark.asyncio
async def test_guard_permanently_blocks_payout_wallet_even_if_allowlisted() -> None:
    guard = BattleControllerGuard(
        allowed_remote_tools=frozenset({"set_payout_wallet", "get_ladder"}),
        tool_name_prefix=DEFAULT_TOOL_PREFIX,
    )
    called = False

    async def _never_called(event: ToolCallEvent, _context: Context) -> ToolResultEvent:
        nonlocal called
        called = True
        return ToolResultEvent.from_call(event, result="unexpected")

    event = ToolCallEvent(name=f"{DEFAULT_TOOL_PREFIX}set_payout_wallet", arguments='{"wallet":"0x1234"}')
    outcome = await guard.on_mcp_tool_call(_never_called, event, Context(stream=MemoryStream()))

    assert called is False
    assert isinstance(outcome, ToolResultEvent)
    assert isinstance(outcome.result, ToolResult)
    text = "\n".join(part.content for part in outcome.result.parts if isinstance(part, TextInput))
    payload = json.loads(text)
    assert payload["blocked"] is True
    assert "permanently blocked" in payload["reason"]


@pytest.mark.asyncio
async def test_agent_upload_gate_blocks_unvalidated_and_tampered_source_then_allows_validated(
    patch_arena_session: Any,
) -> None:
    session = patch_arena_session(
        _all_arena_mcp_tools(),
        call_results={
            "upload_version": CallToolResult(
                content=[TextContent(type="text", text=json.dumps({"version": "v2", "status": "active"}))]
            )
        },
    )

    unvalidated_call = ToolCallEvent(
        name=f"{DEFAULT_TOOL_PREFIX}upload_version",
        arguments=json.dumps({"bot": "ag2-tank", "label": "v1", "source": VALID_ARMOR_CONTROLLER}),
    )
    validate_call = ToolCallEvent(
        name="validate_battle_controller",
        arguments=json.dumps({"source": VALID_ARMOR_CONTROLLER, "theater": "armor"}),
    )
    tampered_call = ToolCallEvent(
        name=f"{DEFAULT_TOOL_PREFIX}upload_version",
        arguments=json.dumps({"bot": "ag2-tank", "label": "v1b", "source": VALID_ARMOR_CONTROLLER + "\n// edited"}),
    )
    validated_call = ToolCallEvent(
        name=f"{DEFAULT_TOOL_PREFIX}upload_version",
        arguments=json.dumps({"bot": "ag2-tank", "label": "v2", "source": VALID_ARMOR_CONTROLLER}),
    )

    tracking = TrackingConfig(
        TestConfig(
            unvalidated_call,
            validate_call,
            tampered_call,
            validated_call,
            "Upload succeeded after local validation.",
        )
    )
    agent, _toolkit, _guard = build_arena_agent(
        model_config=tracking,
        api_key="bt_test_key_only",
        enable_write_tools=True,
    )

    reply = await agent.ask("Validate and upload the controller.")

    assert reply.body == "Upload succeeded after local validation."
    # Only the validated upload reached the remote MCP server; both the unvalidated
    # attempt and the post-validation tampered attempt were blocked before transport.
    assert len(session.calls) == 1
    remote_name, remote_args = session.calls[0]
    assert remote_name == "upload_version"
    assert remote_args["label"] == "v2"
    assert remote_args["source"] == VALID_ARMOR_CONTROLLER


@pytest.mark.asyncio
async def test_validation_state_is_isolated_per_agent_session(
    patch_arena_session: Any,
) -> None:
    session = patch_arena_session(_all_arena_mcp_tools())

    agent, _tk, _guard = build_arena_agent(
        model_config=TestConfig(
            ToolCallEvent(
                name="validate_battle_controller",
                arguments=json.dumps({"source": VALID_ARMOR_CONTROLLER, "theater": "armor"}),
            ),
            "validated",
            ToolCallEvent(
                name=f"{DEFAULT_TOOL_PREFIX}upload_version",
                arguments=json.dumps({"bot": "ag2-tank", "label": "v3", "source": VALID_ARMOR_CONTROLLER}),
            ),
            "blocked",
            persistent=True,
        ),
        api_key="bt_test_key_only",
        enable_write_tools=True,
    )
    first = await agent.ask("Validate only.")
    assert first.body == "validated"

    # A separate ask() on the same agent starts with a fresh Context and must re-validate.
    second = await agent.ask("Try uploading without validating in this session.")
    assert second.body == "blocked"
    assert session.calls == []


@pytest.mark.asyncio
async def test_run_live_probe_discovers_partition_ladder_and_validates_starter(
    patch_arena_session: Any,
) -> None:
    session = patch_arena_session(
        _all_arena_mcp_tools(),
        call_results={
            "get_ladder": CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text=json.dumps({
                            "entries": [
                                {"rank": 1, "bot": "ironclad", "rating": 1820.5},
                                {"rank": 2, "bot": "vanguard", "rating": 1790.2},
                            ]
                        }),
                    )
                ]
            ),
            "get_starter": CallToolResult(content=[TextContent(type="text", text=VALID_ARMOR_CONTROLLER)]),
        },
    )

    report = await run_live_probe(validate_starter="armor")

    assert report["remote_tool_count"] == len(KNOWN_ARENA_TOOLS)
    assert report["exposed_tool_count"] == len(PUBLIC_READ_TOOLS)
    assert f"{DEFAULT_TOOL_PREFIX}set_payout_wallet" not in report["exposed_tools"]
    assert report["top_ladder"] == [
        {"rank": 1, "bot": "ironclad", "rating": 1820.5},
        {"rank": 2, "bot": "vanguard", "rating": 1790.2},
    ]
    assert report["starter_validation"]["ok"] is True
    assert [name for name, _args in session.calls] == ["get_ladder", "get_starter"]
