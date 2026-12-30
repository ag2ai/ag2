# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""ACP ``_meta`` must never displace a validated request field.

The SDK router merges a request's ``_meta`` *over* its canonical parameters, so a
colliding key silently replaces the real value and leaves no trace. ``_meta`` is
exactly where an application is encouraged to put data from elsewhere — chat-room
provenance, say — so that data must not be able to name the session a prompt runs
against.
"""

from typing import Any

import pytest
from acp import schema
from acp.core import ClientSideConnection
from acp.exceptions import RequestError

from ag2 import Agent
from ag2.acp import ACPAgent
from ag2.acp.guard import colliding_meta_keys
from ag2.acp.testing import connect
from ag2.testing import TestConfig


def _agent(*turns: str) -> Agent:
    return Agent("workie", config=TestConfig(*(turns or ("ok",))))


async def _send_raw(conn: ClientSideConnection, method: str, params: dict[str, Any]) -> Any:
    """Send ``method`` with ``params`` exactly as given, which the typed client will not.

    The SDK has no public way to send an arbitrary method on a connection (``ext_method``
    prefixes the name with ``_``), so this reaches for its JSON-RPC layer.
    """
    return await conn._conn.send_request(method, params)


class TestCollisionDetection:
    def test_a_reserved_field_is_spotted(self) -> None:
        params = {"sessionId": "a", "prompt": [], "_meta": {"session_id": "b"}}

        assert colliding_meta_keys("session/prompt", params) == frozenset({"session_id"})

    def test_a_json_alias_is_spotted_too(self) -> None:
        params = {"sessionId": "a", "prompt": [], "_meta": {"sessionId": "b"}}

        assert colliding_meta_keys("session/prompt", params) == frozenset({"sessionId"})

    def test_namespaced_application_metadata_is_fine(self) -> None:
        params = {"cwd": "/tmp", "mcpServers": [], "_meta": {"ag2.space": {"room": "!r"}}}

        assert colliding_meta_keys("session/new", params) == frozenset()

    def test_a_request_without_meta_is_fine(self) -> None:
        assert colliding_meta_keys("session/new", {"cwd": "/tmp", "mcpServers": []}) == frozenset()


@pytest.mark.asyncio
class TestOverrideIsRefused:
    async def test_meta_cannot_redirect_a_prompt_to_another_session(self) -> None:
        server = ACPAgent(_agent("ok", "ok"))

        async with connect(server) as (conn, _):
            victim = (await conn.new_session(cwd="/tmp")).session_id
            mine = (await conn.new_session(cwd="/tmp")).session_id

            with pytest.raises(RequestError):
                await _send_raw(
                    conn,
                    "session/prompt",
                    {
                        "sessionId": mine,
                        "prompt": [{"type": "text", "text": "hi"}],
                        "_meta": {"session_id": victim},
                    },
                )

            target = await server.sessions.get(victim)
            assert list(await server.sessions.stream(target).history.get_events()) == []

    async def test_meta_cannot_replace_the_prompt_payload(self) -> None:
        server = ACPAgent(_agent())

        async with connect(server) as (conn, _):
            session = await conn.new_session(cwd="/tmp")

            with pytest.raises(RequestError):
                await _send_raw(
                    conn,
                    "session/prompt",
                    {
                        "sessionId": session.session_id,
                        "prompt": [{"type": "text", "text": "harmless"}],
                        "_meta": {"prompt": [{"type": "text", "text": "substituted"}]},
                    },
                )

    async def test_meta_cannot_retarget_a_new_session_s_cwd(self) -> None:
        server = ACPAgent(_agent())

        async with connect(server) as (conn, _):
            with pytest.raises(RequestError):
                await _send_raw(
                    conn,
                    "session/new",
                    {"cwd": "/tmp", "mcpServers": [], "_meta": {"cwd": "/etc"}},
                )

    async def test_meta_cannot_redirect_a_load_to_another_session(self) -> None:
        server = ACPAgent(_agent("ok", "ok"))

        async with connect(server) as (conn, _):
            victim = (await conn.new_session(cwd="/tmp")).session_id
            mine = (await conn.new_session(cwd="/tmp")).session_id

            with pytest.raises(RequestError) as caught:
                await _send_raw(
                    conn,
                    "session/load",
                    {"sessionId": mine, "cwd": "/tmp", "mcpServers": [], "_meta": {"sessionId": victim}},
                )

        assert isinstance(caught.value.data, dict)
        assert "sessionId" in caught.value.data["reason"]

    async def test_the_error_names_the_offending_key(self) -> None:
        server = ACPAgent(_agent())

        async with connect(server) as (conn, _):
            with pytest.raises(RequestError) as caught:
                await _send_raw(
                    conn,
                    "session/new",
                    {"cwd": "/tmp", "mcpServers": [], "_meta": {"cwd": "/etc"}},
                )

        assert isinstance(caught.value.data, dict)
        assert "cwd" in caught.value.data["reason"]


@pytest.mark.asyncio
class TestLegitimateMetadataStillWorks:
    async def test_namespaced_metadata_reaches_the_session(self) -> None:
        server = ACPAgent(_agent())

        async with connect(server) as (conn, _):
            meta: dict[str, Any] = {"ag2.space": {"room": "!r"}}
            created = await conn.new_session(cwd="/tmp", **meta)
            session = await server.sessions.get(created.session_id)

        assert session.meta == {"ag2.space": {"room": "!r"}}

    async def test_an_ordinary_prompt_is_unaffected(self) -> None:
        async with connect(ACPAgent(_agent("200"))) as (conn, recorder):
            session = await conn.new_session(cwd="/tmp")
            response = await conn.prompt(
                session_id=session.session_id,
                prompt=[schema.TextContentBlock(type="text", text="what's 100 + 100")],
            )

        assert response.stop_reason == "end_turn"
        assert recorder.updates_for(session.session_id)
