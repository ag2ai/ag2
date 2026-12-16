# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for SupermemoryPlugin; the supermemory client is fully mocked."""

import importlib
import logging
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

import ag2.extensions.supermemory as supermemory_extension
from ag2 import Agent, Context
from ag2.events import ToolCallEvent, ToolResultEvent
from ag2.extensions.supermemory import SupermemoryPlugin
from ag2.testing import TestConfig, TrackingConfig


def _fake_client(
    profiles: dict[str, list[str]] | None = None,
    related: dict[str, list[str]] | None = None,
) -> Any:
    """A stand-in for ``AsyncSupermemory`` whose answers depend on the namespace."""
    profiles = profiles or {}
    related = related or {}

    async def profile(namespace: str, **_: Any) -> Any:
        facts = [SimpleNamespace(id=f"m{i}", memory=text) for i, text in enumerate(profiles.get(namespace, []))]
        return SimpleNamespace(profile=SimpleNamespace(static=facts, dynamic=[], buckets={}))

    async def search(namespace: str, *, query: str, **_: Any) -> Any:
        return SimpleNamespace(
            results=[SimpleNamespace(memory=text, chunk=None) for text in related.get(namespace, [])]
        )

    forgotten = SimpleNamespace(count=1, errors=[], matches=[SimpleNamespace(id="m0", memory="Lives in Paris")])
    return SimpleNamespace(
        profile=AsyncMock(side_effect=profile),
        search=AsyncMock(side_effect=search),
        add=AsyncMock(return_value=SimpleNamespace(id="doc", status="queued")),
        memories=SimpleNamespace(forget_matching=AsyncMock(return_value=forgotten)),
    )


def _calls(client: Any) -> int:
    return sum(
        mock.await_count for mock in (client.profile, client.search, client.add, client.memories.forget_matching)
    )


def _prompt(config: TrackingConfig, call: int = 0) -> str:
    return "\n".join(config.calls[call].prompt)


def ping() -> str:
    """Reply with pong."""
    return "pong"


@pytest.mark.asyncio
async def test_no_namespace_means_no_calls() -> None:
    client = _fake_client(profiles={"user_a": ["Lives in Paris"]})
    memory = SupermemoryPlugin(client=client)
    config = TrackingConfig(TestConfig("Hi!"))
    agent = Agent("assistant", config=config, plugins=[memory])

    reply = await agent.ask("Hello")
    await memory.flush()

    assert reply.body == "Hi!"
    assert _calls(client) == 0
    assert "supermemory" not in _prompt(config)


@pytest.mark.asyncio
async def test_recalls_once_per_turn_and_injects_into_every_llm_call() -> None:
    client = _fake_client(profiles={"user_a": ["Lives in Paris"]}, related={"user_a": ["Prefers trains"]})
    config = TrackingConfig(TestConfig(ToolCallEvent(name="ping", arguments="{}"), "Take the train."))
    agent = Agent("assistant", config=config, tools=[ping], plugins=[SupermemoryPlugin(client=client)])

    await agent.ask("How should I get to Lyon?", dependencies={"supermemory_namespace": "user_a"})

    assert len(config.calls) == 2
    for call in range(2):
        prompt = _prompt(config, call)
        assert "About the user:\n- Lives in Paris" in prompt
        assert "Memories related to the new message:\n- Prefers trains" in prompt
    client.profile.assert_awaited_once_with("user_a")
    client.search.assert_awaited_once_with("user_a", query="How should I get to Lyon?", limit=5)


@pytest.mark.asyncio
async def test_saves_message_and_final_reply_to_one_document_per_conversation() -> None:
    client = _fake_client()
    memory = SupermemoryPlugin(client=client)
    config = TrackingConfig(TestConfig(ToolCallEvent(name="ping", arguments="{}"), "Noted.", "Paris."))
    agent = Agent("assistant", prompt="You are helpful.", config=config, tools=[ping], plugins=[memory])
    deps = {"supermemory_namespace": "user_a"}

    reply = await agent.ask("I live in Paris.", dependencies=deps)
    follow_up = await reply.ask("Where do I live?", dependencies=deps)
    await memory.flush()

    conversation = str(reply.context.stream.id)
    assert follow_up.context.stream.id == reply.context.stream.id
    assert [call.args for call in client.add.await_args_list] == [("user_a",), ("user_a",)]
    # Only the user's message and the final reply: no system prompt, memory block or tool traffic.
    assert [call.kwargs for call in client.add.await_args_list] == [
        {"content": "User: I live in Paris.\nAssistant: Noted.", "id": conversation},
        {"content": "User: Where do I live?\nAssistant: Paris.", "id": conversation},
    ]


@pytest.mark.asyncio
async def test_users_never_see_each_others_memories() -> None:
    client = _fake_client(profiles={"user_a": ["Lives in Paris"], "user_b": ["Lives in Tokyo"]})
    memory = SupermemoryPlugin(client=client)
    config = TrackingConfig(TestConfig("Sure."))
    agent = Agent("assistant", config=config, plugins=[memory])

    await agent.ask("Where do I live?", dependencies={"supermemory_namespace": "user_a"})
    await agent.ask("Where do I live?", dependencies={"supermemory_namespace": "user_b"})
    await memory.flush()

    assert "Lives in Paris" in _prompt(config, 0)
    assert "Lives in Tokyo" not in _prompt(config, 0)
    assert "Lives in Tokyo" in _prompt(config, 1)
    assert "Lives in Paris" not in _prompt(config, 1)
    for mock, namespaces in (
        (client.profile, ["user_a", "user_b"]),
        (client.search, ["user_a", "user_b"]),
        (client.add, ["user_a", "user_b"]),
    ):
        assert [call.args[0] for call in mock.await_args_list] == namespaces


def _user_namespace(context: Context) -> str | None:
    user = context.dependencies.get("user")
    return f"user_{user.id}" if user else None


@pytest.mark.asyncio
async def test_namespace_resolver_reads_the_app_user() -> None:
    client = _fake_client(profiles={"user_42": ["Lives in Paris"]})
    config = TrackingConfig(TestConfig("Sure."))
    agent = Agent("assistant", config=config, plugins=[SupermemoryPlugin(client=client, namespace=_user_namespace)])

    await agent.ask("Hi", dependencies={"user": SimpleNamespace(id=42), "supermemory_namespace": "ignored"})

    client.profile.assert_awaited_once_with("user_42")
    assert "Lives in Paris" in _prompt(config)


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace", ["user@example.com", "user 1", "a" * 101, 123])
async def test_invalid_namespace_raises_before_any_call(namespace: Any) -> None:
    client = _fake_client()
    agent = Agent("assistant", config=TestConfig("Sure."), plugins=[SupermemoryPlugin(client=client)])

    with pytest.raises(ValueError, match="Invalid supermemory namespace"):
        await agent.ask("Hi", dependencies={"supermemory_namespace": namespace})

    assert _calls(client) == 0


@pytest.mark.asyncio
async def test_failed_read_is_logged_and_the_turn_goes_on(caplog: pytest.LogCaptureFixture) -> None:
    client = _fake_client(related={"user_a": ["Prefers trains"]})
    client.profile.side_effect = ConnectionError("supermemory is down")
    config = TrackingConfig(TestConfig("Sure."))
    agent = Agent("assistant", config=config, plugins=[SupermemoryPlugin(client=client)])

    with caplog.at_level(logging.WARNING):
        reply = await agent.ask("Hi", dependencies={"supermemory_namespace": "user_a"})

    assert reply.body == "Sure."
    assert "could not read the profile of namespace 'user_a'" in caplog.text
    assert "Prefers trains" in _prompt(config)


@pytest.mark.asyncio
async def test_failed_save_is_logged_not_raised(caplog: pytest.LogCaptureFixture) -> None:
    client = _fake_client()
    client.add.side_effect = ConnectionError("supermemory is down")
    memory = SupermemoryPlugin(client=client)
    agent = Agent("assistant", config=TestConfig("Sure."), plugins=[memory])

    with caplog.at_level(logging.WARNING):
        reply = await agent.ask("Hi", dependencies={"supermemory_namespace": "user_a"})
        await memory.flush()

    assert reply.body == "Sure."
    client.add.assert_awaited_once()
    assert "could not save the turn to namespace 'user_a'" in caplog.text


@pytest.mark.asyncio
async def test_tools_are_off_by_default() -> None:
    config = TrackingConfig(TestConfig("Sure."))
    agent = Agent("assistant", config=config, plugins=[SupermemoryPlugin(client=_fake_client())])

    await agent.ask("Hi", dependencies={"supermemory_namespace": "user_a"})

    assert config.calls[0].tools == ()


@pytest.mark.asyncio
async def test_search_and_forget_tools_use_the_turn_namespace() -> None:
    client = _fake_client(related={"user_a": ["Prefers trains"]})
    config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name="search_memory", arguments='{"query": "travel"}'),
            ToolCallEvent(name="forget_memory", arguments='{"query": "where I live"}'),
            "Done.",
        )
    )
    agent = Agent("assistant", config=config, plugins=[SupermemoryPlugin(client=client, expose_tools=True)])

    await agent.ask("Forget where I live.", dependencies={"supermemory_namespace": "user_a"})

    assert {schema.function.name for schema in config.calls[0].tools} == {"search_memory", "forget_memory"}
    client.search.assert_awaited_with("user_a", query="travel", limit=5)
    client.memories.forget_matching.assert_awaited_once_with("user_a", query="where I live", dry_run=False)
    tool_results = [
        part.content
        for event in config.calls[-1].messages
        if isinstance(event, ToolResultEvent)
        for part in event.result.parts
    ]
    assert tool_results == ["- Prefers trains", "Forgot 1 memories:\n- Lives in Paris"]


@pytest.mark.asyncio
async def test_missing_api_key_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SUPERMEMORY_API_KEY", raising=False)
    agent = Agent("assistant", config=TestConfig("Sure."), plugins=[SupermemoryPlugin()])

    with pytest.raises(ValueError, match="SUPERMEMORY_API_KEY"):
        await agent.ask("Hi", dependencies={"supermemory_namespace": "user_a"})


@pytest.mark.parametrize("search_limit", [0, 101])
def test_search_limit_is_checked(search_limit: int) -> None:
    with pytest.raises(ValueError, match="search_limit"):
        SupermemoryPlugin(client=_fake_client(), search_limit=search_limit)


def test_missing_sdk_gives_an_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "supermemory", None)
        patch.delitem(sys.modules, "ag2.extensions.supermemory.plugin")
        guarded = importlib.reload(supermemory_extension)
        try:
            with pytest.raises(ImportError, match=r'pip install "supermemory>=5\.0\.1,<6"'):
                guarded.SupermemoryPlugin()
        finally:
            patch.undo()
            importlib.reload(supermemory_extension)

    assert supermemory_extension.SupermemoryPlugin is SupermemoryPlugin
