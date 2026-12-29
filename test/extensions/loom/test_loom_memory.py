# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("loom")

from loom.agent import Agent
from loom.memory import MemorySearchHit, MemorySearchResult
from loom.sync import SyncAgent

from ag2 import Context, Variable
from ag2.events import BaseEvent, ModelRequest, TextInput
from ag2.extensions.loom import LoomMemoryHit, LoomMemoryToolkit, LoomRecallPolicy, LoomSaveResponse, LoomSearchResponse
from ag2.tools import ToolResult
from test.extensions.tools.search._helpers import functions, invoke


class _Transport:
    def __init__(self) -> None:
        self.session_protection = None


class _Blocking(SyncAgent):
    def __init__(self) -> None:
        """Skip the real client. The type check only needs the subclass."""


class FakeLoom:
    """Stand-in for ``loom.Agent`` with the two methods the extension calls."""

    def __init__(self) -> None:
        self.transport = _Transport()
        self.memory = self
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.result = MemorySearchResult([])
        self.saved: dict[str, object] = {"version": 2, "conflict_verdict": "clear", "noop": False}
        self.receipt: object | None = None

    async def search(self, query: str, **kwargs: object) -> MemorySearchResult:
        self.calls.append((query, kwargs))
        return self.result

    async def set(self, memory_key: str, value: object, **kwargs: object) -> object:
        self.calls.append((memory_key, {"value": value, **kwargs}))
        if self.receipt is not None:
            return self.receipt
        return {"memory_key": memory_key, **self.saved}


def _hit(
    key: str,
    content: str,
    *,
    similarity: float = 0.9,
    below: bool = False,
    code_state: str = "",
) -> MemorySearchHit:
    return MemorySearchHit(
        key,
        "semantic",
        content,
        similarity=similarity,
        below_threshold=below,
        code_state=code_state,
    )


def _agent(client: FakeLoom | _Blocking) -> Agent:
    """The stand-ins only implement the calls the extension makes."""
    return cast(Agent, client)


@pytest.fixture
def client() -> FakeLoom:
    return FakeLoom()


def test_sync_agent_is_refused() -> None:
    blocking = _agent(_Blocking())
    with pytest.raises(TypeError, match="loom.Agent"):
        LoomMemoryToolkit(blocking)
    with pytest.raises(TypeError, match="loom.Agent"):
        LoomRecallPolicy(blocking)


def test_top_k_must_be_at_least_one(client: FakeLoom) -> None:
    agent = _agent(client)
    with pytest.raises(ValueError, match="top_k"):
        LoomMemoryToolkit(agent, top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        LoomRecallPolicy(agent, top_k=False)


@pytest.mark.asyncio
class TestTools:
    async def test_schema_exposes_query_and_save_fields(self, client: FakeLoom, context: Context) -> None:
        toolkit = LoomMemoryToolkit(_agent(client))
        search, save = await functions(toolkit, context)

        assert (search.name, save.name) == ("loom_search", "loom_save")
        assert search.parameters == {
            "type": "object",
            "required": ["query"],
            "properties": {"query": IsPartialDict({"type": "string", "description": "The memory search query."})},
        }
        assert save.parameters == IsPartialDict({
            "type": "object",
            "required": ["memory_key", "value"],
            "properties": IsPartialDict({
                "memory_key": IsPartialDict({"type": "string"}),
                "value": IsPartialDict({"type": "string"}),
                "files": IsPartialDict({
                    "anyOf": [{"items": {"type": "string"}, "type": "array"}, {"type": "null"}],
                    "default": None,
                }),
            }),
        })

    async def test_search_sends_the_namespace_and_keeps_hits(self, client: FakeLoom) -> None:
        client.result = MemorySearchResult([
            _hit("deploy_window", "Deploys run Tue and Thu.", code_state="fresh"),
            _hit("blank", "  "),
            _hit("weak", "ignore me", below=True),
        ])
        toolkit = LoomMemoryToolkit(_agent(client), user_id="alice", tags=["ops"], top_k=5)

        result = await invoke(toolkit, "loom_search", {"query": "when can we deploy?"})

        assert client.calls == [
            (
                "when can we deploy?",
                {
                    "top_k": 5,
                    "tags": ["ops"],
                    "user_id": "alice",
                    "namespace_scope": "this",
                    "bodies": "full",
                    "explain": False,
                },
            )
        ]
        assert result == ToolResult(
            LoomSearchResponse(
                "when can we deploy?",
                False,
                [LoomMemoryHit("deploy_window", "Deploys run Tue and Thu.", 0.9, "fresh")],
            )
        )

    async def test_abstain_returns_no_hits(self, client: FakeLoom) -> None:
        client.result = MemorySearchResult([_hit("deploy_window", "Tue and Thu.")], abstain=True)
        toolkit = LoomMemoryToolkit(_agent(client))

        result = await invoke(toolkit, "loom_search", {"query": "deploy"})

        assert result == ToolResult(LoomSearchResponse("deploy", True))

    async def test_missing_variable_does_not_search(self, client: FakeLoom) -> None:
        search = LoomMemoryToolkit(_agent(client)).search(user_id=Variable("user_id"))

        with pytest.raises(KeyError, match="user_id"):
            await invoke(search, "loom_search", {"query": "deploy"})

        assert client.calls == []

    async def test_save_forwards_key_text_and_files(self, client: FakeLoom) -> None:
        client.saved = {"version": 4, "conflict_verdict": "clear", "noop": False, "coalesced": True}
        toolkit = LoomMemoryToolkit(_agent(client), user_id="alice", tags=["ops"])

        result = await invoke(
            toolkit,
            "loom_save",
            {"memory_key": "deploy_window", "value": "Tue and Thu only.", "files": ["docs/deploy.md"]},
        )

        assert client.calls == [
            (
                "deploy_window",
                {
                    "value": "Tue and Thu only.",
                    "tags": ["ops"],
                    "user_id": "alice",
                    "files": ["docs/deploy.md"],
                },
            )
        ]
        assert result == ToolResult(
            LoomSaveResponse("deploy_window", version=4, coalesced=True, conflict_verdict="clear")
        )

    async def test_non_object_save_receipt_is_refused(self, client: FakeLoom) -> None:
        client.receipt = ["nope"]

        with pytest.raises(TypeError, match="non-object"):
            await invoke(LoomMemoryToolkit(_agent(client)), "loom_save", {"memory_key": "k", "value": "v"})


@pytest.mark.asyncio
class TestRecall:
    async def test_latest_user_message_is_added_to_the_prompt(self, client: FakeLoom, context: Context) -> None:
        client.result = MemorySearchResult([_hit("deploy_window", "Deploys run Tue and Thu.")])
        policy = LoomRecallPolicy(_agent(client), user_id="alice", top_k=3)
        events: list[BaseEvent] = [
            ModelRequest([TextInput("older question")]),
            ModelRequest([TextInput("system note")], origin="service"),
            ModelRequest([TextInput("When is the deploy window?")]),
        ]

        prompts, returned = await policy.apply(["You are helpful."], events, context)

        assert returned is events
        assert prompts == [
            "You are helpful.",
            "## Relevant memories from Loom\n\n- Deploys run Tue and Thu.",
        ]
        assert client.calls == [
            (
                "When is the deploy window?",
                {
                    "top_k": 3,
                    "tags": None,
                    "user_id": "alice",
                    "namespace_scope": "this",
                    "bodies": "full",
                    "explain": False,
                },
            )
        ]

    async def test_abstain_and_inbox_messages_do_not_add_a_block(self, client: FakeLoom, context: Context) -> None:
        client.result = MemorySearchResult([_hit("deploy_window", "Tue and Thu.")], abstain=True)
        policy = LoomRecallPolicy(_agent(client))
        user_turn: list[BaseEvent] = [ModelRequest([TextInput("deploy?")])]
        inbox: list[BaseEvent] = [ModelRequest([TextInput("inbox")], origin="service")]

        abstained, _ = await policy.apply([], user_turn, context)
        skipped, _ = await policy.apply([], inbox, context)

        assert abstained == []
        assert skipped == []
        assert len(client.calls) == 1
