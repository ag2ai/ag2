# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Search and save tools, and a recall policy, for a ClickHouse Loom server.

The toolkit exposes two tools that share one ``loom.Agent``: ``loom_search``
reads the namespace with ``memory.search``, and ``loom_save`` writes one
memory with ``memory.set``. ``LoomRecallPolicy`` is an assembly policy that
runs the same search for the latest user message and adds the matches to the
prompt. It does not write.

Maintainer: zlareb1
Docs: https://docs.ag2.ai/docs/user-guide/extensions/loom/
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any

from loom.agent import Agent
from loom.session_protection import SessionProtection, automatic_for, response_roots
from loom.sync import SyncAgent
from pydantic import Field

from ag2.annotations import Context, Variable
from ag2.context import ConversationContext
from ag2.events import BaseEvent, ModelRequest, TextInput, ToolResult
from ag2.middleware import ToolMiddleware
from ag2.tools.builtin._resolve import resolve_variable
from ag2.tools.final import Toolkit, tool
from ag2.tools.final.function_tool import FunctionTool

# memory.search rejects a top_k above this bound.
_MAX_TOP_K = 500

_SEARCH_DESCRIPTION = (
    "Search this Loom namespace for memories that match a query. "
    "Returns the strongest matches, and says when Loom abstained."
)
_SAVE_DESCRIPTION = (
    "Save one memory in this Loom namespace under a stable key. "
    "Use it for a lesson, decision, or fact a later session should be able to search."
)


@dataclass(slots=True)
class LoomMemoryHit:
    """One memory returned by a Loom search.

    Attributes:
        memory_key: The key the memory is stored under.
        content: The excerpt Loom served for this hit.
        similarity: Cosine similarity of the row to the query, from 0 to 1.
        code_state: How the hit's linked code compares with the indexed head.
            Empty when the memory names no indexed code.
    """

    memory_key: str
    content: str
    similarity: float
    code_state: str = ""


@dataclass(slots=True)
class LoomSearchResponse:
    """The memories ``loom_search`` returns.

    Attributes:
        query: The query the tool sent.
        abstain: True when Loom's best hit was too weak to answer from.
        hits: Matches kept after the abstain setting, strongest first.
    """

    query: str
    abstain: bool
    hits: list[LoomMemoryHit] = field(default_factory=list)


@dataclass(slots=True)
class LoomSaveResponse:
    """The receipt ``loom_save`` returns from ``memory.set``.

    Attributes:
        memory_key: The key that was written.
        version: The stored revision, when the server sent one.
        coalesced: True when the client sent this write inside a bulk set.
        noop: True when the server stored nothing.
        conflict_verdict: The server's write-time verdict, or empty when it sent none.
    """

    memory_key: str
    version: int | None = None
    coalesced: bool = False
    noop: bool = False
    conflict_verdict: str = ""


@dataclass(frozen=True, slots=True)
class _SearchOptions:
    top_k: int
    user_id: str | None
    tags: list[str] | None
    honour_abstain: bool


def _require_async_agent(agent: Agent) -> Agent:
    """Reject a blocking client. The tools and the policy await the agent."""
    if isinstance(agent, SyncAgent):
        raise TypeError("Loom memory tools need a loom.Agent: they await the agent's calls")
    return agent


def _bounded_top_k(value: object) -> int:
    """Return ``value`` capped at Loom's search bound."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("top_k must be an integer of at least 1")
    return min(value, _MAX_TOP_K)


def _as_bool(value: object, name: str) -> bool:
    """Return ``value`` when it is a real boolean."""
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} must be a boolean")


def _optional_str(value: object, name: str) -> str | None:
    """Return a string, or None. Any other type is refused before a request."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    raise ValueError(f"{name} must be a string")


def _string_list(value: object, name: str) -> list[str] | None:
    """Return a list of strings, or None. A bare string is not a list of tags or paths."""
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a list of strings")
    items = list(value)
    if not all(isinstance(item, str) for item in items):
        raise ValueError(f"{name} must be a list of strings")
    return items


def _search_options(
    ctx: Context,
    *,
    top_k: int | Variable,
    user_id: str | Variable | None,
    tags: Sequence[str] | Variable | None,
    honour_abstain: bool | Variable,
) -> _SearchOptions:
    """Resolve constructor and factory defaults against the current context."""
    return _SearchOptions(
        top_k=_bounded_top_k(resolve_variable(top_k, ctx, param_name="top_k")),
        user_id=_optional_str(resolve_variable(user_id, ctx, param_name="user_id"), "user_id"),
        tags=_string_list(resolve_variable(tags, ctx, param_name="tags"), "tags"),
        honour_abstain=_as_bool(
            resolve_variable(honour_abstain, ctx, param_name="honour_abstain"),
            "honour_abstain",
        ),
    )


def _search_response(query: str, result: Any, *, honour_abstain: bool, top_k: int) -> LoomSearchResponse:
    """Keep the hits a caller should see, dropping weak ones when asked."""
    abstain = bool(result.abstain)
    if honour_abstain and abstain:
        return LoomSearchResponse(query=query, abstain=True)
    hits: list[LoomMemoryHit] = []
    for hit in result:
        if honour_abstain and hit.below_threshold:
            continue
        content = hit.content_excerpt.strip()
        if not content:
            continue
        hits.append(
            LoomMemoryHit(
                memory_key=hit.memory_key,
                content=content,
                similarity=hit.similarity,
                code_state=hit.code_state,
            )
        )
        if len(hits) >= top_k:
            break
    return LoomSearchResponse(query=query, abstain=abstain, hits=hits)


def _save_response(memory_key: str, result: object) -> LoomSaveResponse:
    """Read the fields ``memory.set`` documents, ignoring the rest of the receipt."""
    if not isinstance(result, dict):
        raise TypeError("memory.set returned a non-object response")
    version = result.get("version")
    verdict = result.get("conflict_verdict")
    stored_key = result.get("memory_key")
    return LoomSaveResponse(
        memory_key=stored_key if isinstance(stored_key, str) and stored_key else memory_key,
        version=version if isinstance(version, int) and not isinstance(version, bool) else None,
        coalesced=bool(result.get("coalesced")),
        noop=bool(result.get("noop")),
        conflict_verdict=verdict if isinstance(verdict, str) else "",
    )


def _latest_user_text(events: list[BaseEvent]) -> str:
    """Text of the latest request a user sent. A framework inbox message is not one."""
    latest = next(
        (event for event in reversed(events) if isinstance(event, ModelRequest) and event.origin == "user"),
        None,
    )
    if latest is None:
        return ""
    return " ".join(part.content for part in latest.parts if isinstance(part, TextInput)).strip()


async def _search_namespace(
    agent: Agent,
    query: str,
    options: _SearchOptions,
) -> LoomSearchResponse:
    """Run one ``memory.search`` of the agent's own namespace."""
    result = await agent.memory.search(
        query,
        top_k=options.top_k,
        tags=options.tags or None,
        user_id=options.user_id,
        namespace_scope="this",
        # Ask for the stored text. A large top_k otherwise comes back as a short excerpt,
        # and the ranking terms are noise in the tool result.
        bodies="full",
        explain=False,
    )
    return _search_response(query, result, honour_abstain=options.honour_abstain, top_k=options.top_k)


class LoomMemoryToolkit(Toolkit):
    """Tools that search and save memory on one Loom server.

    Pass the toolkit to an agent to register both tools, or call ``search`` and
    ``save`` to register one of them::

        async with loom.Agent(org="acme", namespace="support") as client:
            agent = Agent("assistant", config=config, tools=[LoomMemoryToolkit(client)])

    ``user_id``, ``tags``, ``top_k`` and ``honour_abstain`` are fixed by the
    application. Factory methods accept a ``Variable`` for those values so a
    conversation can supply them at call time. The model chooses the query,
    and on save the key, the text, and any file paths.

    The client has to be a ``loom.Agent``. A ``SyncAgent`` is refused: these
    tools await the call.
    """

    __slots__ = ("_agent", "_honour_abstain", "_tags", "_top_k", "_user_id")

    def __init__(
        self,
        agent: Agent,
        *,
        user_id: str | None = None,
        tags: Sequence[str] | None = None,
        top_k: int = 5,
        honour_abstain: bool = True,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> None:
        self._agent = _require_async_agent(agent)
        self._user_id = _optional_str(user_id, "user_id")
        self._tags = _string_list(None if tags is None else list(tags), "tags")
        self._top_k = _bounded_top_k(top_k)
        self._honour_abstain = _as_bool(honour_abstain, "honour_abstain")
        super().__init__(self.search(), self.save(), name="loom_memory", middleware=middleware)

    def search(
        self,
        *,
        top_k: int | Variable | None = None,
        user_id: str | Variable | None = None,
        tags: Sequence[str] | Variable | None = None,
        honour_abstain: bool | Variable | None = None,
        name: str = "loom_search",
        description: str = _SEARCH_DESCRIPTION,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> FunctionTool:
        """Build the search tool.

        Args:
            top_k: Maximum matches to return. At least 1, and at most 500.
            user_id: End user whose memories to read. None reads every user in the namespace.
            tags: Keep memories carrying any of these tags.
            honour_abstain: When True, return no hits if Loom abstains, and drop hits below its floor.
            name: Registered tool name.
            description: Registered tool description.
            middleware: Middleware for this tool.

        Returns:
            The search tool.
        """
        agent = self._agent
        chosen_top_k = self._top_k if top_k is None else top_k
        chosen_user = self._user_id if user_id is None else user_id
        chosen_tags = self._tags if tags is None else tags
        chosen_honour = self._honour_abstain if honour_abstain is None else honour_abstain

        @tool(name=name, description=description, middleware=middleware)
        async def loom_search(
            query: Annotated[str, Field(description="The memory search query.")],
            ctx: Context,
        ) -> ToolResult:
            """Search Loom and return the memories that match."""
            options = _search_options(
                ctx,
                top_k=chosen_top_k,
                user_id=chosen_user,
                tags=chosen_tags,
                honour_abstain=chosen_honour,
            )
            return ToolResult(await _search_namespace(agent, query, options))

        return loom_search

    def save(
        self,
        *,
        user_id: str | Variable | None = None,
        tags: Sequence[str] | Variable | None = None,
        name: str = "loom_save",
        description: str = _SAVE_DESCRIPTION,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> FunctionTool:
        """Build the save tool.

        Args:
            user_id: End user the memory is stored for. None lets the client decide.
            tags: Tags stamped on the memory.
            name: Registered tool name.
            description: Registered tool description.
            middleware: Middleware for this tool.

        Returns:
            The save tool.
        """
        agent = self._agent
        chosen_user = self._user_id if user_id is None else user_id
        chosen_tags = self._tags if tags is None else tags

        @tool(name=name, description=description, middleware=middleware)
        async def loom_save(
            memory_key: Annotated[str, Field(description="Stable key for this memory.")],
            value: Annotated[str, Field(description="The fact or lesson to store.")],
            ctx: Context,
            files: Annotated[
                list[str] | None,
                Field(
                    description=(
                        "Repository-relative paths this memory is about. "
                        "Omit to let Loom detect them. An empty list clears stored paths."
                    )
                ),
            ] = None,
        ) -> ToolResult:
            """Save one memory in Loom."""
            user = _optional_str(resolve_variable(chosen_user, ctx, param_name="user_id"), "user_id")
            stored_tags = _string_list(resolve_variable(chosen_tags, ctx, param_name="tags"), "tags")
            paths = _string_list(files, "files")
            saved = await agent.memory.set(
                memory_key,
                value,
                tags=stored_tags or None,
                user_id=user,
                files=paths,
            )
            return ToolResult(_save_response(memory_key, saved))

        return loom_save


class LoomRecallPolicy:
    """Assembly policy that adds Loom memories for the latest user message.

    Before each model call it runs ``memory.search`` on the namespace the
    client is bound to and appends one prompt block. With ``honour_abstain``
    it adds nothing when Loom abstains, and it leaves out hits below Loom's
    floor. The policy only reads. Saving is ``loom_save``, or a direct
    ``memory.set``.

    Put it before a trimming policy such as ``SlidingWindowPolicy`` or
    ``TokenBudgetPolicy``. Those policies can drop the user message this one
    reads, and they trim events rather than the prompt, so ``top_k`` is what
    bounds the memory block.

    Use one policy per conversation. A ``SyncAgent`` is refused.

    Attributes:
        name: Policy name used by the assembler.
    """

    name = "loom_memory"

    def __init__(
        self,
        agent: Agent,
        *,
        user_id: str | None = None,
        tags: Sequence[str] | None = None,
        top_k: int = 5,
        honour_abstain: bool = True,
    ) -> None:
        self._agent = _require_async_agent(agent)
        self._user_id = _optional_str(user_id, "user_id")
        self._tags = _string_list(None if tags is None else list(tags), "tags")
        self._top_k = _bounded_top_k(top_k)
        self._honour_abstain = _as_bool(honour_abstain, "honour_abstain")
        self._roots = response_roots(agent.transport.session_protection)

    def _protection_roots(self) -> tuple[SessionProtection, ...]:
        """Keep every session-protection root this policy has already seen."""
        current = response_roots(self._agent.transport.session_protection)
        self._roots = tuple(dict.fromkeys((*self._roots, *current)))
        return self._roots

    async def apply(
        self,
        prompts: list[str],
        events: list[BaseEvent],
        context: ConversationContext,
    ) -> tuple[list[str], list[BaseEvent]]:
        """Add a memory block, or return the prompt unchanged when nothing matches.

        Args:
            prompts: Prompt sections assembled so far.
            events: Conversation events the model will see.
            context: The current conversation. This policy does not read it.

        Returns:
            The prompts, with one Loom block appended when the search kept any
            memories, and the events unchanged.
        """
        del context
        with automatic_for(self._protection_roots()):
            query = _latest_user_text(events)
            block = await self._block(query) if query else ""
        if not block:
            return prompts, events
        return [*prompts, block], events

    async def _block(self, query: str) -> str:
        """The prompt section for ``query``, or empty when no memory is kept."""
        options = _SearchOptions(
            top_k=self._top_k,
            user_id=self._user_id,
            tags=self._tags,
            honour_abstain=self._honour_abstain,
        )
        found = await _search_namespace(self._agent, query, options)
        if not found.hits:
            return ""
        lines = "\n".join(f"- {hit.content}" for hit in found.hits)
        return "## Relevant memories from Loom\n\n" + lines
