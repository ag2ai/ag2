# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import os
import re
from collections.abc import Awaitable, Callable
from typing import TypeAlias, TypeVar

from supermemory import AsyncSupermemory, ProfileResponse, SearchResponse

from ag2.annotations import Context
from ag2.assembly import AssemblyPolicy
from ag2.context import ConversationContext
from ag2.events import BaseEvent, ModelRequest, ModelResponse, TextInput
from ag2.middleware import AgentTurn, BaseMiddleware, Middleware
from ag2.plugin import Plugin
from ag2.tools import tool

logger = logging.getLogger(__name__)

NAMESPACE_DEPENDENCY = "supermemory_namespace"
"""The ``dependencies`` key the plugin reads the turn's namespace from."""

# supermemory's namespace format, from the path parameter of every ``/ns/{namespace}`` route.
_NAMESPACE_PATTERN = re.compile(r"[a-zA-Z0-9_:-]{1,100}")

_T = TypeVar("_T")

NamespaceResolver: TypeAlias = Callable[[ConversationContext], str | None]


class SupermemoryPlugin(Plugin):
    """Long-term memory from supermemory, in one namespace per end user.

    Each turn, the plugin reads the user's profile and the memories that match
    the new message, once, and adds them to the system prompt of every LLM call
    in the turn. After the reply it saves the user's message and the final
    reply in the background, appending them to one supermemory document per
    conversation, and supermemory extracts the facts from it.

    The namespace comes from ``dependencies["supermemory_namespace"]``, or from
    ``namespace`` when given. A turn without a namespace makes no supermemory
    calls at all; there is no shared fallback.

    Args:
        api_key: supermemory API key. Defaults to the ``SUPERMEMORY_API_KEY``
            environment variable, read on first use.
        client: A configured ``AsyncSupermemory`` client to use instead of
            building one from ``api_key``.
        namespace: Returns the turn's namespace from its context, for example
            from the authenticated user in your own dependencies. Defaults to
            reading ``dependencies["supermemory_namespace"]``.
        search_limit: How many memories to retrieve for each new message, 1 to 100.
        expose_tools: Also give the model ``search_memory`` and
            ``forget_memory`` tools. Off by default.

    Raises:
        ValueError: If ``search_limit`` is outside 1 to 100.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        client: AsyncSupermemory | None = None,
        namespace: NamespaceResolver | None = None,
        search_limit: int = 5,
        expose_tools: bool = False,
    ) -> None:
        if not 1 <= search_limit <= 100:
            raise ValueError(f"search_limit must be between 1 and 100, got {search_limit}.")

        self._api_key = api_key
        self._client = client
        self._resolve_namespace_from = namespace
        self._search_limit = search_limit
        # Hands the turn's memory block from the middleware to the policy. A
        # per-plugin key keeps a delegated worker from reading its parent's block.
        self._block_key = object()
        self._pending_saves: set[asyncio.Task[None]] = set()

        memory_tools = _MemoryTools(self)
        super().__init__(
            middleware=[Middleware(_SupermemoryMiddleware, memory=self)],
            tools=[
                tool(memory_tools.search_memory, name="search_memory"),
                tool(memory_tools.forget_memory, name="forget_memory"),
            ]
            if expose_tools
            else [],
        )
        self.add_policy(_SupermemoryPolicy(self._block_key))

    async def flush(self) -> None:
        """Wait for turn saves that are still running.

        Saves run in the background so a reply never waits on them. A short
        script should call this before it exits, or the event loop may cancel
        the last save.
        """
        if self._pending_saves:
            await asyncio.wait(set(self._pending_saves))

    def _namespace(self, context: ConversationContext) -> str | None:
        if self._resolve_namespace_from is not None:
            namespace = self._resolve_namespace_from(context)
        else:
            namespace = context.dependencies.get(NAMESPACE_DEPENDENCY)
        if not namespace:
            return None
        if not isinstance(namespace, str) or not _NAMESPACE_PATTERN.fullmatch(namespace):
            raise ValueError(
                f"Invalid supermemory namespace {namespace!r}: use 1 to 100 letters, digits, '_', ':' or '-'."
            )
        return namespace

    def _supermemory(self) -> AsyncSupermemory:
        if self._client is None:
            api_key = self._api_key or os.environ.get("SUPERMEMORY_API_KEY")
            if not api_key:
                raise ValueError("SupermemoryPlugin needs an API key: pass api_key= or set SUPERMEMORY_API_KEY.")
            self._client = AsyncSupermemory(api_key=api_key)
        return self._client

    def _save_in_background(self, context: ConversationContext, namespace: str, content: str) -> None:
        save = _save(self._supermemory(), namespace, content, conversation_id=str(context.stream.id))
        task = context.spawn_background(save)
        self._pending_saves.add(task)
        task.add_done_callback(self._pending_saves.discard)


class _SupermemoryMiddleware(BaseMiddleware):
    """Recalls once before the turn and saves after it."""

    def __init__(self, event: BaseEvent, context: Context, *, memory: SupermemoryPlugin) -> None:
        super().__init__(event, context)
        self._memory = memory

    async def on_turn(self, call_next: AgentTurn, event: BaseEvent, context: Context) -> ModelResponse:
        namespace = self._memory._namespace(context)
        message = _message_text(event)
        if namespace is None or not message:
            return await call_next(event, context)

        block = await _recall(self._memory._supermemory(), namespace, message, self._memory._search_limit)
        key = self._memory._block_key
        if block:
            context.dependencies[key] = block
        try:
            response = await call_next(event, context)
        finally:
            context.dependencies.pop(key, None)

        if reply := response.content:
            self._memory._save_in_background(context, namespace, f"User: {message}\nAssistant: {reply}")
        return response


class _SupermemoryPolicy(AssemblyPolicy):
    """Adds the turn's memory block to the prompt of every LLM call in the turn."""

    name = "supermemory"

    def __init__(self, block_key: object) -> None:
        self._block_key = block_key

    async def apply(
        self,
        prompts: list[str],
        events: list[BaseEvent],
        context: ConversationContext,
    ) -> tuple[list[str], list[BaseEvent]]:
        block = context.dependencies.get(self._block_key)
        if block:
            prompts = [*prompts, block]
        return prompts, events


class _MemoryTools:
    def __init__(self, memory: SupermemoryPlugin) -> None:
        self._memory = memory

    async def search_memory(self, query: str, ctx: Context) -> str:
        """Search what you remember about the user. `query` says what to look for, in plain words."""
        namespace = self._memory._namespace(ctx)
        if namespace is None:
            return "Long-term memory is off for this conversation."
        response = await self._memory._supermemory().search(namespace, query=query, limit=self._memory._search_limit)
        found = [f"- {text}" for result in response.results if (text := result.memory or result.chunk)]
        return "\n".join(found) or "No matching memories."

    async def forget_memory(self, query: str, ctx: Context) -> str:
        """Forget memories the user asked you to forget. `query` describes them in plain words."""
        namespace = self._memory._namespace(ctx)
        if namespace is None:
            return "Long-term memory is off for this conversation."
        result = await self._memory._supermemory().memories.forget_matching(namespace, query=query, dry_run=False)
        if not result.count:
            return "Nothing matched, so nothing was forgotten."
        return f"Forgot {result.count} memories:\n" + "\n".join(f"- {match.memory}" for match in result.matches)


def _message_text(event: BaseEvent) -> str:
    if not isinstance(event, ModelRequest):
        return ""
    return "\n".join(part.content for part in event.parts if isinstance(part, TextInput)).strip()


async def _recall(client: AsyncSupermemory, namespace: str, query: str, limit: int) -> str:
    profile, search = await asyncio.gather(
        _logged(client.profile(namespace), "read the profile of", namespace),
        _logged(client.search(namespace, query=query, limit=limit), "search", namespace),
    )
    return _memory_block(profile, search)


async def _logged(call: Awaitable[_T], action: str, namespace: str) -> _T | None:
    """Memory never fails a turn: a failed read is logged and the turn goes on without it."""
    try:
        return await call
    except Exception:
        logger.warning("supermemory: could not %s namespace %r", action, namespace, exc_info=True)
        return None


async def _save(client: AsyncSupermemory, namespace: str, content: str, *, conversation_id: str) -> None:
    # Reusing the conversation's id appends this turn to the same document.
    try:
        await client.add(namespace, content=content, id=conversation_id)
    except Exception:
        logger.warning("supermemory: could not save the turn to namespace %r", namespace, exc_info=True)


def _memory_block(profile: ProfileResponse | None, search: SearchResponse | None) -> str:
    about = [fact.memory for fact in profile.profile.static] if profile else []
    recent = [fact.memory for fact in profile.profile.dynamic] if profile else []
    seen = {*about, *recent}
    related: list[str] = []
    for result in search.results if search else ():
        text = result.memory or result.chunk
        if text and text not in seen:
            seen.add(text)
            related.append(text)

    sections = [
        f"{title}\n" + "\n".join(f"- {text}" for text in texts)
        for title, texts in (
            ("About the user:", about),
            ("Recent context:", recent),
            ("Memories related to the new message:", related),
        )
        if texts
    ]
    if not sections:
        return ""
    return "## Long-term memory (supermemory)\n\n" + "\n\n".join(sections)
