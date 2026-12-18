# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager, suppress
from typing import Literal
from weakref import WeakValueDictionary

from ag2 import aggregate as aggregation
from ag2 import compact as compaction
from ag2.annotations import Context
from ag2.events import BaseEvent, EventLogFailed
from ag2.middleware.base import BaseMiddleware, MiddlewareFactory
from ag2.plugin import Plugin
from ag2.tools.final import tool
from ag2.utils import AGENT_CONTEXT_DEPENDENCY_KEY

from ._maintenance import _AggregationMiddlewareFactory, _CompactionMiddlewareFactory, _effective_store
from ._mutation import KnowledgeMutationScope, _require_scoped_store
from .base import KnowledgeStore
from .bootstrap import DefaultBootstrap, StoreBootstrap
from .config import KnowledgeConfig
from .constants import LOG_PREFIX
from .log import EventLogWriter


async def _mutate_knowledge(store: KnowledgeStore, action: Literal["write", "delete"], path: str, content: str) -> str:
    scope = KnowledgeMutationScope(LOG_PREFIX)
    try:
        scoped = _require_scoped_store(store)
        match action:
            case "write":
                if not content:
                    return "Error: content is required for write action."
                await scoped.write_scoped(path, content, scope=scope)
                return f"Written to {path}"
            case "delete":
                await scoped.delete_scoped(path, scope=scope)
                return f"Deleted: {path}"
    except PermissionError as exc:
        return f"Error: {exc.strerror or exc}"


class _KnowledgeTool:
    async def execute(self, action: str, ctx: Context, path: str = "/", content: str = "") -> str:
        """Manage your knowledge store.

        Actions:
            read   - Read file at path.
            write  - Write content to path.
            list   - List entries at path.
            delete - Delete entry at path.

        The /log/ directory is read-only. Deleting the store root is not allowed.
        """
        store = _effective_store(ctx)
        match action:
            case "write" | "delete" as mutation:
                return await _mutate_knowledge(store, mutation, path, content)
        if action == "read":
            result = await store.read(path)
            return result if result is not None else f"Not found: {path}"
        elif action == "list":
            entries = await store.list(path)
            if not entries:
                return f"Empty: {path}"
            skill = await store.read(f"{path.rstrip('/')}/SKILL.md")
            listing = "\n".join(entries)
            if skill:
                listing = f"{skill}\n---\n{listing}"
            return listing
        return f"Unknown action: {action}. Available: read, write, list, delete."


class _KnowledgeMiddlewareFactory:
    def __init__(self, config: KnowledgeConfig) -> None:
        self.config = config
        # Active callers own the locks; custom stores need no weakref/hash support.
        self._locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()
        self._configured_store_initialized = False

    def __call__(self, event: BaseEvent, context: Context) -> BaseMiddleware:
        return BaseMiddleware(event, context)

    @asynccontextmanager
    async def scope(self, event: BaseEvent, context: Context) -> AsyncGenerator[None]:
        store = _effective_store(context)
        actor = context.dependencies[AGENT_CONTEXT_DEPENDENCY_KEY].name
        configured_store = self.config.store
        uses_configured_store = store is configured_store
        if not uses_configured_store or not self._configured_store_initialized:
            lock = self._locks.get(id(store))
            if lock is None:
                lock = asyncio.Lock()
                self._locks[id(store)] = lock
            async with lock:
                if not uses_configured_store or not self._configured_store_initialized:
                    if not await store.exists("/.initialized"):
                        bootstrap = self.config.bootstrap or DefaultBootstrap(mention_tool=self.config.expose_tool)
                        await bootstrap.bootstrap(store, actor)
                        # Only mark the store initialized once bootstrap
                        # succeeded: writing the sentinel first would leave
                        # a half-initialized store that never bootstraps
                        # again if bootstrap fails midway.
                        await store.write("/.initialized", actor)
                    # Only the plugin's own store is memoized. Overrides use their
                    # sentinel on subsequent calls without being kept alive here.
                    if uses_configured_store:
                        self._configured_store_initialized = True
        yield
        if self.config.write_event_log:
            try:
                records = await context.stream.history._get_archive_events()
                await EventLogWriter(store).persist(context.stream.id, records)
            except Exception as exc:
                logging.getLogger(__name__).exception("Event log persistence failed for %s", actor)
                with suppress(Exception):
                    await context.send(EventLogFailed(agent=actor, error_type=type(exc).__name__, error=str(exc)))


class KnowledgePlugin(Plugin):
    """Persistent knowledge, optional model tool, and automatic maintenance.

    ``store`` is a dependency default. Explicit Agent/invocation dependencies
    override it consistently for tools, policies, bootstrap, and maintenance.
    Construction performs no store I/O; bootstrap runs on execution scope entry.

    Args:
        store: Backing knowledge store, contributed as a dependency default.
        expose_tool: Expose the model's knowledge tool (default True). Reads and
            listings are always supported; writes and deletes require explicit
            scoped mutation support from the store.
        write_event_log: Persist the final stream log (default True).
        bootstrap: Custom store initialization, or the default layout when None.
        compact: Optional history compaction strategy.
        compact_trigger: Firing rules for the compaction strategy; required with ``compact``.
        aggregate: Optional memory aggregation strategy; required by an active ``aggregate_trigger``.
        aggregate_trigger: Firing rules for the aggregation strategy.

    Raises:
        ValueError: If a strategy and its trigger are not configured together.

    At most one KnowledgePlugin may apply to an agent invocation (constructor
    and invocation plugins combined). A delegated worker's own KnowledgePlugin
    takes precedence over the store inherited from its parent.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        *,
        expose_tool: bool = True,
        write_event_log: bool = True,
        bootstrap: StoreBootstrap | None = None,
        compact: "compaction.CompactStrategy | None" = None,
        compact_trigger: "compaction.CompactTrigger | None" = None,
        aggregate: "aggregation.AggregateStrategy | None" = None,
        aggregate_trigger: "aggregation.AggregateTrigger | None" = None,
    ) -> None:
        config = KnowledgeConfig(
            store=store,
            expose_tool=expose_tool,
            write_event_log=write_event_log,
            bootstrap=bootstrap,
            compact=compact,
            compact_trigger=compact_trigger,
            aggregate=aggregate,
            aggregate_trigger=aggregate_trigger,
        )
        super().__init__(
            dependencies={KnowledgeStore: store},
            tools=[tool(_KnowledgeTool().execute, name="knowledge")] if expose_tool else [],
            middleware=_knowledge_middleware(config),
        )


def _knowledge_middleware(config: KnowledgeConfig) -> list[MiddlewareFactory]:
    factories: list[MiddlewareFactory] = [_KnowledgeMiddlewareFactory(config)]
    if config.compact is not None:
        if config.compact_trigger is None:
            raise ValueError("Knowledge compaction requires compact_trigger alongside compact.")
        factories.append(_CompactionMiddlewareFactory(config.compact, config.compact_trigger))
    if (trigger := config.aggregate_trigger) and (
        trigger.every_n_turns > 0 or trigger.every_n_events > 0 or trigger.on_end
    ):
        if config.aggregate is None:
            raise ValueError("Knowledge aggregate_trigger requires an aggregate strategy.")
        factories.append(_AggregationMiddlewareFactory(config.aggregate, trigger))
    return factories


def validate_knowledge_middleware(factories: Iterable[MiddlewareFactory]) -> None:
    """Reject more than one knowledge configuration in one execution scope.

    Every KnowledgePlugin contributes a store default and a ``knowledge`` tool;
    a second one would silently lose both to the first, so it is an error.
    """
    knowledge = [f for f in factories if isinstance(f, _KnowledgeMiddlewareFactory)]
    if len(knowledge) < 2:
        return
    raise ValueError(
        "Only one KnowledgePlugin may apply to an agent invocation; combine stores in one KnowledgeStore instead."
    )
