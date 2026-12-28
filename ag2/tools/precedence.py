# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Iterable, Iterator
from copy import copy
from dataclasses import dataclass, field

from ag2.annotations import Context

from .builtin.tool_search import ToolSearchTool, ToolSearchToolSchema
from .code.mode import CodeModeTool
from .final import FunctionToolSchema, Toolkit
from .schemas import ToolSchema
from .tool import Tool

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ResolvedTools:
    """The tools a turn registers and the schemas it exposes, one tool per callable name."""

    tools: list[Tool]
    schemas: list[ToolSchema]
    known_tools: set[str]
    nested_targets: dict[str, tuple[object, ...]] = field(default_factory=dict)


@dataclass(slots=True, eq=False)
class _Leaf:
    tool: Tool
    keys: list[tuple[str, bool]]
    """``(name, is_function)`` for each schema: function name, or built-in type."""
    source: str
    declarations: tuple[object, ...]
    program_only: bool = False


async def resolve_tools(tools: Iterable[Tool], context: Context) -> ResolvedTools:
    """Resolve ``tools`` so that every name the model can call belongs to one tool.

    The model calls a tool by name and a ``ToolCallEvent`` reaches every tool
    subscribed to that name, so a turn keeps exactly one tool per name. Toolkits
    are resolved member by member, after they discover their tools.

    Precedence, when two tools share a name:

    * Tools declared in code override each other in order: the later one wins,
      like a dict update, with a warning. Built-in tools count as declared in code.
    * A tool a remote peer provides at runtime (an MCP server's tool, a tool a
      client sends) never overrides one declared in code, wherever it sits; it
      is dropped with a warning.
    * Between two remote peers, the first one's tool wins; the other is
      dropped with a warning.

    Built-in schemas of one type may repeat (e.g. several ``MCPServerTool``
    servers); only a function name clashes with them. A dropped tool is not
    registered, so it never receives a call.
    """
    declared = list(tools)
    leaves: list[_Leaf] = []
    for index, tool in enumerate(declared):
        declared[index] = await _collect_leaves(tool, context, "", leaves)

    selected, targets = _select(leaves)
    keep = iter(selected)
    resolved = [pruned for tool in declared if (pruned := _prune(tool, keep, targets)) is not None]

    schemas = [schema for tool in resolved for schema in await tool.schemas(context)]
    # Tool search is a provider signal, not a local subscriber for an
    # ordinary function call named "tool_search".
    known_tools = {
        s.function.name if isinstance(s, FunctionToolSchema) else s.type
        for s in schemas
        if not isinstance(s, ToolSearchToolSchema)
    }
    return ResolvedTools(resolved, schemas, known_tools, targets)


async def _collect_leaves(
    tool: Tool, context: Context, parent: str, out: list[_Leaf], ancestors: tuple[object, ...] = ()
) -> Tool:
    declarations = (tool._registration_key, *ancestors)
    source = f"{parent}{type(tool).__name__}({tool.name!r})"
    if isinstance(tool, Toolkit | ToolSearchTool):
        # A toolkit may discover its members here (e.g. ``MCPToolkit``).
        await tool.schemas(context)
        # Another turn may rediscover different members while a later tool's
        # schemas are awaited. Selection, pruning and registration must all
        # operate on the members discovered for this turn, including nesting.
        snapshot = tool._snapshot()
        members = tuple(snapshot._tools.items())
        snapshot._tools = {
            name: await _collect_leaves(child, context, f"{source} > ", out, declarations) for name, child in members
        }
        return snapshot

    keys = [
        (s.function.name, True) if isinstance(s, FunctionToolSchema) else (s.type, False)
        for s in await tool.schemas(context)
    ]
    out.append(_Leaf(tool, keys, source, declarations))
    return tool


def _with_catalogs(leaves: list[_Leaf]) -> Iterable[_Leaf]:
    """Include program methods in precedence, without creating direct registrations.

    An overridden executor must not shadow other tools through its unused catalog.
    CodeModeTool is local, so only a later local declaration can displace it.
    """
    if not any(isinstance(leaf.tool, CodeModeTool) for leaf in leaves):
        return leaves
    claimed: set[str] = set()
    expanded: list[_Leaf] = []
    for leaf in reversed(leaves):
        if isinstance(leaf.tool, CodeModeTool) and leaf.tool.name not in claimed:
            for name, function in reversed(leaf.tool._functions.items()):
                source = f"{leaf.source} > {type(function).__name__}({name!r})"
                expanded.append(
                    _Leaf(function, [(name, True)], source, (function._registration_key,), program_only=True)
                )
                if function.declared_in_code:
                    claimed.add(name)
        expanded.append(leaf)
        if leaf.tool.declared_in_code:
            claimed.update(name for name, _ in leaf.keys)
    return reversed(expanded)


def _select(leaves: list[_Leaf]) -> tuple[list[bool], dict[str, tuple[object, ...]]]:
    """Whether each leaf, in order, keeps its place in the turn."""
    owners: dict[str, list[tuple[_Leaf, bool]]] = {}
    kept: list[_Leaf] = []
    for leaf in _with_catalogs(leaves):
        rivals: list[_Leaf] = []
        for name, is_function in leaf.keys:
            for rival, rival_is_function in owners.get(name, ()):
                if (is_function or rival_is_function) and rival not in rivals:
                    rivals.append(rival)

        # Sharing a declaration adds a path to the same handler. Keep its
        # direct registration, whichever path appeared first.
        if len(rivals) == 1 and (leaf.program_only or rivals[0].program_only):
            rival = rivals[0]
            if leaf.tool._registration_key == rival.tool._registration_key:
                if leaf.program_only:
                    continue
                kept.remove(rival)
                del owners[leaf.tool.name]
                rivals.clear()

        # A tool declared in code wins over every rival; a tool a remote peer
        # provides loses to any rival already in place.
        if rivals and not leaf.tool.declared_in_code:
            _report(rivals[0], leaf)
            continue

        for rival in rivals:
            _report(leaf, rival)
            kept.remove(rival)
            for entries in owners.values():
                entries[:] = [entry for entry in entries if entry[0] is not rival]

        kept.append(leaf)
        for name, is_function in leaf.keys:
            owners.setdefault(name, []).append((leaf, is_function))

    # Repeated builtins are valid provider schemas, not unique host recipients.
    targets = {name: entries[0][0].declarations for name, entries in owners.items() if len(entries) == 1}
    return [leaf in kept for leaf in leaves], targets


def _report(winner: _Leaf, loser: _Leaf) -> None:
    name = next(n for n, _ in loser.keys if any(n == w for w, _ in winner.keys))
    if loser.tool.declared_in_code:
        logger.warning("Tool `%s` from %s is overridden by %s.", name, loser.source, winner.source)
    elif winner.tool.declared_in_code:
        logger.warning(
            "Tool `%s` provided by %s is ignored: %s declares a tool with that name, "
            "and tools declared in code take precedence over tools a remote peer provides.",
            name,
            loser.source,
            winner.source,
        )
    else:
        logger.warning(
            "Tool `%s` provided by %s is ignored: %s already provides it. "
            "If the tools come from MCP servers, set `tool_name_prefix` on a server config to keep both.",
            name,
            loser.source,
            winner.source,
        )


def _prune(tool: Tool, keep: Iterator[bool], targets: dict[str, tuple[object, ...]]) -> Tool | None:
    """``tool`` without the members dropped by :func:`_select`; ``None`` if it is dropped itself.

    Walks members in the order :func:`_collect_leaves` did, consuming one flag per leaf.
    """
    if not isinstance(tool, Toolkit | ToolSearchTool):
        if not next(keep):
            return None
        return tool._for_turn(targets) if isinstance(tool, CodeModeTool) else tool

    members = {name: _prune(child, keep, targets) for name, child in tool._tools.items()}
    if all(member is child for member, child in zip(members.values(), tool.tools, strict=True)):
        return tool

    pruned = copy(tool)
    pruned._tools = {name: member for name, member in members.items() if member is not None}
    return pruned
