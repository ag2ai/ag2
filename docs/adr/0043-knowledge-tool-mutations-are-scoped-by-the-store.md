---
status: proposed
date: 2026-12-10
---

# 0043. Knowledge tool mutations are scoped by the store

## Context

`KnowledgePlugin` exposes the same store to the `knowledge` tool that the framework uses for event logs. Protecting `/log/` with a check in the tool would authorize a virtual string before the backend resolves the actual target. On disk these need not identify the same location.

## Decision

The tool requests writes and deletes through `ScopedKnowledgeStore` with a `KnowledgeMutationScope` that protects `/log/`. The backend enforces the scope against the same target it mutates. Literal-key backends use the checked key; the disk backend also checks the resolved filesystem target. Locking forwards the scope to the wrapped store rather than authorizing on its behalf. Both scoped methods must be callable and declared on the concrete class; inheritance alone cannot opt a subclass in, because it may change ordinary mutation behavior or path resolution.

## Consequences

The ordinary `KnowledgeStore` interface and `EventLogWriter` remain unchanged, and the tool can still read and list the log. A custom store without scoped mutations is read-only through the tool; it does not fall back to unrestricted writes. This protects the model-tool interface, not mutations by application code or separate processes with access to the backing store. For disk stores, the application must not configure log entries that point to tool-writable files outside the log directory. Scoped disk operations reject crossing mounts inside the store. Linux checks its mount table so that it does not mistake a same-filesystem bind mount for an ordinary path.
