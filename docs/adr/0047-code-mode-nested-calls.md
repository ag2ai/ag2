---
status: accepted
date: 2026-12-16
---

# Code Mode dispatches nested tools on the host

## Context

A remote interpreter cannot use a live dependency provider or database connection from an AG2 turn. Copying these dependencies would also expose application authority. Publishing a normal batch of tool results for each inner operation would invite another model call and send intermediate rows into the conversation.

## Decision

Resolve one implementation per name per turn using [ADR 0020](0020-tool-name-precedence.md). Direct registration and membership in a specific Code Mode catalog authorize the corresponding paths. A losing registration grants no rights to the winning implementation. Check the actual dispatch path on the host even when the model knows the name.

Bind the host callback to the active execution. Use normal registered handlers, the live invocation context and a fresh call ID. Publish ordinary single-call events with parent provenance through the same stream. The outer tool owns the batch visible to the agent loop. An inner final result terminates the program and follows the ordinary final-result path.

## Consequences

Observers see the work. Provider replay, history repair and compaction must keep internal operations out of the model conversation. The callback expires when the program ends. No public general-purpose invocation method on Context is required. Calling a subagent tool still creates a delegation with the existing event routing and accounting rules.

See [tool registration](0002-tool-composite-hierarchy.md), [event publication](0004-events-publish-via-context-send.md), [live dependencies](0007-tool-dependency-provider-from-context.md) and [delegation](0030-subagent-events-use-direct-forwarding.md).
