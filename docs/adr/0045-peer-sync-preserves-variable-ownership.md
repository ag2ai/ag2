---
status: proposed
date: 2026-12-13
---

# 0045. Peer sync preserves variable ownership

## Context

[ADR 0031](0031-root-declares-shared-variable-names.md) defines ownership inside a local delegation tree. Protocol peers are not branches of that tree, but existing integrations use conversation variables to exchange ordinary state in both directions.

## Decision

For A2A and NLIP agent turns, omit `LOCAL` bindings from wire payloads. Apply incoming updates only after initializing local scope declarations, and ignore updates to locally declared `LOCAL` or `SHARED` bindings. Apply the same inbound rule to A2UI server actions, which build their own contexts without running an agent turn.

## Consequences

A peer can receive a snapshot of a `SHARED` value without gaining the right to replace that binding. Keep ordinary variables readable and writable by peers rather than changing the sync contract to an allowlist. Put private configuration and authorization inputs in `dependencies`, which variable sync does not carry.
