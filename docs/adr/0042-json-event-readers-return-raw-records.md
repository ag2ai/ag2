---
status: accepted
date: 2026-12-06
---

# 0042. JSON event readers return raw records

## Context

Redis and KnowledgeStore logs can contain records written by other processes. Restoring Python classes from the type names in those records crosses a trust boundary. Keeping automatic typed replay would require the generic reader to take responsibility for choosing classes, including application and provider extensions.

## Decision

Redis Pub/Sub, Redis storage, and KnowledgeStore JSONL readers return `UnknownEvent` records. The original type label and fields survive re-archiving. Code selects the class for `ConcreteEvent.from_dict()`; nested values use declared annotations or explicit field decoders supplied by the caller. Pickle remains a separate, trusted-only Redis format.

## Consequences

Raw records are not a runnable trajectory. JSON `RedisStorage` advertises that it returns raw records. Any agent stream backed by it needs an application decoder on `History`; the backend itself never decodes. `resume()` rejects a raw prefix or trigger before replacing history. Remote typed subscriptions no longer match raw JSON publications.

The typed history view must retain source `UsageEvent`s for the accounting contract in [ADR 0014](0014-token-accounting-reads-usageevent.md) and conversation types for history management in [ADR 0010](0010-history-management-keys-on-conversational-not-transient.md). The normal KnowledgeStore archive reads records directly from storage, not from the replay view. When compaction drops opaque records, the middleware archives any the strategy did not already archive on that pass. Compaction reserializes decoded events, so the caller's decoder must preserve fields that should survive a rewrite.
