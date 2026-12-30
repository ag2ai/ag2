---
status: accepted
date: 2026-12-13
---

# 0044. Aggregation tracks logical turns across client tool handoffs

## Context

One logical turn can issue several model requests and hand client tools back to
its caller more than once. History must distinguish the request that starts a
turn from inbox requests that continue it. Neither `origin` (who sent the
input, ADR 0027) nor `DrainedModelRequest` (whether sending the event invokes
the model) answers that question.

## Decision

Persist `ModelRequest.starts_turn`. Initial requests default to `True`; both
forms of inbox drain set it to `False`. `every_n_turns` counts only starts.
`every_n_events` still counts work inside the turn (ADR 0010). When that trigger
is enabled, each client handoff saves an `AggregationCheckpoint`: a durable,
non-conversational record tied to the pending call IDs. A resume restores its
baseline only if its results answer one of those calls in the current round.
With no matching record, start from the current work-event count. Inferring the
baseline from the start of the logical turn would double-count a threshold
already processed on error if a retry later hit a handoff. When a resumed round
crosses a threshold, advance the checkpoint in place so retrying from the saved
client result cannot process the same threshold again.

## Consequences

Restoring the same live history preserves a deferred threshold without the
transient `ClientToolHandoff` or in-memory stream state. Per ADR 0042, JSON
history must be explicitly decoded, including `AggregationCheckpoint`, before
replay. A WAL rebuilt with compacted-away events is not the same live history.
The checkpoint is not published or fed to the model or aggregation strategy.
A2A and NLIP conversation payloads omit it and do not restore aggregation
accounting.

Input provenance and model dispatch are unchanged. Older ordinary requests
without `starts_turn` still default to turn starts; older final inbox drains
are not reclassified. A `DrainedModelRequest` without the field defaults to a
continuation.
