---
status: accepted
date: 2026-12-21
---

# 0047. Scope telemetry usage subscriptions to the run

## Context

Outer middleware can report usage after the telemetry span closes. The
process-wide watcher in [ADR 0014](0014-token-accounting-reads-usageevent.md)
covered that interval, but a failed run's traceback could keep the watcher
alive when a later, uninstrumented run reused the stream. Replacing the
watcher also displaced the first exporter when evaluation added a second one.

## Decision

Supersede only the watcher lifetime and ownership in ADR 0014. Stacked
telemetry middleware share one subscription for the turn. The run installs
it before forwarding and ordinary observers: either can suspend, raise or
trigger cancellation before a later subscriber sees the record. The run's
exit stack closes it after outer middleware cleanup and before the stream
lock is released. Each exporter parents usage spans to its own turn span and
preserves the source event ID ([ADR 0032](0032-account-descendant-usage-from-source-events.md)).

## Consequences

The run retains one record per source ID until it closes. Each exporter that
opens later receives the earlier records without rerunning observers. An
exporter failure does not interrupt persistence, forwarding or other exporters. An addressed halt from a usage observer takes effect as the
publication unwinds, even if the observer used a child task or raised.
External cancellation can still interrupt an observer.

Late maintenance spend belongs to the run that produced it. Reusing the
stream cannot change a finished trace, even if the previous run is still
reachable. Usage published after the run exits is outside that run's trace.
