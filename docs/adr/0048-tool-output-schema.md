---
status: accepted
date: 2026-12-16
---

# Tool output schemas describe the logical return value

## Context

A program must know the shape of an order before it can read its fields. AG2 can wrap the same order in a data part, encode it as text for a provider, or return it through MCP. Inferring a schema from any one transport would describe different values for the same function.

## Decision

Store an optional JSON Schema on `FunctionDefinition.output_schema`. An omitted argument requests inference from the return annotation through the configured FastDepends serializer. An explicit dictionary, including an empty one, or explicit `None` skips inference. AG2 excludes `Input` and its subclasses and `ToolResult` from inference. Callers can supply a schema for the payload inside those wrappers.

Keep output validation and publication to models independent and opt-in.

For remote MCP tools, use the server's `outputSchema` from `tools/list`. This describes the declared structured result independently of which content blocks the adapter forwards to the model.

## Consequences

Adding the field alone changes neither returned values nor provider requests. FastDepends owns support for Python types. Code Mode can use the schema locally even when a provider lacks a result-schema field. Provider adapters must check that the declared shape matches their encoding before publishing it. Textual fallback can increase prompt size.

See [Code Mode issue #3864](https://github.com/ag2ai/ag2/issues/3864) and [ADR 0007](0007-tool-dependency-provider-from-context.md).
