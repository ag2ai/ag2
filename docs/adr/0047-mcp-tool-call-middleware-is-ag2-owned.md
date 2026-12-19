---
status: accepted
date: 2026-12-18
---

# MCP `tools/call` middleware is AG2's own seam, not the SDK's `Server.middleware`

## Context

Extensions such as x402 payments need to act before and after an MCP tool runs: read
per-call data from `params._meta`, refuse the call without running anything, and change
the result (for example, add a receipt to its `_meta`). `MCPServer` built its low-level
`mcp` `Server` privately, so the only way in was reaching into `MCPServer._server` or
appending to the public `server.server.middleware` list.

The SDK's `Server.middleware` already exists, and `MCPServer` uses it for
`RequestStateBoundary`. A reader would expect an extension to plug in there too.

## Decision

`MCPServer(middleware=[...])` takes `ToolCallMiddleware` callables from
`ag2.mcp.middleware`: `async (call: ToolCall, call_next) -> CallToolResult |
InputRequiredResult`. They wrap `tools/call` only, around AG2's input validation and
dispatch, inside the same guard that turns a raising tool into a tool error. The names
are exported from `ag2.mcp.middleware`, not from the `ag2.mcp` root. With no middleware
the call path is unchanged.

Why not the SDK's list:

- It is marked provisional upstream (its signature and semantics may change in a 2.x
  minor release), so building extensions on it would tie them to that churn.
- It sees every method, as raw JSON-RPC dicts, before AG2 has validated or typed
  anything. Each extension would have to filter methods and parse params itself, and
  could accidentally gate discovery.
- A raise there becomes a JSON-RPC error, not the tool error AG2 gives a raising tool.

## Consequences

- Extensions written against `ToolCallMiddleware` keep working across SDK changes to
  `Server.middleware`; AG2 absorbs those changes in one place.
- `tools/list`, resources and prompts cannot be gated by this hook. Something that needs
  them must use another seam.
- The parameter name `middleware` overlaps with AG2's agent middleware (`ag2.middleware`).
  It follows the sketch in issue #3835; the types are named `ToolCall*` to keep the two
  apart.
