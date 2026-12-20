# Code Mode for AG2 tools

Product design for [#3864](https://github.com/ag2ai/ag2/issues/3864). The interfaces below are proposed. This page describes the intended behavior before release.

## The job

A support agent needs the total value of a customer's paid orders in euros. One tool finds the customer by email. A second lists orders by customer ID. Today the model may have to read the first result to construct the next call, then read every order to compute a single number.

With Code Mode, the model writes one short program to do the lookup, pass the ID, filter the rows and add integer amounts. The application still handles every tool call. The model receives the total. The application can observe the individual operations and require a human decision before any of them.

Use a direct tool for a single lookup or a decision that needs the model to interpret the preceding result. Code Mode is useful when the next operation follows from data the program can already process.

## Choosing what the program can call

Proposed usage with three application tools already defined.

```python
from ag2 import Agent
from ag2.extensions.monty import MontyEnvironment
from ag2.tools import CodeModeTool

agent = Agent(
    config=config,
    tools=[
        send_report,
        get_customer,
        CodeModeTool(
            environment=MontyEnvironment(),
            tools=[get_customer, list_orders],
        ),
    ],
)
```

| Tool | Direct call by the model | Call from this program | How the model learns the arguments |
|---|---|---|---|
| `send_report` | Yes | No | Ordinary tool declaration |
| `get_customer` | Yes | Yes | Direct declaration and an entry in the program catalog |
| `list_orders` | No | Yes | Python signature and description in the program catalog |

The description of `CodeModeTool` explains when to use code, lists the methods available on `tools`, and includes argument names, required fields, defaults, constraints and known result shapes. A program-only function is discoverable in the first request. The catalog must stand on its own when a direct declaration is missing. An unknown result shape stays unknown. Injected dependencies and context fields stay out of the argument list.

For the example above, the model could write the following program. The catalog tells it that customers and orders are dictionaries, and that amounts are in cents.

```python
customer = await tools.get_customer(email="a@example.org")
orders = await tools.list_orders(customer_id=customer["id"], status="paid")
sum(order["amount_cents"] for order in orders if order["currency"] == "EUR")
```

With two EUR orders worth 1200 and 800 cents and a USD order worth 300 cents, the program returns `2000`. A later direct call to `send_report` can use that value. Guessing `tools.send_report` inside the program fails before delivery. A direct request for `list_orders` fails too.

## What users can rely on

- **One program per invocation of the tool.** Each program starts with fresh interpreter variables. Files follow the selected environment's lifetime. Changes to AG2 variables follow ordinary turn and delegation rules.
- **One execution per call.** The application invokes the selected tool with the live context, its middleware, dependency provider and approvals. An operation exposed both ways still runs once. A subagent call starts an ordinary delegation.
- **Predictable values.** Use `await tools.name(keyword=value)` for sync and async functions. The program receives JSON-compatible values. Objects arrive as dictionaries. One text or data part is supported initially. A result containing several parts or media raises an explicit error. The program can catch ordinary tool failures with `try/except`.
- **Deliberate output.** The model sees printed output in order and the last expression's value when present. Printing a row discloses that row. Program input, tool results and output can also be visible to the environment operator and application observers.
- **Live observation.** A Run exposes the outer call and correlated inner calls, results and errors through the stream. An Ask produces the same Reply. Nested results stay out of model requests, including on continuation. Inspecting intermediate events can expose sensitive data.
- **Control stays with the application.** Approval pauses the affected operation. A valid final tool result ends the program and supplies the agent's final answer. Cancellation and the outer timeout stop further dispatch. Actions already performed can persist. Use existing middleware and context dependencies for per-application concurrency, depth or call limits.

## Delivery boundaries

The first usable release targets Monty with host-executable functions, toolkits, compatible MCP tools and subagent tools. Client handoffs and tools executed by a model provider stay outside the program. An early prototype may reject approval-dependent calls explicitly. The released behavior must honor the normal approval process.

Monty also works independently with `SandboxCodeTool`. Explicit `LocalEnvironment` support follows as a separate step. It runs Python with host privileges and provides no security isolation. Remote environments follow with support for either connection initiator. Persistent interpreter sessions, process recovery and richer output handling are separate work.

## Acceptance

For the order example, inspect the model requests and the stream together. One outer call must suffice for both dependent operations. Its result contains the total. Each inner operation appears exactly once in the trace and has its own ID. An unprinted marker placed in an order must be absent from the model's next request and from a continued conversation. A rejected operation must produce no application side effect.

## Related decisions

- [Tool output schemas](../adr/0048-tool-output-schema.md)
- [Sandbox capabilities](../adr/0046-sandbox-capabilities.md)
- [Nested tool execution](../adr/0047-code-mode-nested-calls.md)
- [Channel design and loopback experiment](code-mode-channels.md)
- [Implementation survey](code-mode-research.md) and [tool visibility survey](code-mode-visibility.md)
