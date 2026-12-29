---
status: accepted
date: 2026-12-17
---

# Select the code adapter when constructing SandboxCodeTool

## Context

An interpreter can run code without a shell or working directory. Probing an opened session to choose how to run code broke existing command backends: Python 3.11 could read `workdir` before the first upload, while Python 3.12 could miss `exec` delegated through `__getattr__`. An unrelated `run_code` method could also select the wrong path. Widening the return type of `SandboxFactory.open()` would cost typed callers access to command and file operations.

## Decision

`SandboxCodeTool` selects an adapter once, from the factory contract. On each invocation the adapter passes the current conversation context to the factory and enters the returned async context manager.

- `SandboxFactory.open(context)` still yields the composite `Sandbox`. `CodeAdapter` runs commands and uses files when the configured language runner requires them.
- `InterpreterFactory.open_interpreter(context)` yields a `CodeSandbox`. `InterpreterAdapter` calls `run_code` directly, without requiring commands or files.
- If a factory offers both, commands take precedence for compatibility. Pass `InterpreterAdapter(factory)` explicitly to select direct execution. A prebuilt `CodeEnvironment` that is not a factory is used as-is.

Keep lifecycle, commands, files, direct execution and host callbacks as independent runtime-checkable protocols. Direct execution alone does not imply support for `CallbackSandbox` or authorize calls to registered tools. The backend owns the callback mechanism, whether a direct function call or a bidirectional channel.

## Consequences

Factories can resolve invocation values and reuse resources such as a worker pool without changing the execution path. Selecting a different path requires a different adapter, not inspecting the session after opening it. Reject unsupported operations explicitly. Never retry a failed interpreter call as a command or silently fall back to local execution.
