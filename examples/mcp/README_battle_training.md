# Remote Streamable HTTP MCP Example (`battle.training`)

This example demonstrates how to connect an AG2 `Agent` to a public remote Streamable HTTP MCP server (`https://api.battle.training/mcp`) with least-privilege tool filtering, `Variable`-scoped Bearer authentication, local JavaScript controller preflight validation, and defense-in-depth `ToolMiddleware` gating.

## What It Demonstrates

1. **Strict remote endpoint validation (`validate_mcp_url`)**: enforces `https://` on public hosts and rejects embedded credentials, fragments, and local/private IP literals (unless `allow_insecure_local=True` is explicitly passed for local test fixtures).
2. **`Variable`-isolated credentials (`MCPServerConfig.authorization_token`)**: binds `Variable("battle_training_api_key", default=None)` so optional Bearer tokens stay inside `Agent(..., variables=...)` / `Context.variables` rather than serialized toolkit configs.
3. **Fail-closed least-privilege tool exposure**:
   - Exposes only the 12 public read-only tools under the `arena_` prefix by default (`tool_name_prefix="arena_"`).
   - Enables `whoami` only when `BATTLE_TRAINING_API_KEY` is provided.
   - Gates the 7 non-financial mutating tools behind `--enable-write-tools`.
   - Permanently excludes and blocks `set_payout_wallet` and any unrecognized future remote tools.
4. **Local `@tool` preflight + `ToolMiddleware` upload gate**:
   - `validate_battle_controller` checks the 262,144-byte arena limit, `tick(...)` entry point, forbidden host APIs (ignoring comments and string literals), and Season 3 Armor `terrainSpeed` passability.
   - `BattleControllerGuard` and `BattleArenaMiddleware` refuse `arena_upload_version` unless the exact SHA-256 digest of `source` passed `validate_battle_controller` during the current session.

## Setup

Install AG2 with the `mcp` extra:

```bash
uv pip install -e ".[mcp]"
```

## Keyless Live Probe (No LLM API Key Needed)

Inspect the live remote tool partition and fetch the top 5 leaderboard entries directly through AG2's `MCPToolkit`:

```bash
python -m examples.mcp.battle_training --probe
```

To also fetch and locally validate the official Season 3 Armor starter controller:

```bash
python -m examples.mcp.battle_training --probe --validate-starter armor
```

## Full Agent Run

Export either `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (and optionally `BATTLE_TRAINING_API_KEY` if you want authenticated read/write access):

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python -m examples.mcp.battle_training \
  --prompt "Inspect the current Armor ladder and explain the top rules from arena_get_rules."
```

## Offline Unit Tests

```bash
pytest test/tools/test_mcp_battle_training_example.py -v
```
