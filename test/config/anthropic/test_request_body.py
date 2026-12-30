# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Check request serialization after the Anthropic SDK applies its own defaults and header merge."""

from typing import Literal

import pytest
from dirty_equals import IsPartialDict

from ag2 import Context, ToolResult
from ag2.config.anthropic import AnthropicClient, AnthropicConfig
from ag2.events import (
    FileIdInput,
    ImageInput,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.response import PromptedSchema, ResponseSchema
from ag2.tools import MCPServerTool, WebSearchTool
from test.config.anthropic._helpers import MessagesAPI, send


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
class TestGenerationOptions:
    @pytest.mark.parametrize("extra_body", [None, {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}])
    async def test_extra_body_is_merged_into_the_request(
        self,
        context: Context,
        config: AnthropicConfig,
        api: MessagesAPI,
        streaming: bool,
        extra_body: dict[str, object] | None,
    ) -> None:
        client = config.copy(streaming=streaming, extra_body=extra_body, prompt_caching=False).create()
        await send(client, context)

        assert api.body == {
            "model": "claude-haiku-4-5",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": "hi"}],
            **({"stream": True} if streaming else {}),
            **(extra_body or {}),
        }

    @pytest.mark.parametrize(
        "tier,override,expected",
        [
            ("auto", None, "auto"),
            ("standard_only", None, "standard_only"),
            ("custom", None, None),
            ("custom", "auto", "auto"),
            ("auto", "standard_only", "standard_only"),
        ],
    )
    async def test_service_tier_and_extra_body_precedence(
        self,
        context: Context,
        config: AnthropicConfig,
        api: MessagesAPI,
        streaming: bool,
        tier: str,
        override: str | None,
        expected: str | None,
    ) -> None:
        client = config.copy(
            streaming=streaming, service_tier=tier, extra_body={"service_tier": override} if override else None
        ).create()
        await send(client, context)

        if expected is None:
            assert "service_tier" not in api.body
        else:
            assert api.body == IsPartialDict({"service_tier": expected})

    @pytest.mark.parametrize("speed", ["standard", "fast", None])
    async def test_speed_and_stops(
        self,
        context: Context,
        config: AnthropicConfig,
        api: MessagesAPI,
        streaming: bool,
        speed: Literal["standard", "fast"] | None,
    ) -> None:
        client = config.copy(
            model="claude-opus-5-5", speed=speed, streaming=streaming, stop_sequences=["STOP"], max_tokens=1024
        ).create()
        await send(client, context)

        body = api.body
        assert body == IsPartialDict({"model": "claude-opus-5-5", "max_tokens": 1024, "stop_sequences": ["STOP"]})
        assert {"temperature", "top_p", "top_k"}.isdisjoint(body)
        if speed is None:
            assert "speed" not in body
        else:
            assert body == IsPartialDict({"speed": speed})
        assert "anthropic-beta" not in api.request.headers

    @pytest.mark.parametrize("speed", ["standard", "fast"])
    async def test_speed_with_mcp_preserves_user_beta(
        self,
        context: Context,
        config: AnthropicConfig,
        api: MessagesAPI,
        streaming: bool,
        speed: Literal["standard", "fast"],
    ) -> None:
        client = config.copy(
            model="claude-opus-5",
            speed=speed,
            streaming=streaming,
            metadata={"user_id": "user_demo"},
            default_headers={"Anthropic-Beta": "fast-mode-2026-02-01"},
        ).create()
        mcp = MCPServerTool(server_url="https://mcp.example.com/x", server_label="x")
        search = WebSearchTool(version="web_search_20250305")
        await send(client, context, tools=[*await mcp.schemas(context), *await search.schemas(context)])

        assert api.body == IsPartialDict({
            "speed": speed,
            "metadata": {"user_id": "user_demo"},
            "mcp_servers": [{"type": "url", "name": "x", "url": "https://mcp.example.com/x"}],
            "tools": [
                {"type": "mcp_toolset", "mcp_server_name": "x"},
                {"type": "web_search_20250305", "name": "web_search"},
            ],
        })
        assert api.request.headers.get_list("anthropic-beta") == ["fast-mode-2026-02-01,mcp-client-2025-11-20"]

    @pytest.mark.parametrize("caller_beta", [None, "user-beta-2026-01-01"])
    async def test_file_references_use_stable_messages(
        self, context: Context, config: AnthropicConfig, api: MessagesAPI, streaming: bool, caller_beta: str | None
    ) -> None:
        image = FileIdInput(file_id="file-image", filename="photo.png")
        document = FileIdInput(file_id="file-document", filename="report.pdf")
        client = config.copy(
            streaming=streaming,
            prompt_caching=False,
            default_headers={"Anthropic-Beta": caller_beta} if caller_beta else None,
        ).create()
        await send(
            client,
            context,
            messages=[
                ModelRequest([image, document]),
                ModelResponse(tool_calls=ToolCallsEvent([ToolCallEvent(id="toolu_1", name="get_files")])),
                ToolResultsEvent([
                    ToolResultEvent(parent_id="toolu_1", name="get_files", result=ToolResult(image, document))
                ]),
            ],
        )

        blocks = [
            {"type": "image", "source": {"type": "file", "file_id": "file-image"}},
            {"type": "document", "source": {"type": "file", "file_id": "file-document"}},
        ]
        assert api.body == IsPartialDict({
            "messages": [
                {"role": "user", "content": blocks},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_files", "input": {}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": blocks}]},
            ]
        })
        assert api.request.headers.get_list("anthropic-beta") == ([caller_beta] if caller_beta else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers,expected",
    [
        ({"Anthropic-Beta": "user-beta-2026-01-01"}, "mcp-client-2025-11-20,user-beta-2026-01-01"),
        ({"anthropic-beta": "mcp-client-2025-11-20"}, "mcp-client-2025-11-20"),
        ({"Anthropic-Beta": "user-beta, mcp-client-2025-11-20, "}, "mcp-client-2025-11-20,user-beta"),
    ],
)
async def test_mcp_merges_beta_header_once(
    context: Context, config: AnthropicConfig, api: MessagesAPI, headers: dict[str, str], expected: str
) -> None:
    mcp = MCPServerTool(server_url="https://mcp.example.com/sse", server_label="example-mcp")
    await send(config.copy(default_headers=headers).create(), context, tools=await mcp.schemas(context))
    assert api.request.headers.get_list("anthropic-beta") == [expected]


@pytest.mark.asyncio
async def test_direct_client_omits_sampling(context: Context, config: AnthropicConfig, api: MessagesAPI) -> None:
    client = AnthropicClient(
        api_key="test",
        prompt_caching=False,
        http_client=config.http_client,
        create_options={"model": "claude-haiku-4-5", "max_tokens": 16},
    )
    await send(client, context)
    assert api.body == {"model": "claude-haiku-4-5", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.asyncio
async def test_direct_client_requires_max_tokens(context: Context, config: AnthropicConfig, api: MessagesAPI) -> None:
    client = AnthropicClient(
        api_key="test", http_client=config.http_client, create_options={"model": "claude-haiku-4-5"}
    )
    with pytest.raises(ValueError, match="model and max_tokens"):
        await send(client, context, messages=[])
    assert not api.requests


@pytest.mark.asyncio
class TestPromptCacheBreakpoint:
    async def test_last_user_turn_is_marked(self, context: Context, config: AnthropicConfig, api: MessagesAPI) -> None:
        context.prompt.append("Be brief.")
        await send(
            config.create(),
            context,
            messages=[
                ModelRequest([TextInput("first")]),
                ModelResponse(ModelMessage("ok")),
                ModelRequest([TextInput("second")]),
            ],
        )
        assert api.body == IsPartialDict({
            "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "second", "cache_control": {"type": "ephemeral"}}],
                },
            ],
        })

    async def test_only_the_last_block_of_a_multi_part_turn_is_marked(
        self, context: Context, config: AnthropicConfig, api: MessagesAPI
    ) -> None:
        await send(
            config.create(),
            context,
            messages=[ModelRequest([TextInput("look"), ImageInput(data=b"png", media_type="image/png")])],
        )
        assert api.body == IsPartialDict({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": "cG5n"},
                            "cache_control": {"type": "ephemeral"},
                        },
                    ],
                }
            ]
        })

    async def test_nothing_is_marked_with_caching_off(
        self, context: Context, config: AnthropicConfig, api: MessagesAPI
    ) -> None:
        context.prompt.append("Be brief.")
        await send(config.copy(prompt_caching=False).create(), context)
        assert api.body == IsPartialDict({"system": "Be brief.", "messages": [{"role": "user", "content": "hi"}]})


@pytest.mark.asyncio
async def test_prompted_schema_augments_system_instead_of_setting_output_config(
    context: Context, config: AnthropicConfig, api: MessagesAPI
) -> None:
    context.prompt.append("Be brief.")
    schema = PromptedSchema(int)
    await send(config.copy(prompt_caching=False).create(), context, response_schema=schema)
    assert api.body == IsPartialDict({"system": f"Be brief.\n{schema.system_prompt}"})
    assert "output_config" not in api.body


@pytest.mark.asyncio
async def test_native_output_config_reaches_the_sdk(
    context: Context, config: AnthropicConfig, api: MessagesAPI
) -> None:
    await send(config.create(), context, response_schema=ResponseSchema(int))
    assert api.body == IsPartialDict({
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": IsPartialDict({
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"data": IsPartialDict({"type": "integer"})},
                }),
            }
        }
    })
