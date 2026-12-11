# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""What actually goes out on the wire, pinned through an ``httpx2`` mock transport.

The `anthropic` SDK matches header names case-insensitively, and the API version
it sends dropped the sampling parameters. Both are only observable in the
request the SDK builds, so they are asserted there rather than against AG2's own kwargs.
"""

import json
from typing import Any, Literal, TypedDict

import httpx2
import pytest
from dirty_equals import IsPartialDict
from fast_depends.use import SerializerCls

from ag2 import Context, MemoryStream, ToolResult
from ag2.config.anthropic import AnthropicClient, AnthropicConfig
from ag2.events import (
    FileIdInput,
    ImageInput,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import WebFetchOptionUnsupportedError, WebFetchUrlSourceToolNotFoundError
from ag2.tools.builtin.mcp_server import MCPServerTool
from ag2.tools.builtin.web_fetch import ExceptTools, OnlyTools, UrlSources, WebFetchTool
from ag2.tools.builtin.web_search import WebSearchTool

_MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-4-5",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}

_STREAM_EVENTS = (
    {"type": "message_start", "message": {**_MESSAGE, "content": [], "stop_reason": None}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 1},
    },
    {"type": "message_stop"},
)


class _Captured(TypedDict, total=False):
    body: dict[str, Any]
    headers: httpx2.Headers


def _capturing_client(captured: _Captured, *, stream: bool = False) -> httpx2.AsyncClient:
    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["body"] = json.loads(request.content)
        captured["headers"] = request.headers
        if not stream:
            return httpx2.Response(200, json=_MESSAGE)
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in _STREAM_EVENTS)
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


async def _ask(config: AnthropicConfig, **kwargs: object) -> None:
    await config.create()(
        messages=[ModelRequest([TextInput("hi")])],
        context=Context(stream=MemoryStream()),
        response_schema=None,
        serializer=SerializerCls,
        **{"tools": [], **kwargs},  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_body", [None, {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}])
async def test_extra_body_is_merged_into_the_request(extra_body: dict[str, Any] | None) -> None:
    captured: _Captured = {}
    async with _capturing_client(captured) as http_client:
        await _ask(
            AnthropicConfig(model="claude-sonnet-5", api_key="test", http_client=http_client, extra_body=extra_body)
        )

    body = captured["body"]
    assert "extra_body" not in body
    if extra_body is None:
        assert "tool_choice" not in body
    else:
        assert body == IsPartialDict(extra_body)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
async def test_extra_body_overrides_unsupported_service_tier(streaming: bool) -> None:
    captured: _Captured = {}
    async with _capturing_client(captured, stream=streaming) as http_client:
        await _ask(
            AnthropicConfig(
                model="claude-sonnet-5",
                api_key="test",
                http_client=http_client,
                streaming=streaming,
                service_tier="custom",
                extra_body={"service_tier": "auto"},
            )
        )

    assert captured["body"] == IsPartialDict({"service_tier": "auto"})


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("speed", ["standard", "fast", None])
async def test_speed_reaches_the_api_when_set(speed: Literal["standard", "fast"] | None, streaming: bool) -> None:
    captured: _Captured = {}
    config = AnthropicConfig(
        model="claude-opus-5-5",
        api_key="test",
        speed=speed,
        streaming=streaming,
        http_client=_capturing_client(captured, stream=streaming),
    )

    await _ask(config)

    body = captured["body"]
    assert {"temperature", "top_p", "top_k"}.isdisjoint(body)
    if speed is None:
        assert "speed" not in body
    else:
        assert body == IsPartialDict({"speed": speed})
    headers = captured["headers"]
    assert "anthropic-beta" not in headers


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("speed", ["standard", "fast"])
async def test_speed_preserves_the_users_beta_header_with_mcp(
    context: Context, speed: Literal["standard", "fast"], streaming: bool
) -> None:
    captured: _Captured = {}
    metadata: dict[str, str] = {"user_id": "user_demo"}
    config = AnthropicConfig(
        model="claude-opus-5",
        api_key="test",
        speed=speed,
        streaming=streaming,
        metadata=metadata,
        default_headers={"Anthropic-Beta": "fast-mode-2026-02-01"},
        http_client=_capturing_client(captured, stream=streaming),
    )
    mcp = MCPServerTool(server_url="https://mcp.example.com/x", server_label="x")
    web_search = WebSearchTool(version="web_search_20250305")
    schemas = [*await mcp.schemas(context), *await web_search.schemas(context)]

    await _ask(config, tools=schemas)

    assert captured["body"] == IsPartialDict({
        "speed": speed,
        "metadata": {"user_id": "user_demo"},
        "mcp_servers": [{"type": "url", "name": "x", "url": "https://mcp.example.com/x"}],
        "tools": [
            {"type": "mcp_toolset", "mcp_server_name": "x"},
            {"type": "web_search_20250305", "name": "web_search"},
        ],
    })
    headers = captured["headers"]
    assert headers.get_list("anthropic-beta") == ["fast-mode-2026-02-01,mcp-client-2025-11-20"]


@pytest.mark.asyncio
async def test_a_users_default_beta_survives_the_per_request_pin() -> None:
    """1.x matches header names case-insensitively, so only one line goes out.

    AG2 sets the MCP pin per request while the user may set betas as defaults on
    the config. On the 0.x floor both lines were sent; now the per-request value
    replaces the default outright, so AG2 folds the user's betas into the value it
    writes rather than dropping them.
    """
    captured: _Captured = {}
    config = AnthropicConfig(
        model="claude-haiku-4-5",
        api_key="test",
        default_headers={"Anthropic-Beta": "user-beta-2026-01-01"},
        http_client=_capturing_client(captured),
    )
    [mcp_schema] = await MCPServerTool(
        server_url="https://mcp.example.com/sse",
        server_label="example-mcp",
    ).schemas(Context(stream=MemoryStream()))

    await _ask(config, tools=[mcp_schema])

    headers = captured["headers"]
    assert headers.get_list("anthropic-beta") == ["mcp-client-2025-11-20,user-beta-2026-01-01"]


@pytest.mark.asyncio
async def test_a_beta_the_user_already_set_is_not_repeated() -> None:
    captured: _Captured = {}
    config = AnthropicConfig(
        model="claude-haiku-4-5",
        api_key="test",
        default_headers={"anthropic-beta": "mcp-client-2025-11-20"},
        http_client=_capturing_client(captured),
    )
    [mcp_schema] = await MCPServerTool(
        server_url="https://mcp.example.com/sse",
        server_label="example-mcp",
    ).schemas(Context(stream=MemoryStream()))

    await _ask(config, tools=[mcp_schema])

    headers = captured["headers"]
    assert headers.get_list("anthropic-beta") == ["mcp-client-2025-11-20"]


@pytest.mark.asyncio
async def test_default_beta_header_survives_when_nothing_is_set_per_request() -> None:
    captured: _Captured = {}
    config = AnthropicConfig(
        model="claude-haiku-4-5",
        api_key="test",
        default_headers={"Anthropic-Beta": "user-beta-2026-01-01"},
        http_client=_capturing_client(captured),
    )

    await _ask(config)

    headers = captured["headers"]
    assert headers.get_list("anthropic-beta") == ["user-beta-2026-01-01"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("caller_beta", [None, "user-beta-2026-01-01"])
async def test_file_references_use_stable_messages(streaming: bool, caller_beta: str | None) -> None:
    captured: _Captured = {}
    assert SerializerCls is not None
    image = FileIdInput(file_id="file-image", filename="photo.png")
    document = FileIdInput(file_id="file-document", filename="report.pdf")
    async with _capturing_client(captured, stream=streaming) as http_client:
        config = AnthropicConfig(
            model="claude-haiku-4-5",
            api_key="test",
            streaming=streaming,
            prompt_caching=False,
            default_headers={"Anthropic-Beta": caller_beta} if caller_beta else None,
            http_client=http_client,
        )
        await config.create()(
            messages=[
                ModelRequest([image, document]),
                ModelResponse(tool_calls=ToolCallsEvent(calls=[ToolCallEvent(id="toolu_1", name="get_files")])),
                ToolResultsEvent(
                    results=[ToolResultEvent(parent_id="toolu_1", name="get_files", result=ToolResult(image, document))]
                ),
            ],
            context=Context(stream=MemoryStream()),
            tools=[],
            response_schema=None,
            serializer=SerializerCls,
        )

    file_blocks = [
        {"type": "image", "source": {"type": "file", "file_id": "file-image"}},
        {"type": "document", "source": {"type": "file", "file_id": "file-document"}},
    ]
    user, _, tool_result = captured["body"]["messages"]
    assert user == {"role": "user", "content": file_blocks}
    assert tool_result == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": file_blocks}],
    }
    assert captured["headers"].get_list("anthropic-beta") == ([caller_beta] if caller_beta else [])


async def _ask_client(client: AnthropicClient) -> None:
    await client(
        messages=[ModelRequest([TextInput("hi")])],
        context=Context(stream=MemoryStream()),
        tools=[],
        response_schema=None,
        serializer=SerializerCls,
    )


@pytest.mark.asyncio
async def test_a_direct_client_caller_without_sampling_leaves_the_body_alone() -> None:
    captured: _Captured = {}
    client = AnthropicClient(
        api_key="test",
        prompt_caching=False,
        http_client=_capturing_client(captured),
        create_options={"model": "claude-haiku-4-5", "max_tokens": 16},
    )

    await _ask_client(client)

    body = captured["body"]
    assert not {"temperature", "top_p", "top_k"} & body.keys()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "expected"),
    [
        (
            WebFetchTool(strict=True, version="web_fetch_20250910"),
            {"type": "web_fetch_20250910", "name": "web_fetch", "strict": True},
        ),
        (
            WebFetchTool(use_cache=False, version="web_fetch_20260309"),
            {"type": "web_fetch_20260309", "name": "web_fetch", "use_cache": False},
        ),
        (
            WebFetchTool(
                strict=True,
                use_cache=False,
                response_inclusion="excluded",
                version="web_fetch_20260318",
            ),
            {
                "type": "web_fetch_20260318",
                "name": "web_fetch",
                "strict": True,
                "use_cache": False,
                "response_inclusion": "excluded",
            },
        ),
    ],
)
async def test_web_fetch_options_reach_the_wire(
    context: Context, tool: WebFetchTool, expected: dict[str, object]
) -> None:
    """The SDK types the tool entry, so an option only counts once it survives serialization."""
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))

    await _ask(config, tools=await tool.schemas(context))

    assert captured["body"] == IsPartialDict({"tools": [expected]})


@pytest.mark.asyncio
async def test_an_accepted_configuration_sends_what_it_sent_before_the_gate(context: Context) -> None:
    """The refusal costs a caller who does not trip it nothing: same entry, no extra keys."""
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    schemas = await WebFetchTool(max_uses=3, citations=True, version="web_fetch_20260318").schemas(context)

    await _ask(config, tools=schemas)

    assert captured["body"] == IsPartialDict({
        "tools": [
            {
                "type": "web_fetch_20260318",
                "name": "web_fetch",
                "max_uses": 3,
                "citations": {"enabled": True},
            }
        ]
    })


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "option"),
    [
        (WebFetchTool(use_cache=True, version="web_fetch_20250910"), "use_cache"),
        (WebFetchTool(response_inclusion="full", version="web_fetch_20260309"), "response_inclusion"),
    ],
)
async def test_an_option_the_version_cannot_carry_is_refused_before_anything_is_sent(
    context: Context, tool: WebFetchTool, option: str
) -> None:
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    schemas = await tool.schemas(context)

    with pytest.raises(WebFetchOptionUnsupportedError, match=option):
        await _ask(config, tools=schemas)

    assert captured == {}


@pytest.mark.asyncio
async def test_url_sources_reaches_the_wire_inside_its_own_tool_entry(context: Context) -> None:
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    schemas = await WebFetchTool(url_sources=UrlSources(user_input="none")).schemas(context)

    await _ask(config, tools=schemas)

    body = captured["body"]
    assert body["tools"] == [
        {
            "type": "web_fetch_20250910",
            "name": "web_fetch",
            "url_sources": {"user_input": {"type": "none"}},
        }
    ]


@pytest.mark.asyncio
async def test_a_url_source_naming_an_undeclared_tool_is_refused_before_the_request(context: Context) -> None:
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    schemas = await WebFetchTool(url_sources=UrlSources(client_tool_results=OnlyTools(["search_docs"]))).schemas(
        context
    )

    with pytest.raises(WebFetchUrlSourceToolNotFoundError, match="search_docs"):
        await _ask(config, tools=schemas)

    assert "body" not in captured


@pytest.mark.asyncio
async def test_a_url_source_naming_a_declared_tool_is_sent(context: Context) -> None:
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    fetch = await WebFetchTool(url_sources=UrlSources(server_tool_results=OnlyTools(["web_search"]))).schemas(context)
    search = await WebSearchTool().schemas(context)

    await _ask(config, tools=[*fetch, *search])

    body = captured["body"]
    assert body["tools"] == [
        IsPartialDict({
            "name": "web_fetch",
            "url_sources": {
                "server_tool_results": {
                    "type": "only",
                    "tools": [{"type": "tool_reference", "name": "web_search"}],
                }
            },
        }),
        IsPartialDict({"name": "web_search"}),
    ]


@pytest.mark.asyncio
async def test_an_except_filter_naming_an_undeclared_tool_is_refused(context: Context) -> None:
    """The `except` form resolves its names the same way `only` does."""
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    schemas = await WebFetchTool(url_sources=UrlSources(server_tool_results=ExceptTools(["web_search"]))).schemas(
        context
    )

    with pytest.raises(WebFetchUrlSourceToolNotFoundError, match="web_search"):
        await _ask(config, tools=schemas)

    assert "body" not in captured


@pytest.mark.asyncio
async def test_a_filter_may_name_a_tool_an_mcp_toolset_enables(context: Context) -> None:
    """An allowed MCP tool is named in the body, so a policy may name it rather than be refused."""
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    fetch = await WebFetchTool(url_sources=UrlSources(client_tool_results=OnlyTools(["read_page"]))).schemas(context)
    mcp = await MCPServerTool(
        server_url="https://mcp.example.com/x",
        server_label="x",
        allowed_tools=["read_page"],
    ).schemas(context)

    await _ask(config, tools=[*fetch, *mcp])

    body = captured["body"]
    assert body["tools"] == [
        IsPartialDict({
            "name": "web_fetch",
            "url_sources": {
                "client_tool_results": {
                    "type": "only",
                    "tools": [{"type": "tool_reference", "name": "read_page"}],
                }
            },
        }),
        IsPartialDict({"type": "mcp_toolset", "configs": {"read_page": {"enabled": True}}}),
    ]


@pytest.mark.asyncio
async def test_a_filter_naming_a_tool_an_mcp_toolset_blocks_is_refused(context: Context) -> None:
    """A blocked tool is switched off in the body, so naming it is naming nothing."""
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    fetch = await WebFetchTool(url_sources=UrlSources(client_tool_results=OnlyTools(["read_page"]))).schemas(context)
    mcp = await MCPServerTool(
        server_url="https://mcp.example.com/x",
        server_label="x",
        blocked_tools=["read_page"],
    ).schemas(context)

    with pytest.raises(WebFetchUrlSourceToolNotFoundError, match="read_page"):
        await _ask(config, tools=[*fetch, *mcp])

    assert "body" not in captured


@pytest.mark.asyncio
async def test_every_web_fetch_option_together_pins_the_whole_tool_entry(context: Context) -> None:
    """Every option ag2 exposes, set at once, compared by exact equality.

    Typing the mapper through the SDK's ``TypedDict``s must not move the wire, and only a whole
    entry asserted whole can show that. The search and MCP tools are here solely so the two
    filters have declared names to resolve against.
    """
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    fetch = await WebFetchTool(
        max_uses=3,
        allowed_domains=["example.com"],
        blocked_domains=["evil.example"],
        citations=True,
        max_content_tokens=1024,
        strict=True,
        use_cache=False,
        response_inclusion="excluded",
        url_sources=UrlSources(
            user_input="none",
            client_tool_results=ExceptTools(["read_page"]),
            server_tool_results=OnlyTools(["web_search"]),
        ),
        version="web_fetch_20260318",
    ).schemas(context)
    search = await WebSearchTool().schemas(context)
    mcp = await MCPServerTool(
        server_url="https://mcp.example.com/x",
        server_label="x",
        allowed_tools=["read_page"],
    ).schemas(context)

    await _ask(config, tools=[*fetch, *search, *mcp])

    body = captured["body"]
    assert body["tools"][0] == {
        "type": "web_fetch_20260318",
        "name": "web_fetch",
        "max_uses": 3,
        "allowed_domains": ["example.com"],
        "blocked_domains": ["evil.example"],
        "citations": {"enabled": True},
        "max_content_tokens": 1024,
        "strict": True,
        "use_cache": False,
        "response_inclusion": "excluded",
        "url_sources": {
            "user_input": {"type": "none"},
            "client_tool_results": {
                "type": "except",
                "tools": [{"type": "tool_reference", "name": "read_page"}],
            },
            "server_tool_results": {
                "type": "only",
                "tools": [{"type": "tool_reference", "name": "web_search"}],
            },
        },
    }


@pytest.mark.asyncio
async def test_a_source_outside_the_pair_is_sent_as_written(context: Context) -> None:
    """``UrlSources`` validates nothing, so the mapper must not quietly read a typo as a policy.

    Matching the value against ``all`` and falling through to ``none`` would send the closed
    policy under a name the caller never wrote. Sending it verbatim buys a 400 that names it.
    """
    captured: _Captured = {}
    config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))
    schemas = await WebFetchTool(url_sources=UrlSources(user_input="All")).schemas(context)  # type: ignore[arg-type]

    await _ask(config, tools=schemas)

    body = captured["body"]
    assert body["tools"][0]["url_sources"] == {"user_input": {"type": "All"}}


async def _send(config: AnthropicConfig, *messages: ModelRequest | ModelResponse) -> None:
    await config.create()(
        messages=list(messages),
        context=Context(stream=MemoryStream(), prompt=["Be brief."]),
        response_schema=None,
        serializer=SerializerCls,
        tools=[],
    )


@pytest.mark.asyncio
class TestPromptCacheBreakpoint:
    PNG = b"\x89PNG\r\n"

    async def test_a_plain_text_last_turn_becomes_a_marked_text_block(self) -> None:
        captured: _Captured = {}
        config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))

        await _send(
            config,
            ModelRequest([TextInput("first")]),
            ModelResponse(TextInput("ok")),
            ModelRequest([TextInput("second")]),
        )

        assert captured["body"] == IsPartialDict({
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

    async def test_only_the_last_block_of_a_multi_part_turn_is_marked(self) -> None:
        captured: _Captured = {}
        config = AnthropicConfig(model="claude-haiku-4-5", api_key="test", http_client=_capturing_client(captured))

        await _send(config, ModelRequest([TextInput("look"), ImageInput(data=self.PNG, media_type="image/png")]))

        body = captured["body"]
        assert body["messages"] == [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    IsPartialDict({"type": "image", "cache_control": {"type": "ephemeral"}}),
                ],
            }
        ]

    async def test_nothing_is_marked_with_caching_off(self) -> None:
        captured: _Captured = {}
        config = AnthropicConfig(
            model="claude-haiku-4-5", api_key="test", prompt_caching=False, http_client=_capturing_client(captured)
        )

        await _send(config, ModelRequest([TextInput("hi")]))

        assert captured["body"] == IsPartialDict({
            "system": "Be brief.",
            "messages": [{"role": "user", "content": "hi"}],
        })
