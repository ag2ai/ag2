# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, Mock

import pytest
from mcp import types
from mcp.shared.exceptions import MCPError

from ag2.mcp import MCPServer, Prompt, PromptArgument, PromptMessage
from ag2.mcp.testing import connect, connect_modern

from ._helpers import Connector, greeter, server_capabilities


@pytest.mark.asyncio
@pytest.mark.parametrize("connect_client", [connect, connect_modern], ids=["handshake", "modern"])
class TestPrompts:
    @pytest.mark.parametrize("enabled", [False, True])
    async def test_advertises_prompts_only_when_configured(self, connect_client: Connector, enabled: bool) -> None:
        prompts = [Prompt("greet", lambda _: "hi")] if enabled else []
        async with connect_client(MCPServer(greeter(), prompts=prompts)) as session:
            capabilities = await server_capabilities(session)

        assert capabilities.prompts == (types.PromptsCapability(listChanged=False) if enabled else None)

    async def test_lists_declared_arguments_and_renders_a_user_message(self, connect_client: Connector) -> None:
        prompt = Prompt(
            "greet",
            lambda args: f"Hello {args['name']}",
            arguments=(PromptArgument(name="name", description="who", required=True),),
        )
        async with connect_client(MCPServer(greeter(), prompts=[prompt])) as session:
            listed = await session.list_prompts()
            result = await session.get_prompt("greet", arguments={"name": "Sam"})

        assert listed.prompts == [
            types.Prompt(name="greet", arguments=[types.PromptArgument(name="name", description="who", required=True)])
        ]
        assert result.messages == [
            types.PromptMessage(role="user", content=types.TextContent(type="text", text="Hello Sam"))
        ]

    @pytest.fixture(params=[Mock, AsyncMock], ids=["sync-render", "async-render"])
    def render(self, request: pytest.FixtureRequest) -> Mock:
        renderer: type[Mock] = request.param
        return renderer(return_value="rendered")

    @pytest.fixture
    def server(self, render: Mock) -> MCPServer:
        review = Prompt(
            "review",
            render,
            arguments=(
                PromptArgument(name="code", required=True),
                PromptArgument(name="language", required=True),
                PromptArgument(name="style"),
            ),
        )
        return MCPServer(greeter(), prompts=[review])

    @pytest.mark.parametrize(
        ("arguments", "missing"),
        [
            (None, "code, language"),
            ({}, "code, language"),
            ({"style": "brief"}, "code, language"),
            ({"code": "print(1)"}, "language"),
            ({"language": "python"}, "code"),
        ],
    )
    async def test_missing_required_arguments_fail_before_rendering(
        self,
        connect_client: Connector,
        server: MCPServer,
        render: Mock,
        arguments: dict[str, str] | None,
        missing: str,
    ) -> None:
        async with connect_client(server, raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.get_prompt("review", arguments=arguments)

        assert caught.value.error == types.ErrorData(
            code=types.INVALID_PARAMS, message=f"Missing required arguments for prompt 'review': {missing}"
        )
        render.assert_not_called()

    @pytest.mark.parametrize(
        "arguments",
        [
            {"code": "print(1)", "language": "python"},
            {"code": "", "language": ""},
            {"code": "print(1)", "language": "python", "style": "brief"},
        ],
    )
    async def test_supplied_required_arguments_reach_renderer(
        self, connect_client: Connector, server: MCPServer, render: Mock, arguments: dict[str, str]
    ) -> None:
        async with connect_client(server) as session:
            result = await session.get_prompt("review", arguments=arguments)

        assert result.messages == [
            types.PromptMessage(role="user", content=types.TextContent(type="text", text="rendered"))
        ]
        render.assert_called_once_with(arguments)

    async def test_explicit_messages_without_optional_args(self, connect_client: Connector, render: Mock) -> None:
        render.return_value = [PromptMessage(role="assistant", text="Hi!"), PromptMessage(role="user", text="Continue")]
        prompt = Prompt("chat", render, arguments=(PromptArgument(name="style"),))

        async with connect_client(MCPServer(greeter(), prompts=[prompt])) as session:
            result = await session.get_prompt("chat")

        assert result.messages == [
            types.PromptMessage(role="assistant", content=types.TextContent(type="text", text="Hi!")),
            types.PromptMessage(role="user", content=types.TextContent(type="text", text="Continue")),
        ]
        render.assert_called_once_with({})

    async def test_unknown_prompt_fails_before_rendering(
        self, connect_client: Connector, server: MCPServer, render: Mock
    ) -> None:
        async with connect_client(server, raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.get_prompt("missing")

        assert caught.value.error == types.ErrorData(code=types.INVALID_PARAMS, message="No prompt named 'missing'.")
        render.assert_not_called()
