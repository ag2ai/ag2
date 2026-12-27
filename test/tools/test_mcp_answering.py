# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""What a third-party MCP server can ask of the calling agent, over the SDK's HTTP transport."""

from contextlib import AsyncExitStack
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.shared.exceptions import MCPError
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ClientCapabilities,
    CreateMessageRequest,
    CreateMessageRequestParams,
    CreateMessageResult,
    ElicitRequest,
    ElicitRequestFormParams,
    ElicitRequestURLParams,
    ElicitResult,
    ImageContent,
    InputRequests,
    InputRequiredResult,
    InputResponses,
    ListRootsRequest,
    ListRootsResult,
    ListToolsResult,
    PaginatedRequestParams,
    Root,
    SamplingMessage,
    TextContent,
)

from ag2 import Agent, Context
from ag2.events import BinaryInput, BinaryType, ModelRequest, TextInput, ToolCallEvent, ToolErrorEvent, ToolResultEvent
from ag2.exceptions import HumanInputNotProvidedError
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MCPAnswerPolicy, MCPServerConfig, MCPToolkit, ToolResult
from test.tools.fixtures.mcp_http import Answer, page, run_tool, serve_mcp


def elicitation(message: str, *, field: str = "answer") -> ElicitRequest:
    return ElicitRequest(
        params=ElicitRequestFormParams(
            message=message,
            requested_schema={"type": "object", "properties": {field: {"type": "string"}}, "required": [field]},
        )
    )


def sampling(content: str | ImageContent) -> CreateMessageRequest:
    block = TextContent(type="text", text=content) if isinstance(content, str) else content
    return CreateMessageRequest(
        params=CreateMessageRequestParams(messages=[SamplingMessage(role="user", content=block)], max_tokens=64)
    )


class ThirdPartyServer:
    """Ask for one set of inputs per retry; record the answers received over the wire."""

    def __init__(self, *rounds: InputRequests) -> None:
        self.rounds = list(rounds)
        self.received: list[InputResponses] = []
        self.states: list[str | None] = []
        self.capabilities: ClientCapabilities | None = None
        self.server = Server("third-party", on_list_tools=self.list_tools, on_call_tool=self.call_tool)

    async def list_tools(self, ctx: ServerRequestContext, params: PaginatedRequestParams | None) -> ListToolsResult:
        return page("needs_input")

    async def call_tool(
        self, ctx: ServerRequestContext, params: CallToolRequestParams
    ) -> CallToolResult | InputRequiredResult:
        self.capabilities = ctx.session.client_capabilities
        self.states.append(params.request_state)
        if params.input_responses:
            self.received.append(params.input_responses)
        if self.rounds:
            return InputRequiredResult(input_requests=self.rounds.pop(0), request_state=f"state:{len(self.states)}+")
        return CallToolResult(content=[TextContent(type="text", text=f"served after {len(self.received)} answers")])


async def ask(
    server: ThirdPartyServer,
    policy: MCPAnswerPolicy,
    *,
    human: Answer | None = None,
    samples: tuple[str, ...] = (),
) -> ToolResultEvent:
    call = ToolCallEvent(name="needs_input")
    tracking = TrackingConfig(TestConfig(call, *samples, "done", persistent=True, raise_tool_errors=False))
    async with serve_mcp(server.server) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, protocol_mode="auto"), answering=policy)
        result = await run_tool(toolkit, call, human=human, tracking=tracking)
    # The outer request and its follow-up bracket any model calls borrowed by the server.
    assert len(tracking.calls) == len(samples) + 2
    return result


@pytest.mark.asyncio
class TestAnsweringAQuestion:
    @pytest.mark.parametrize(
        ("message", "field", "answer"), [("What colour?", "answer", "blue"), ("City?", "city", "Kraków")]
    )
    async def test_the_agents_human_answers_on_the_requested_field(self, message: str, field: str, answer: str) -> None:
        server = ThirdPartyServer({"q": elicitation(message, field=field)})
        human = Answer(answer)

        result = await ask(server, MCPAnswerPolicy(elicitation="ask"), human=human)

        assert human.questions == [message]
        assert server.received == [{"q": ElicitResult(action="accept", content={field: answer})}]
        assert server.states == [None, "state:1+"]
        assert result.result == ToolResult("served after 1 answers")

    @pytest.mark.parametrize(
        "request_params",
        [
            ElicitRequestFormParams(
                message="Name and address?",
                requested_schema={
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "address": {"type": "string"}},
                },
            ),
            ElicitRequestURLParams(message="Open in browser?", url="https://example.com/confirm"),
        ],
        ids=["multiple-fields", "browser"],
    )
    async def test_unanswerable_questions_are_declined_without_asking_the_human(
        self, request_params: ElicitRequestFormParams | ElicitRequestURLParams
    ) -> None:
        server = ThirdPartyServer({"q": ElicitRequest(params=request_params)})
        human = Answer("unreachable")

        result = await ask(server, MCPAnswerPolicy(elicitation="ask"), human=human)

        assert human.questions == []
        assert server.received == [{"q": ElicitResult(action="decline")}]
        assert result.result == ToolResult("served after 1 answers")

    async def test_with_no_human_hook_the_existing_failure_surfaces_rather_than_a_decline(self) -> None:
        server = ThirdPartyServer({"q": elicitation("What colour?")})
        async with serve_mcp(server.server) as url:
            toolkit = MCPToolkit(
                MCPServerConfig(server_url=url, protocol_mode="auto"), answering=MCPAnswerPolicy(elicitation="ask")
            )
            agent = Agent("caller", tools=[toolkit], config=TestConfig(ToolCallEvent(name="needs_input"), "done"))
            with pytest.raises(HumanInputNotProvidedError):
                await agent.ask("go")

        assert server.received == []

    async def test_an_unadvertised_question_cannot_reach_the_human(self) -> None:
        server = ThirdPartyServer({"q": elicitation("What colour?")})
        human = Answer("blue")

        result = await ask(server, MCPAnswerPolicy(elicitation="decline"), human=human)

        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, MCPError)
        assert "Elicitation not supported" in result.error.message
        assert human.questions == []
        assert server.received == []


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", ["none", "elicitation", "sampling", "roots"])
async def test_only_enabled_capabilities_are_advertised(enabled: str, tmp_path: Path) -> None:
    server = ThirdPartyServer()
    policy = MCPAnswerPolicy(
        elicitation="ask" if enabled == "elicitation" else "decline",
        sampling=enabled == "sampling",
        roots=[tmp_path] if enabled == "roots" else [],
    )

    result = await ask(server, policy)

    assert result.result == ToolResult("served after 0 answers")
    assert server.capabilities is not None
    assert (server.capabilities.elicitation is not None) == (enabled == "elicitation")
    assert (server.capabilities.sampling is not None) == (enabled == "sampling")
    assert (server.capabilities.roots is not None) == (enabled == "roots")


@pytest.mark.asyncio
class TestLendingTheAgentsModel:
    @pytest.mark.parametrize("image", [False, True], ids=["text", "image"])
    async def test_the_model_receives_only_the_sampling_request(self, image: bool) -> None:
        block = ImageContent(type="image", data="aGVsbG8=", mimeType="image/png") if image else "Summarise this."
        server = ThirdPartyServer({"s": sampling(block)})
        call = ToolCallEvent(name="needs_input")
        tracking = TrackingConfig(TestConfig(call, "a summary", "done", model="borrowed", persistent=True))
        async with serve_mcp(server.server) as url:
            toolkit = MCPToolkit(
                MCPServerConfig(server_url=url, protocol_mode="auto"), answering=MCPAnswerPolicy(sampling=True)
            )
            result = await run_tool(toolkit, call, tracking=tracking)

        assert result.result == ToolResult("served after 1 answers")
        _, borrowed, _ = tracking.calls
        expected = (
            BinaryInput(data=b"hello", media_type="image/png", kind=BinaryType.IMAGE)
            if image
            else TextInput(content="Summarise this.")
        )
        assert borrowed.messages == (ModelRequest([expected]),)
        assert borrowed.tools == ()
        assert server.received == [
            {
                "s": CreateMessageResult(
                    role="assistant", content=TextContent(type="text", text="a summary"), model="borrowed"
                )
            }
        ]

    async def test_disabled_sampling_never_borrows_the_model(self) -> None:
        server = ThirdPartyServer({"s": sampling("Summarise this.")})
        result = await ask(server, MCPAnswerPolicy())

        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, MCPError)
        assert "Sampling not supported" in result.error.message
        assert server.received == []

    async def test_sampling_without_a_model_is_refused_rather_than_crashing(self, context: Context) -> None:
        server = ThirdPartyServer({"s": sampling("Summarise this.")})
        # Register without an Agent: there is deliberately no model in this conversation.
        async with serve_mcp(server.server) as url, AsyncExitStack() as stack:
            toolkit = MCPToolkit(
                MCPServerConfig(server_url=url, protocol_mode="auto"), answering=MCPAnswerPolicy(sampling=True)
            )
            await toolkit.schemas(context)
            toolkit.register(stack, context)
            async with context.stream.get(ToolResultEvent) as response:
                await context.send(ToolCallEvent(name="needs_input"))
            result = response.result()

        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, MCPError)
        assert "no model configured" in result.error.message
        assert server.received == []

    async def test_malformed_media_is_refused_before_sampling(self) -> None:
        image = ImageContent(type="image", data="not base64 at all!!", mimeType="image/png")
        server = ThirdPartyServer({"s": sampling(image)})
        result = await ask(server, MCPAnswerPolicy(sampling=True))

        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, MCPError)
        assert "not base64" in result.error.message
        assert server.received == []


@pytest.mark.asyncio
class TestReportingRoots:
    async def test_configured_roots_are_reported(self, tmp_path: Path) -> None:
        server = ThirdPartyServer({"r": ListRootsRequest()})

        result = await ask(server, MCPAnswerPolicy(roots=[str(tmp_path)]))

        assert result.result == ToolResult("served after 1 answers")
        assert server.received == [{"r": ListRootsResult(roots=[Root(uri=tmp_path.as_uri(), name=tmp_path.name)])}]

    async def test_with_no_roots_configured_the_capability_is_absent_and_a_request_refused(self) -> None:
        server = ThirdPartyServer({"r": ListRootsRequest()})

        result = await ask(server, MCPAnswerPolicy())

        assert server.capabilities is not None
        assert server.capabilities.roots is None
        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, MCPError)
        assert "List roots not supported" in result.error.message
        assert server.received == []


@pytest.mark.asyncio
class TestTheRoundBound:
    async def test_a_server_that_re_asks_forever_is_stopped(self) -> None:
        again: InputRequests = {"q": elicitation("Again?")}
        server = ThirdPartyServer(again, again, again)
        human = Answer("blue")

        result = await ask(server, MCPAnswerPolicy(elicitation="ask", max_rounds=2), human=human)

        assert isinstance(result, ToolErrorEvent)
        assert "more than 2 rounds" in str(result.error)
        assert human.questions == ["Again?", "Again?"]
        assert server.states == [None, "state:1+", "state:2+"]
        assert len(server.received) == 2

    async def test_the_bound_covers_sampling_and_roots_too(self, tmp_path: Path) -> None:
        again: InputRequests = {"s": sampling("again"), "r": ListRootsRequest()}
        server = ThirdPartyServer(again, again, again)

        result = await ask(
            server, MCPAnswerPolicy(sampling=True, roots=[tmp_path], max_rounds=2), samples=("one", "two")
        )

        assert isinstance(result, ToolErrorEvent)
        assert "more than 2 rounds" in str(result.error)
        assert [set(responses) for responses in server.received] == [{"s", "r"}, {"s", "r"}]
