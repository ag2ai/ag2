# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from dirty_equals import IsList

pytest.importorskip("google.genai")
pytest.importorskip("websockets")

from google.genai import types as gtypes
from websockets.exceptions import ConnectionClosedOK

from ag2 import MemoryStream
from ag2.events import ModelResponse, SynthesizedAudioEvent, ToolCallEvent, ToolErrorEvent, ToolResultEvent
from ag2.live import LiveAgent, gemini
from ag2.testing import Gate

from ._gemini_server import Certificate, LiveServer
from ._gemini_server import certificate as certificate
from ._nested import finish, report


class GatedTool:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.gate = Gate()
        self.finished = asyncio.Event()

    async def lookup(self, item: str) -> str:
        self.started.append(item)
        try:
            await self.gate.pause()
            return f"found {item}"
        finally:
            self.finished.set()


def _tool_calls(*items: str) -> gtypes.LiveServerMessage:
    return gtypes.LiveServerMessage(
        tool_call=gtypes.LiveServerToolCall(
            function_calls=[gtypes.FunctionCall(id=item, name="lookup", args={"item": item}) for item in items],
        ),
    )


def _tool_reply(item: str, result: str) -> gtypes.LiveClientMessage:
    return gtypes.LiveClientMessage(
        tool_response=gtypes.LiveClientToolResponse(
            function_responses=[gtypes.FunctionResponse(id=item, name="lookup", response={"result": result})],
        ),
    )


@pytest.mark.asyncio
class TestGeminiToolCalls:
    async def test_parallel_tools_do_not_block_audio(self, certificate: Certificate) -> None:
        audio = b"\x00\x01"
        async with LiveServer(
            certificate,
            _tool_calls("weather", "traffic"),
            gtypes.LiveServerContent(
                model_turn=gtypes.Content(parts=[gtypes.Part(inline_data=gtypes.Blob(data=audio))]),
            ),
            gtypes.LiveServerContent(turn_complete=True),
        ) as server:
            lookup = GatedTool()
            stream = MemoryStream()
            agent = LiveAgent(
                "assistant",
                config=gemini.RealTimeConfig("gemini-3.8-live", client=server.client()),
                stream=stream,
                tools=[lookup.lookup],
            )

            async with (
                asyncio.timeout(5),
                stream.get(SynthesizedAudioEvent) as audio_seen,
                stream.get(ModelResponse) as response_done,
                agent.run(),
            ):
                assert await audio_seen == SynthesizedAudioEvent(audio)
                await response_done
                await lookup.gate.wait_until_running(2)
                assert lookup.started == IsList("weather", "traffic", check_order=False)
                lookup.gate.release()
                replies = [await server.receive(), await server.receive()]

        assert replies == IsList(
            _tool_reply("weather", "found weather"),
            _tool_reply("traffic", "found traffic"),
            check_order=False,
        )

    async def test_only_sends_outer_result(self, certificate: Certificate) -> None:
        async with asyncio.timeout(5), LiveServer(certificate) as server:
            agent = LiveAgent("assistant", config=gemini.RealTimeConfig("gemini-3.8-live", client=server.client()))
            async with agent.run() as context:
                outer = ToolCallEvent("lookup")
                success = ToolCallEvent("fetch", outer_call_id=outer.id)
                failure = ToolCallEvent("fetch", outer_call_id=outer.id)
                await context.send(ToolResultEvent.from_call(success, "private"))
                await context.send(ToolErrorEvent.from_call(failure, ValueError("private")))
                await context.send(ToolResultEvent.from_call(outer, "public"))

            assert await server.receive() == _tool_reply(outer.id, "public")
            with pytest.raises(ConnectionClosedOK):
                await server.receive()

    @pytest.mark.parametrize("name", ["finish", "report"])
    async def test_only_the_provider_requested_final_is_returned(self, certificate: Certificate, name: str) -> None:
        call = gtypes.FunctionCall(id="outer", name=name, args={})
        message = gtypes.LiveServerMessage(tool_call=gtypes.LiveServerToolCall(function_calls=[call]))
        async with asyncio.timeout(5), LiveServer(certificate, message) as server:
            config = gemini.RealTimeConfig("gemini-3.8-live", client=server.client())
            async with LiveAgent("assistant", config=config, tools=[report, finish]).run():
                reply = await server.receive()
            assert reply == gtypes.LiveClientMessage(
                tool_response=gtypes.LiveClientToolResponse(
                    function_responses=[
                        gtypes.FunctionResponse(id="outer", name=name, response={"result": "finished"})
                    ],
                )
            )
            with pytest.raises(ConnectionClosedOK):
                await server.receive()

    async def test_session_exit_cancels_running_tool(self, certificate: Certificate) -> None:
        async with LiveServer(certificate, _tool_calls("weather")) as server:
            lookup = GatedTool()
            agent = LiveAgent(
                "assistant",
                config=gemini.RealTimeConfig("gemini-3.8-live", client=server.client()),
                tools=[lookup.lookup],
            )

            async with asyncio.timeout(5), agent.run():
                await lookup.gate.wait_until_running()
                assert lookup.started == ["weather"]

            assert lookup.finished.is_set()
