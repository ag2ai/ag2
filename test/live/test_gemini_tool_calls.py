# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from dirty_equals import IsList

pytest.importorskip("google.genai")
pytest.importorskip("websockets")

from google.genai import types as gtypes
from google.genai.errors import APIError

from ag2 import MemoryStream
from ag2.events import ModelResponse, SynthesizedAudioEvent
from ag2.exceptions import HumanInputError
from ag2.live import LiveAgent, gemini
from ag2.testing import Gate

from ._gemini_server import Certificate, LiveServer
from ._gemini_server import certificate as certificate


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

    async def test_disconnect_raises_the_sdk_error(self, certificate: Certificate) -> None:
        async with LiveServer(certificate, _tool_calls("weather")) as server:
            lookup = GatedTool()
            agent = LiveAgent(
                "assistant",
                config=gemini.RealTimeConfig("gemini-3.8-live", client=server.client()),
                tools=[lookup.lookup],
            )

            with pytest.raises(APIError, match="Session closed due to client inactivity.") as raised:
                async with asyncio.timeout(5), agent.run():
                    await lookup.gate.wait_until_running()
                    await server.disconnect(1008, "Session closed due to client inactivity.")
                    # The session cancels the tool once it has seen the disconnect.
                    await lookup.finished.wait()

        assert raised.value.code == 1008

    async def test_disconnect_keeps_an_error_from_a_cancelled_tool(self, certificate: Certificate) -> None:
        lookup = GatedTool()

        async def approve(item: str) -> str:
            try:
                return await lookup.lookup(item)
            except asyncio.CancelledError:
                raise HumanInputError("nobody answered") from None

        call = gtypes.LiveServerMessage(
            tool_call=gtypes.LiveServerToolCall(
                function_calls=[gtypes.FunctionCall(id="1", name="approve", args={"item": "weather"})],
            ),
        )
        async with LiveServer(certificate, call) as server:
            agent = LiveAgent(
                "assistant",
                config=gemini.RealTimeConfig("gemini-3.8-live", client=server.client()),
                tools=[approve],
            )

            with pytest.raises(ExceptionGroup) as raised:
                async with asyncio.timeout(5), agent.run():
                    await lookup.gate.wait_until_running()
                    await server.disconnect(1008, "Session closed due to client inactivity.")
                    await lookup.finished.wait()

        assert [type(error) for error in raised.value.exceptions] == IsList(
            HumanInputError,
            APIError,
            check_order=False,
        )
