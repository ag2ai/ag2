# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, DataInput, ImageInput, MemoryStream, TextInput
from ag2.events import BaseEvent, Field, ModelMessage, ModelRequest, ModelResponse, ProviderReplay
from ag2.middleware import RetryMiddleware
from ag2.testing import TestConfig, TrackingConfig


class ReplayEvent(BaseEvent, ProviderReplay):
    __replay_role__ = "turn"

    payload: dict[str, list[str]] = Field(kw_only=False)


@pytest.mark.asyncio
class TestTrackingSnapshots:
    async def test_tracking_records_complete_inputs_for_each_continuation(self) -> None:
        config = TrackingConfig(TestConfig("first answer", "second answer"))
        agent = Agent("tracking", config=config, prompt="Be helpful")

        reply = await agent.ask("first question")
        await reply.ask("second question")

        first = ModelRequest([TextInput("first question")])
        second = ModelRequest([TextInput("second question")])
        assert [call.messages for call in config.calls] == [
            (first,),
            (first, ModelResponse(ModelMessage("first answer")), second),
        ]
        assert [call.prompt for call in config.calls] == [("Be helpful",), ("Be helpful",)]
        # The legacy mock reports the latest input, unlike the complete snapshots above.
        config.mock.assert_any_call(first)
        config.mock.assert_called_with(second)

    async def test_tracking_detaches_mutable_input_parts_and_metadata(self) -> None:
        config = TrackingConfig(TestConfig("first answer", "second answer"))
        agent = Agent("tracking", config=config)
        steps = ["queued"]
        text = TextInput("progress", metadata={"tags": ["original"]})
        image = ImageInput(data=b"image bytes", media_type="image/png")
        image.vendor_metadata["labels"] = ["original"]

        data = DataInput({"steps": steps})
        reply = await agent.ask(text, data, image)
        steps.append("done")
        text.content = "changed"
        text.metadata["tags"].append("changed")
        image.vendor_metadata["labels"].append("changed")
        await reply.ask(text, data, image)

        expected_image = ImageInput(data=b"image bytes", media_type="image/png")
        expected_image.vendor_metadata["labels"] = ["original"]
        first, second = config.calls
        assert first.messages == (
            ModelRequest([
                TextInput("progress", metadata={"tags": ["original"]}),
                DataInput({"steps": ["queued"]}),
                expected_image,
            ]),
        )
        assert second.messages[-1] == ModelRequest([text, DataInput({"steps": ["queued", "done"]}), image])

    async def test_tracking_records_failed_attempts_before_retry_and_success(self) -> None:
        config = TrackingConfig(TestConfig(TimeoutError("retry"), "recovered"))
        agent = Agent(
            "tracking",
            config=config,
            middleware=[RetryMiddleware(max_retries=1, retry_on=(TimeoutError,))],
        )

        reply = await agent.ask("question")

        assert reply.body == "recovered"
        assert [call.messages for call in config.calls] == [
            (ModelRequest([TextInput("question")]),),
            (ModelRequest([TextInput("question")]),),
        ]

    async def test_tracking_records_final_failed_attempt(self) -> None:
        config = TrackingConfig(TestConfig(ValueError("provider rejected request")))
        agent = Agent("tracking", config=config)

        with pytest.raises(ValueError, match="provider rejected request"):
            await agent.ask("question")

        assert [call.messages for call in config.calls] == [(ModelRequest([TextInput("question")]),)]

    async def test_tracking_preserves_provider_replay_event_type_and_payload(self) -> None:
        config = TrackingConfig(TestConfig("answer"))
        agent = Agent("tracking", config=config)
        stream = MemoryStream()
        replay = ReplayEvent({"native": ["original"]})
        await stream.history.replace([replay])

        await agent.ask("question", stream=stream)
        replay.payload["native"].append("changed")

        [call] = config.calls
        assert call.messages == (
            ReplayEvent({"native": ["original"]}),
            ModelRequest([TextInput("question")]),
        )
