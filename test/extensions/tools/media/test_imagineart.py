# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
import respx
from ag2.events import ModelResponse, ToolCallEvent, ToolCallsEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.final.function_tool import FunctionToolSchema
from dirty_equals import IsPartialDict

from ag2 import Agent, Context, DataInput, Variable
from ag2.extensions.tools.media.imagineart import (
    ImagineArtImageResult,
    ImagineArtToolkit,
    ImagineArtVideoResult,
)

IMAGINEART_BASE_URL = "https://api.imagine.art"

# Shapes from the ImagineArt API docs: submit answers 202 with the generation
# under `data`, polling the status endpoint returns the same envelope, and a
# completed image generation carries its outputs in `data.images`.
SUBMIT_PAYLOAD = {"data": {"id": "gen-1", "status": "pending"}}
IMAGE_PENDING_PAYLOAD = {"data": {"id": "gen-1", "status": "processing"}}
IMAGE_COMPLETED_PAYLOAD = {
    "data": {
        "id": "gen-1",
        "status": "completed",
        "images": [{"url": "https://cdn.example.com/gen-1.png"}],
    }
}
VIDEO_COMPLETED_PAYLOAD = {
    "data": {
        "id": "gen-2",
        "status": "completed",
        "videos": [{"url": "https://cdn.example.com/gen-2.mp4"}],
    }
}


@pytest.fixture(autouse=True)
def _no_ambient_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IMAGINE_API_KEY", raising=False)


def _toolkit(**kwargs: object) -> ImagineArtToolkit:
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("poll_interval", 0.01)
    return ImagineArtToolkit(**kwargs)  # type: ignore[arg-type]


def _tool_call_config(
    arguments: dict[str, object],
    *,
    tool_name: str = "imagineart_generate_image",
    final_reply: str = "done",
) -> TestConfig:
    return TestConfig(
        ModelResponse(
            tool_calls=ToolCallsEvent([
                ToolCallEvent(arguments=json.dumps(arguments), name=tool_name),
            ]),
        ),
        final_reply,
    )


def _mock_image_generation() -> tuple[respx.Route, respx.Route]:
    submit = respx.post(f"{IMAGINEART_BASE_URL}/v1/image/generate").mock(
        return_value=httpx.Response(202, json=SUBMIT_PAYLOAD)
    )
    status = respx.get(f"{IMAGINEART_BASE_URL}/v1/generations/gen-1/status").mock(
        side_effect=[
            httpx.Response(200, json=IMAGE_PENDING_PAYLOAD),
            httpx.Response(200, json=IMAGE_COMPLETED_PAYLOAD),
        ]
    )
    return submit, status


@pytest.mark.asyncio
class TestSchema:
    async def test_default_schemas(self, context: Context) -> None:
        toolkit = _toolkit()

        schemas = list(await toolkit.schemas(context))

        image_schema, video_schema = schemas
        assert isinstance(image_schema, FunctionToolSchema)
        assert isinstance(video_schema, FunctionToolSchema)
        assert image_schema.function.name == "imagineart_generate_image"
        assert image_schema.function.parameters == IsPartialDict({
            "required": ["prompt"],
            "properties": IsPartialDict({"prompt": IsPartialDict({"type": "string"})}),
        })
        assert video_schema.function.name == "imagineart_generate_video"
        assert video_schema.function.parameters == IsPartialDict({
            "required": ["image_url", "audio_url"],
            "properties": IsPartialDict({
                "image_url": IsPartialDict({"type": "string"}),
                "audio_url": IsPartialDict({"type": "string"}),
            }),
        })

    async def test_custom_name_and_description(self, context: Context) -> None:
        toolkit = _toolkit()
        custom = toolkit.generate_image(name="make_image", description="Make an image.")

        [schema] = list(await custom.schemas(context))

        assert schema.function.name == "make_image"
        assert schema.function.description == "Make an image."


@pytest.mark.asyncio
class TestGenerateImage:
    @respx.mock
    async def test_submits_polls_and_returns_image_urls(self) -> None:
        submit, status = _mock_image_generation()
        config = TrackingConfig(_tool_call_config({"prompt": "a red bicycle by the sea"}))
        agent = Agent("a", config=config, tools=[_toolkit()])

        await agent.ask("draw")

        request = submit.calls.last.request
        assert request.headers["Authorization"] == "Bearer test-key"
        assert json.loads(request.content) == {
            "model": "imagineart-2.0",
            "input": {"prompt": "a red bicycle by the sea"},
        }
        assert status.call_count == 2
        tool_results_event: ToolResultsEvent = config.mock.call_args_list[1].args[0]
        assert tool_results_event.results[0].result.parts[0] == DataInput(
            ImagineArtImageResult(
                generation_id="gen-1",
                model="imagineart-2.0",
                image_urls=["https://cdn.example.com/gen-1.png"],
            )
        )

    @respx.mock
    async def test_api_key_falls_back_to_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("IMAGINE_API_KEY", "env-key")
        submit, _ = _mock_image_generation()
        toolkit = ImagineArtToolkit(poll_interval=0.01)
        agent = Agent("a", config=_tool_call_config({"prompt": "a cat"}), tools=[toolkit])

        await agent.ask("draw")

        assert submit.calls.last.request.headers["Authorization"] == "Bearer env-key"

    @respx.mock
    async def test_forwards_model_and_aspect_ratio_defaults(self) -> None:
        submit, _ = _mock_image_generation()
        toolkit = _toolkit(model="imagineart-1.5", aspect_ratio="16:9")
        agent = Agent("a", config=_tool_call_config({"prompt": "a cat"}), tools=[toolkit])

        await agent.ask("draw")

        assert json.loads(submit.calls.last.request.content) == {
            "model": "imagineart-1.5",
            "input": {"prompt": "a cat", "aspect_ratio": "16:9"},
        }

    @respx.mock
    async def test_per_call_aspect_ratio_wins_over_default(self) -> None:
        submit, _ = _mock_image_generation()
        toolkit = _toolkit(aspect_ratio="16:9")
        config = _tool_call_config({"prompt": "a cat", "aspect_ratio": "9:16"})
        agent = Agent("a", config=config, tools=[toolkit])

        await agent.ask("draw")

        assert json.loads(submit.calls.last.request.content)["input"]["aspect_ratio"] == "9:16"

    @respx.mock
    async def test_resolves_variables(self) -> None:
        submit, _ = _mock_image_generation()
        toolkit = _toolkit()
        agent = Agent(
            "a",
            config=_tool_call_config({"prompt": "a cat"}),
            tools=[toolkit.generate_image(model=Variable("image_model"), aspect_ratio=Variable())],
            variables={"image_model": "z-image-turbo", "aspect_ratio": "1:1"},
        )

        await agent.ask("draw")

        assert json.loads(submit.calls.last.request.content) == {
            "model": "z-image-turbo",
            "input": {"prompt": "a cat", "aspect_ratio": "1:1"},
        }


@pytest.mark.asyncio
class TestGenerateVideo:
    @respx.mock
    async def test_submits_polls_and_returns_video_urls(self) -> None:
        submit = respx.post(f"{IMAGINEART_BASE_URL}/v1/video/generate").mock(
            return_value=httpx.Response(202, json={"data": {"id": "gen-2", "status": "pending"}})
        )
        respx.get(f"{IMAGINEART_BASE_URL}/v1/generations/gen-2/status").mock(
            return_value=httpx.Response(200, json=VIDEO_COMPLETED_PAYLOAD)
        )
        config = TrackingConfig(
            _tool_call_config(
                {
                    "image_url": "https://example.com/face.jpg",
                    "audio_url": "https://example.com/voice.mp3",
                    "prompt": "smiles warmly and nods",
                },
                tool_name="imagineart_generate_video",
            )
        )
        agent = Agent("a", config=config, tools=[_toolkit()])

        await agent.ask("animate")

        assert json.loads(submit.calls.last.request.content) == {
            "model": "imagineart-frame-1.0",
            "input": {
                "image_url": "https://example.com/face.jpg",
                "audio_url": "https://example.com/voice.mp3",
                "resolution": "720p",
                "prompt": "smiles warmly and nods",
            },
        }
        tool_results_event: ToolResultsEvent = config.mock.call_args_list[1].args[0]
        assert tool_results_event.results[0].result.parts[0] == DataInput(
            ImagineArtVideoResult(
                generation_id="gen-2",
                model="imagineart-frame-1.0",
                video_urls=["https://cdn.example.com/gen-2.mp4"],
            )
        )


@pytest.mark.asyncio
class TestErrors:
    async def test_missing_api_key_raises(self) -> None:
        toolkit = ImagineArtToolkit(poll_interval=0.01)
        agent = Agent("a", config=_tool_call_config({"prompt": "a cat"}), tools=[toolkit])

        with pytest.raises(ValueError, match="IMAGINE_API_KEY"):
            await agent.ask("draw")

    @respx.mock
    async def test_failed_generation_raises_api_message(self) -> None:
        respx.post(f"{IMAGINEART_BASE_URL}/v1/image/generate").mock(
            return_value=httpx.Response(202, json=SUBMIT_PAYLOAD)
        )
        respx.get(f"{IMAGINEART_BASE_URL}/v1/generations/gen-1/status").mock(
            return_value=httpx.Response(
                200,
                json={"data": {"id": "gen-1", "status": "failed", "message": "The prompt was rejected."}},
            )
        )
        agent = Agent("a", config=_tool_call_config({"prompt": "a cat"}), tools=[_toolkit()])

        with pytest.raises(RuntimeError, match="The prompt was rejected"):
            await agent.ask("draw")

    @respx.mock
    async def test_polling_timeout_names_the_generation(self) -> None:
        respx.post(f"{IMAGINEART_BASE_URL}/v1/image/generate").mock(
            return_value=httpx.Response(202, json=SUBMIT_PAYLOAD)
        )
        respx.get(f"{IMAGINEART_BASE_URL}/v1/generations/gen-1/status").mock(
            return_value=httpx.Response(200, json=IMAGE_PENDING_PAYLOAD)
        )
        agent = Agent(
            "a",
            config=_tool_call_config({"prompt": "a cat"}),
            tools=[_toolkit(max_wait=0.05)],
        )

        with pytest.raises(TimeoutError, match="gen-1"):
            await agent.ask("draw")

    @respx.mock
    async def test_http_error_carries_api_message(self) -> None:
        respx.post(f"{IMAGINEART_BASE_URL}/v1/image/generate").mock(
            return_value=httpx.Response(400, json={"message": "Unknown model."})
        )
        agent = Agent("a", config=_tool_call_config({"prompt": "a cat"}), tools=[_toolkit()])

        with pytest.raises(httpx.HTTPStatusError, match="HTTP 400: Unknown model"):
            await agent.ask("draw")

    @respx.mock
    async def test_rate_limit_reports_retry_after_without_echoing_key(self) -> None:
        respx.post(f"{IMAGINEART_BASE_URL}/v1/image/generate").mock(
            return_value=httpx.Response(
                429,
                headers={"Retry-After": "30"},
                json={"message": "Rate limit exceeded."},
            )
        )
        agent = Agent(
            "a",
            config=_tool_call_config({"prompt": "a cat"}),
            tools=[_toolkit(api_key="secret-key")],
        )

        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await agent.ask("draw")

        assert str(exc_info.value) == "ImagineArt API returned HTTP 429: Rate limit exceeded. (Retry-After: 30)"
        assert "secret-key" not in str(exc_info.value.request.url)


@pytest.mark.asyncio
class TestConnection:
    @respx.mock
    async def test_custom_base_url_strips_trailing_slashes(self) -> None:
        submit = respx.post("https://proxy.example.com/imagineart/v1/image/generate").mock(
            return_value=httpx.Response(
                202,
                json={
                    "data": {"id": "gen-1", "status": "completed", "images": [{"url": "https://cdn.example.com/a.png"}]}
                },
            )
        )
        toolkit = _toolkit(base_url="https://proxy.example.com/imagineart//")
        agent = Agent("a", config=_tool_call_config({"prompt": "a cat"}), tools=[toolkit])

        await agent.ask("draw")

        assert submit.called
