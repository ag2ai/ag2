# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from dirty_equals import IsPartialDict
from google import genai
from google.genai import types

from ag2 import Context, MemoryStream
from ag2.config import GeminiConfig, ModelProvider, VertexAIConfig
from ag2.config.gemini import GeminiClient
from ag2.config.gemini.gemini_client import ThinkingLevel
from ag2.events import ModelMessage, ModelResponse

from ._helpers import GeminiAPI, candidate, generate


@pytest.mark.parametrize(
    ("config", "provider"),
    [
        (GeminiConfig(model="gemini-3.6-flash"), ModelProvider.GEMINI),
        (VertexAIConfig(model="gemini-3.6-flash"), ModelProvider.VERTEXAI),
    ],
)
def test_defaults_and_copy(config: GeminiConfig | VertexAIConfig, provider: ModelProvider) -> None:
    assert config.provider is provider
    assert (config.streaming, config.temperature, config.max_output_tokens) == (False, None, None)
    if isinstance(config, GeminiConfig):
        assert config.api_key is None
    else:
        assert (config.project, config.location, config.credentials) == (None, None, None)
    copied = config.copy()
    assert copied == config
    assert copied is not config


def test_copy_applies_overrides_without_mutating_original() -> None:
    config = GeminiConfig(model="gemini-3.6-flash", api_key="key", temperature=0.2, thinking_level="low")
    copied = config.copy(
        model="gemini-2.5-flash-lite", temperature=0.8, streaming=True, api_key=None, thinking_level="high"
    )
    assert copied == GeminiConfig(model="gemini-2.5-flash-lite", temperature=0.8, streaming=True, thinking_level="high")
    assert config == GeminiConfig(model="gemini-3.6-flash", api_key="key", temperature=0.2, thinking_level="low")


async def check_gemini_routes() -> None:
    api = GeminiAPI()
    async with api.http_client:
        config = api.config
        options = types.HttpOptions(httpx_async_client=api.http_client)
        with genai.Client(api_key=config.api_key, http_options=options) as sdk_default:
            assert sdk_default.vertexai

        api.reply(candidate(types.Part(text="ok")))
        api.responses.append(httpx.Response(200, json={"files": []}))
        await generate(config, Context(stream=MemoryStream()))
        await config.create_files_client().list()

    assert [(r.method, str(r.url)) for r in api.requests] == [
        ("POST", "https://generativelanguage.googleapis.com/v1/models/gemini-3.6-flash:generateContent"),
        ("GET", "https://generativelanguage.googleapis.com/v1/files"),
    ]


def test_gemini_generation_and_files_override_vertex_environment() -> None:
    # Keep Winsock and Path.home() working without inheriting Google SDK settings.
    env = {key: os.environ[key] for key in ("SYSTEMROOT", "USERPROFILE", "HOME") if key in os.environ}
    env["GOOGLE_GENAI_USE_VERTEXAI"] = "true"

    subprocess.run(
        [
            sys.executable,
            "-c",
            f"import asyncio; from {__name__} import check_gemini_routes; asyncio.run(check_gemini_routes())",
        ],
        env=env,
        check=True,
    )


def test_vertex_loads_service_account_from_file(tmp_path: Path) -> None:
    path = tmp_path / "service-account.json"
    config = VertexAIConfig(model="gemini-3.6-flash", project="example", location="us-central1", credentials=str(path))
    with pytest.raises(FileNotFoundError):
        config.create()

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path.write_text(
        json.dumps({
            "type": "service_account",
            "client_email": "test@example.test",
            "token_uri": "https://example.test/token",
            "private_key": key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            ).decode(),
        })
    )
    assert isinstance(config.create(), GeminiClient)


@pytest.mark.asyncio
@pytest.mark.parametrize("vertex", [False, True])
class TestGenerationConfig:
    async def test_default_request_and_authentication(self, api: GeminiAPI, context: Context, vertex: bool) -> None:
        config = api.vertex if vertex else api.config
        api.reply(candidate(types.Part(text="ok")))

        response = await generate(config, context)

        assert response == ModelResponse(ModelMessage("ok"))
        assert (response.model, response.provider) == ("gemini-3.6-flash", "google")
        [request] = api.requests
        assert request.method == "POST"
        assert json.loads(request.content) == {
            "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
            "generationConfig": {},
        }
        if vertex:
            assert str(request.url) == (
                "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/test-project/locations/us-central1/"
                "publishers/google/models/gemini-3.6-flash:generateContent"
            )
            assert request.headers["authorization"] == "Bearer vertex-token"
            assert "x-goog-api-key" not in request.headers
        else:
            assert (
                str(request.url)
                == "https://generativelanguage.googleapis.com/v1/models/gemini-3.6-flash:generateContent"
            )
            assert request.headers["x-goog-api-key"] == "test-key"
            assert "authorization" not in request.headers

    async def test_generation_options_and_cached_content(self, api: GeminiAPI, context: Context, vertex: bool) -> None:
        original = api.vertex if vertex else api.config
        config = original.copy(
            model="gemini-3.1-flash-image",
            temperature=0,
            top_p=0.9,
            top_k=3,
            max_output_tokens=8192,
            stop_sequences=["END"],
            presence_penalty=0.3,
            frequency_penalty=0.4,
            seed=1,
            response_modalities=["TEXT", "IMAGE"],
            image_config=types.ImageConfig(aspect_ratio="16:9", image_size="2K"),
            cached_content="cachedContents/123",
        )
        api.reply(candidate(types.Part(text="ok")))

        await generate(config, context)

        assert (original.response_modalities, original.image_config, original.cached_content) == (None, None, None)
        [request] = api.requests
        assert request.url.path.endswith("/models/gemini-3.1-flash-image:generateContent")
        cache_prefix = "projects/test-project/locations/us-central1/" if vertex else ""
        assert json.loads(request.content) == IsPartialDict({
            "cachedContent": cache_prefix + "cachedContents/123",
            "generationConfig": {
                "temperature": 0,
                "topP": 0.9,
                "topK": 3,
                "maxOutputTokens": 8192,
                "stopSequences": ["END"],
                "presencePenalty": 0.3,
                "frequencyPenalty": 0.4,
                "seed": 1,
                "responseModalities": ["TEXT", "IMAGE"],
                "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
            },
        })

    @pytest.mark.parametrize(
        ("level", "budget", "explicit", "expected"),
        [
            ("low", None, None, {"thinking_level": "LOW"}),
            (None, 1024, None, {"thinking_budget": 1024}),
            ("medium", 2048, None, {"thinking_level": "MEDIUM", "thinking_budget": 2048}),
            (None, None, types.ThinkingConfig(thinking_budget=512), {"thinking_budget": 512}),
            ("low", 1024, types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH), {"thinking_level": "HIGH"}),
        ],
    )
    async def test_thinking_options(
        self,
        api: GeminiAPI,
        context: Context,
        vertex: bool,
        level: ThinkingLevel | None,
        budget: int | None,
        explicit: types.ThinkingConfig | None,
        expected: dict[str, int | str],
    ) -> None:
        config = api.vertex if vertex else api.config
        api.reply(candidate(types.Part(text="ok")))
        await generate(config.copy(thinking_level=level, thinking_budget=budget, thinking_config=explicit), context)
        [request] = api.requests
        assert json.loads(request.content) == IsPartialDict({"generationConfig": {"thinkingConfig": expected}})
