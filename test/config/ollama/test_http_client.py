# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from dirty_equals import IsPartialDict
from ollama import ChatResponse, Message

from ag2 import Context, tool
from ag2.config import OllamaConfig
from ag2.events import (
    BaseEvent,
    DataInput,
    ImageInput,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelRequest,
    ModelResponse,
    TextInput,
    Usage,
)
from test.config.ollama._helpers import FakeOllama, ask, make_chunk


def get_weather(city: str) -> str:
    """Weather for a city."""
    return city


@pytest.mark.asyncio
class TestHttpClient:
    @pytest.mark.parametrize(
        ("host", "url"),
        [
            (None, "http://localhost:11434/api/chat"),
            ("ollama.test", "http://ollama.test:11434/api/chat"),
            ("http://ollama.test:1234", "http://ollama.test:1234/api/chat"),
        ],
    )
    async def test_chat_endpoint(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context, host: str | None, url: str
    ) -> None:
        config = ollama_config if host is None else ollama_config.copy(host=host)

        await ask(config, context)

        assert ollama.request.method == "POST"
        assert ollama.request.url == httpx.URL(url)

    async def test_bearer_token_and_headers_do_not_modify_the_callers_client(
        self, ollama: FakeOllama, context: Context
    ) -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(ollama.handle), headers={"x-trace": "t1"}, timeout=7
        ) as client:
            headers = client.headers.copy()
            config = OllamaConfig(model="m1", http_client=client, api_key="secret", host="http://ollama.test:1234")

            await ask(config, context)

            request = ollama.request
            assert dict(request.headers) == IsPartialDict({"authorization": "Bearer secret", "x-trace": "t1"})
            assert request.extensions == IsPartialDict({"timeout": httpx.Timeout(7).as_dict()})
            assert client.base_url == httpx.URL("")
            assert client.headers == headers
            assert client.timeout == httpx.Timeout(7)
            assert not client.is_closed

    @pytest.mark.parametrize("stop", ["END", ["END", "STOP"]])
    async def test_request_carries_options_and_tools(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context, stop: str | list[str]
    ) -> None:
        config = ollama_config.copy(
            model="weather",
            streaming=True,
            temperature=0.2,
            top_p=0.9,
            max_tokens=50,
            seed=0,
            stop=stop,
            frequency_penalty=0.1,
            presence_penalty=0.3,
        )

        await ask(config, context, tools=await tool(get_weather).schemas(context))

        assert json.loads(ollama.request.content) == {
            "model": "weather",
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
            "options": {
                "temperature": 0.2,
                "top_p": 0.9,
                "num_predict": 50,
                "seed": 0,
                "stop": stop,
                "frequency_penalty": 0.1,
                "presence_penalty": 0.3,
            },
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Weather for a city.",
                        "parameters": {
                            "type": "object",
                            "required": ["city"],
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                }
            ],
        }

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_vision_request_and_length_limited_reply(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context, streaming: bool
    ) -> None:
        context.prompt.append("Describe images.")
        request = ModelRequest([
            DataInput({"image_id": 7}),
            TextInput("What do you see?"),
            ImageInput(data=b"\x89PNG\r\n", media_type="image/png"),
        ])
        ollama.chunks = [
            ChatResponse(
                model="vision:latest",
                message=Message(role="assistant", content="A"),
                done=True,
                done_reason="length",
                prompt_eval_count=21,
                eval_count=1,
            )
        ]

        config = ollama_config.copy(model="vision", streaming=streaming, max_tokens=1)
        result, events = await ask(config, context, messages=[request])

        assert json.loads(ollama.request.content) == {
            "model": "vision",
            "stream": streaming,
            "options": {"num_predict": 1},
            "tools": [],
            "messages": [
                {"role": "system", "content": "Describe images."},
                {"role": "user", "content": '{"image_id":7}'},
                {"role": "user", "content": "What do you see?", "images": ["iVBORw0K"]},
            ],
        }
        assert result == ModelResponse(
            ModelMessage("A"), usage=Usage(prompt_tokens=21, completion_tokens=1, total_tokens=22)
        )
        assert (result.model, result.provider, result.finish_reason) == ("vision:latest", "ollama", "length")
        assert events == [*([ModelMessageChunk("A")] if streaming else []), ModelMessage("A")]

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_reasoning_text_and_final_usage(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context, streaming: bool
    ) -> None:
        expected: list[BaseEvent]
        if streaming:
            ollama.chunks = [
                make_chunk(thinking="let me "),
                make_chunk(thinking="think"),
                make_chunk(content="Par"),
                make_chunk(content="is"),
                make_chunk(done=True),
            ]
            expected = [
                ModelReasoning("let me "),
                ModelReasoning("think"),
                ModelMessageChunk("Par"),
                ModelMessageChunk("is"),
            ]
        else:
            ollama.chunks = [make_chunk(content="Paris", thinking="let me think", done=True)]
            expected = [ModelReasoning("let me think")]

        result, events = await ask(ollama_config.copy(streaming=streaming), context)

        assert json.loads(ollama.request.content) == {
            "model": "m1",
            "stream": streaming,
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [],
        }
        assert result == ModelResponse(
            ModelMessage("Paris"), usage=Usage(prompt_tokens=4, completion_tokens=6, total_tokens=10)
        )
        assert (result.model, result.provider, result.finish_reason) == ("resolved-model", "ollama", "stop")
        assert events == [*expected, ModelMessage("Paris")]
