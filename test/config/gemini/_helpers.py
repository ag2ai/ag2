# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from dataclasses import dataclass

import httpx
from fast_depends.pydantic import PydanticSerializer
from google.auth.credentials import Credentials
from google.genai import types

from ag2 import Context, tool
from ag2.config import GeminiConfig, VertexAIConfig
from ag2.events import ModelRequest, ModelResponse, TextInput
from ag2.tools.schemas import ToolSchema


@dataclass
class OfflineCredentials(Credentials):
    token: str = "vertex-token"
    expiry: None = None

    @property
    def quota_project_id(self) -> None:
        return None

    def refresh(self, request: object) -> None:
        raise AssertionError("Unexpected credential refresh")


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"{city}: sunny"


def candidate(*parts: types.Part, grounding: types.GroundingMetadata | None = None) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=list(parts)),
                grounding_metadata=grounding,
            )
        ]
    )


class GeminiAPI:
    """Script HTTP replies for the real SDK, retaining the requests in order."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.responses: list[httpx.Response] = []
        self.http_client = httpx.AsyncClient(transport=httpx.MockTransport(self), headers={"x-custom": "present"})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert self.responses, f"Unexpected {request.method} {request.url.path}"
        return self.responses.pop(0)

    @property
    def config(self) -> GeminiConfig:
        return GeminiConfig(model="gemini-3.6-flash", api_key="test-key", http_client=self.http_client)

    @property
    def vertex(self) -> VertexAIConfig:
        return VertexAIConfig(
            model="gemini-3.6-flash",
            credentials=OfflineCredentials(),
            project="test-project",
            location="us-central1",
            http_client=self.http_client,
        )

    def reply(self, *chunks: types.GenerateContentResponse, streaming: bool = False) -> None:
        payloads = [chunk.model_dump_json(by_alias=True, exclude_none=True) for chunk in chunks]
        if streaming:
            body = "".join(f"data: {payload}\n\n" for payload in payloads)
            media_type = "text/event-stream"
        else:
            [body] = payloads
            media_type = "application/json"
        self.responses.append(httpx.Response(200, headers={"content-type": media_type}, content=body))

    def reply_parts(self, *parts: types.Part, streaming: bool) -> None:
        chunks = [candidate(part) for part in parts] if streaming else [candidate(*parts)]
        self.reply(*chunks, streaming=streaming)


async def generate(
    config: GeminiConfig | VertexAIConfig, context: Context, *, tools: Iterable[ToolSchema] = ()
) -> ModelResponse:
    return await config.create()(
        messages=[ModelRequest([TextInput("Hello")])],
        context=context,
        tools=tools,
        response_schema=None,
        serializer=PydanticSerializer(),
    )
