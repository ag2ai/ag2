# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""ImagineArt image and video generation extension for AG2.

ImagineArt exposes image generation and a photo-plus-voice video model
through one REST API. Generation is asynchronous: a submit call returns a
generation id, and this extension polls the status endpoint until the
output URLs are ready, so an agent gets finished media from one tool call.

Maintainer: sx4im
Docs: https://docs.ag2.ai/docs/user-guide/extensions/tools/media/imagineart/
"""

import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Annotated, Any

import anyio
import httpx
from ag2.annotations import Context, Variable
from ag2.events import ToolResult
from ag2.middleware import ToolMiddleware
from ag2.tools.builtin._resolve import resolve_variable
from ag2.tools.final import Toolkit, tool
from ag2.tools.final.function_tool import FunctionTool
from pydantic import Field

_API_KEY_ENV_VAR = "IMAGINE_API_KEY"  # pragma: allowlist secret

_DEFAULT_IMAGE_MODEL = "imagineart-2.0"
_VIDEO_MODEL = "imagineart-frame-1.0"


@dataclass(slots=True)
class ImagineArtImageResult:
    generation_id: str
    model: str
    image_urls: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ImagineArtVideoResult:
    generation_id: str
    model: str
    video_urls: list[str] = field(default_factory=list)


def _text(raw: Any, key: str) -> str:
    """Return ``raw[key]`` when *raw* is a mapping holding a string there, else ``""``."""
    if not isinstance(raw, dict):
        return ""
    value = raw.get(key)
    return value if isinstance(value, str) else ""


def _urls(raw: dict[str, Any], key: str) -> list[str]:
    """Collect the ``url`` of each entry in the list at ``raw[key]``."""
    items = raw.get(key)
    if not isinstance(items, list):
        return []
    return [url for item in items if (url := _text(item, "url"))]


def _raise_for_status(response: httpx.Response) -> None:
    """Raise ``httpx.HTTPStatusError`` carrying ImagineArt's own error message.

    The API key travels in a header, never in the URL, so neither the message
    nor the request URL attached to the error exposes it.
    """
    if response.is_success:
        return

    try:
        detail = _text(response.json(), "message")
    except ValueError:
        detail = ""

    message = f"ImagineArt API returned HTTP {response.status_code}"
    if detail:
        message += f": {detail}"
    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            message += f" (Retry-After: {retry_after})"
    raise httpx.HTTPStatusError(message, request=response.request, response=response)


async def _request(
    client_kwargs: dict[str, Any],
    api_key: str | None,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one request against the ImagineArt REST API.

    Args:
        client_kwargs: Keyword arguments for the ``httpx.AsyncClient`` to open.
        api_key: ImagineArt API key. When ``None``, ``IMAGINE_API_KEY`` is read
            from the environment at call time.
        method: HTTP method.
        path: Endpoint path, resolved against the client's base URL.
        body: JSON request body.

    Returns:
        The ``data`` object of the response envelope, or an empty dict when
        the payload does not carry one.

    Raises:
        ValueError: If no API key is available.
        httpx.HTTPStatusError: If ImagineArt answers with a non-2xx status code.
    """
    key = api_key or os.environ.get(_API_KEY_ENV_VAR)
    if not key:
        raise ValueError(f"An ImagineArt API key is required: pass api_key=... or set {_API_KEY_ENV_VAR}.")

    async with httpx.AsyncClient(**client_kwargs) as client:
        response = await client.request(
            method,
            path,
            json=body,
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
        )
        _raise_for_status(response)
        raw = response.json()

    data = raw.get("data") if isinstance(raw, dict) else None
    return data if isinstance(data, dict) else {}


async def _generate(
    client_kwargs: dict[str, Any],
    api_key: str | None,
    kind: str,
    model: str,
    model_input: dict[str, Any],
    *,
    poll_interval: float,
    max_wait: float,
) -> dict[str, Any]:
    """Submit one generation and poll until it completes, fails, or times out.

    Args:
        client_kwargs: Keyword arguments for the ``httpx.AsyncClient`` to open.
        api_key: ImagineArt API key, or ``None`` to read the environment.
        kind: ``"image"`` or ``"video"``, selecting the submit endpoint.
        model: Model id to submit.
        model_input: The model's ``input`` object; ``None`` entries are dropped.
        poll_interval: Seconds to wait between status checks.
        max_wait: Seconds to wait for completion before giving up.

    Returns:
        The completed generation object, including its output URLs.

    Raises:
        RuntimeError: If the generation fails or returns no id or output.
        TimeoutError: If the generation is still running after ``max_wait``.
        httpx.HTTPStatusError: If ImagineArt answers with a non-2xx status code.
    """
    generation = await _request(
        client_kwargs,
        api_key,
        "POST",
        f"/v1/{kind}/generate",
        body={"model": model, "input": {k: v for k, v in model_input.items() if v is not None}},
    )
    generation_id = _text(generation, "id")
    if not generation_id:
        raise RuntimeError("The ImagineArt API did not return a generation id.")

    deadline = time.monotonic() + max_wait
    while generation.get("status") not in ("completed", "failed"):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"ImagineArt generation {generation_id} was still {generation.get('status') or 'running'} "
                f"after {max_wait:g} seconds. Check it later in your ImagineArt API history."
            )
        await anyio.sleep(poll_interval)
        generation = await _request(client_kwargs, api_key, "GET", f"/v1/generations/{generation_id}/status")

    if generation.get("status") == "failed":
        raise RuntimeError(_text(generation, "message") or _text(generation, "error") or "The generation failed.")
    return generation


class ImagineArtToolkit(Toolkit):
    """Toolkit that generates images and talking-head video through ImagineArt.

    The two tools mirror ImagineArt's generation endpoints:
      - ``imagineart_generate_image``: text prompt to image URLs
      - ``imagineart_generate_video``: a photo plus a voice clip to a
        lip-synced video URL

    By default, passing the whole toolkit to an agent registers both tools.
    To use a subset, or to customise per-tool defaults, call the factory
    methods and pass the returned tools to the agent::

        toolkit = ImagineArtToolkit(api_key="...")

        # both tools
        agent = Agent("a", config=config, tools=[toolkit])

        # only image generation, with custom defaults
        agent = Agent("a", config=config, tools=[toolkit.generate_image(aspect_ratio="16:9")])

    Generation is asynchronous on ImagineArt's side; each tool submits, then
    polls until the output is ready, so a call typically takes seconds for
    an image and longer for video.

    An ImagineArt ``api_key`` is required. When it is omitted,
    ``IMAGINE_API_KEY`` is read from the environment at call time.
    """

    __slots__ = (
        "_api_key",
        "_aspect_ratio",
        "_base_url",
        "_max_wait",
        "_model",
        "_poll_interval",
        "_proxy",
        "_timeout",
        "_verify",
    )

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = "https://api.imagine.art",
        timeout: float = 60.0,
        proxy: str | None = None,
        verify: bool = True,
        model: str | Variable = _DEFAULT_IMAGE_MODEL,
        aspect_ratio: str | Variable | None = None,
        poll_interval: float = 3.0,
        max_wait: float = 600.0,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> None:
        """Build the toolkit and its two default tools.

        Args:
            api_key: ImagineArt API key. Falls back to ``IMAGINE_API_KEY``,
                read from the environment at call time.
            base_url: ImagineArt API root. Trailing slashes are stripped.
            timeout: Per-request timeout in seconds.
            proxy: Proxy URL for the outgoing HTTP connection.
            verify: Whether to verify the server's TLS certificate.
            model: Default image model id for ``imagineart_generate_image``.
            aspect_ratio: Default image aspect ratio, e.g. ``"16:9"``. Left
                unset, the model's own default applies.
            poll_interval: Seconds between generation status checks.
            max_wait: Seconds to wait for a generation before giving up.
            middleware: Middleware applied to every tool in the toolkit.
        """
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._proxy = proxy
        self._verify = verify
        self._model = model
        self._aspect_ratio = aspect_ratio
        self._poll_interval = poll_interval
        self._max_wait = max_wait

        super().__init__(
            self.generate_image(),
            self.generate_video(),
            name="imagineart_toolkit",
            middleware=middleware,
        )

    def generate_image(
        self,
        *,
        model: str | Variable | None = None,
        aspect_ratio: str | Variable | None = None,
        name: str = "imagineart_generate_image",
        description: str = (
            "Generate an image from a text prompt using ImagineArt. Returns the generated image URLs. "
            "Generation takes a few seconds."
        ),
        middleware: Iterable[ToolMiddleware] = (),
    ) -> FunctionTool:
        """Build the image generation tool.

        Args:
            model: Image model id. Defaults to the toolkit's ``model``.
            aspect_ratio: Default aspect ratio, e.g. ``"16:9"``. A per-call
                ``aspect_ratio`` from the model takes precedence. Defaults to
                the toolkit's ``aspect_ratio``.
            name: Tool name registered with the agent.
            description: Tool description shown to the model.
            middleware: Middleware applied to this tool.

        Returns:
            A ``FunctionTool`` that submits to ImagineArt's ``/v1/image/generate``
            endpoint and polls for the result.
        """
        api_key = self._api_key
        client_kwargs = self._client_kwargs()
        poll_interval = self._poll_interval
        max_wait = self._max_wait
        default_model = self._model if model is None else model
        default_aspect_ratio = self._aspect_ratio if aspect_ratio is None else aspect_ratio

        @tool(name=name, description=description, middleware=middleware)
        async def imagineart_generate_image(
            prompt: Annotated[str, Field(description="What to create, up to 2000 characters.")],
            ctx: Context,
            aspect_ratio: Annotated[
                str | None,
                Field(description="Aspect ratio such as '1:1', '16:9' or '9:16'. Omit for the default."),
            ] = None,
        ) -> ToolResult:
            """Generate an image with ImagineArt and return its URLs."""
            resolved_model = resolve_variable(default_model, ctx, param_name="model")
            resolved_aspect_ratio = aspect_ratio or resolve_variable(
                default_aspect_ratio, ctx, param_name="aspect_ratio"
            )
            generation = await _generate(
                client_kwargs,
                api_key,
                "image",
                resolved_model,
                {"prompt": prompt, "aspect_ratio": resolved_aspect_ratio},
                poll_interval=poll_interval,
                max_wait=max_wait,
            )
            image_urls = _urls(generation, "images")
            if not image_urls:
                raise RuntimeError("The generation completed without any image URL.")
            return ToolResult(
                ImagineArtImageResult(
                    generation_id=_text(generation, "id"),
                    model=resolved_model,
                    image_urls=image_urls,
                )
            )

        return imagineart_generate_image

    def generate_video(
        self,
        *,
        name: str = "imagineart_generate_video",
        description: str = (
            "Turn a photo and a voice clip into a lip-synced talking video using ImagineArt. "
            "Both inputs are public https URLs; the audio runs 1-60 seconds and sets the video length. "
            "Returns the generated video URL."
        ),
        middleware: Iterable[ToolMiddleware] = (),
    ) -> FunctionTool:
        """Build the video generation tool.

        Args:
            name: Tool name registered with the agent.
            description: Tool description shown to the model.
            middleware: Middleware applied to this tool.

        Returns:
            A ``FunctionTool`` that submits to ImagineArt's ``/v1/video/generate``
            endpoint and polls for the result.
        """
        api_key = self._api_key
        client_kwargs = self._client_kwargs()
        poll_interval = self._poll_interval
        max_wait = self._max_wait

        @tool(name=name, description=description, middleware=middleware)
        async def imagineart_generate_video(
            image_url: Annotated[
                str,
                Field(description="Public https URL of a clear, front-facing photo with one visible face."),
            ],
            audio_url: Annotated[
                str,
                Field(description="Public https URL of a clean speech clip, 1-60 seconds long."),
            ],
            prompt: Annotated[
                str | None,
                Field(description="Optional expression and motion direction, up to 500 characters."),
            ] = None,
        ) -> ToolResult:
            """Generate a talking-head video with ImagineArt and return its URL."""
            generation = await _generate(
                client_kwargs,
                api_key,
                "video",
                _VIDEO_MODEL,
                {"image_url": image_url, "audio_url": audio_url, "resolution": "720p", "prompt": prompt},
                poll_interval=poll_interval,
                max_wait=max_wait,
            )
            video_urls = _urls(generation, "videos")
            if not video_urls:
                raise RuntimeError("The generation completed without any video URL.")
            return ToolResult(
                ImagineArtVideoResult(
                    generation_id=_text(generation, "id"),
                    model=_VIDEO_MODEL,
                    video_urls=video_urls,
                )
            )

        return imagineart_generate_video

    def _client_kwargs(self) -> dict[str, Any]:
        """Snapshot the connection settings as ``httpx.AsyncClient`` keyword arguments."""
        return {
            "base_url": self._base_url,
            "timeout": self._timeout,
            "proxy": self._proxy,
            "verify": self._verify,
        }
