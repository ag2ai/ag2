# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, replace
from typing import Any, Self, TypedDict

from typing_extensions import Unpack

from ag2.config.config import ModelConfig, ModelProvider

from .litellm_client import CreateOptions, LiteLLMClient, ReasoningEffort, ToolChoice


class LiteLLMConfigOverrides(TypedDict, total=False):
    model: str
    api_key: str | None
    base_url: str | None
    api_version: str | None
    timeout: float | None
    num_retries: int | None
    temperature: float | None
    top_p: float | None
    streaming: bool
    max_tokens: int | None
    frequency_penalty: float | None
    presence_penalty: float | None
    seed: int | None
    stop: str | list[str] | None
    tool_choice: ToolChoice | None
    parallel_tool_calls: bool | None
    reasoning_effort: ReasoningEffort | None
    metadata: dict[str, Any] | None
    drop_params: bool
    extra_headers: dict[str, str] | None
    extra_body: dict[str, Any] | None


@dataclass(slots=True)
class LiteLLMConfig(ModelConfig):
    """Configure any model LiteLLM routes to, through the LiteLLM SDK.

    `model` takes LiteLLM's `provider/model` form, e.g. `anthropic/claude-sonnet-4-5`,
    `bedrock/<model id>`, `vertex_ai/gemini-2.5-flash` or `azure/<deployment>`. Credentials
    left unset here are read by LiteLLM from each provider's own environment variables.

    `drop_params` is on by default: a setting the chosen provider does not accept, such as
    `seed` or `frequency_penalty` on Anthropic, is dropped instead of failing the request.
    """

    model: str
    api_key: str | None = None
    base_url: str | None = None
    api_version: str | None = None
    timeout: float | None = None
    num_retries: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    streaming: bool = False
    max_tokens: int | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: ReasoningEffort | None = None
    metadata: dict[str, Any] | None = None
    drop_params: bool = True
    extra_headers: dict[str, str] | None = None
    extra_body: dict[str, Any] | None = None

    @property
    def provider(self) -> ModelProvider:
        return ModelProvider.LITELLM

    def copy(self, /, **overrides: Unpack[LiteLLMConfigOverrides]) -> Self:
        return replace(self, **overrides)

    def create(self) -> LiteLLMClient:
        options = CreateOptions(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            api_version=self.api_version,
            timeout=self.timeout,
            num_retries=self.num_retries,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            seed=self.seed,
            stop=self.stop,
            tool_choice=self.tool_choice,
            parallel_tool_calls=self.parallel_tool_calls,
            reasoning_effort=self.reasoning_effort,
            metadata=self.metadata,
            drop_params=self.drop_params,
            extra_headers=self.extra_headers,
            extra_body=self.extra_body,
            stream=self.streaming,
            stream_options={"include_usage": True} if self.streaming else None,
        )
        return LiteLLMClient(create_options=options)
