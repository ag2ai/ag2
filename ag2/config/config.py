# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, Self

from ag2.exceptions import FilesAPIUnsupportedError

from .client import LLMClient

if TYPE_CHECKING:
    from ag2.files.protocol import FilesClient


class ModelProvider(str, Enum):
    ANTHROPIC = "anthropic"
    BEDROCK = "bedrock"
    DASHSCOPE = "dashscope"
    GEMINI = "gemini"
    LITELLM = "litellm"
    MISTRAL = "mistral"
    OLLAMA = "ollama"
    OPENAI = "openai"
    TYPESAFE = "typesafe"
    VERTEXAI = "vertexai"
    XAI = "xai"
    ZAI = "zai"


class ModelConfig(Protocol):
    @property
    def provider(self) -> ModelProvider:
        raise NotImplementedError

    @property
    def model(self) -> str | None:
        """The model this config asks for, or ``None`` when the backend picks its own.

        An ACP agent with no ``model`` set runs on the agent's default, which the
        config cannot name. A config that has no notion of a model at all raises
        ``NotImplementedError`` instead.
        """
        raise NotImplementedError

    def copy(self) -> Self: ...

    def create(self) -> LLMClient: ...

    # `Any` because the purpose type is the provider's own; `FilesAPI` hands over a plain `str`.
    # A bare `raise NotImplementedError` body would make mypy treat this default as abstract,
    # so every config that inherits it (e.g. `OllamaConfig`) could not be instantiated.
    def create_files_client(self) -> "FilesClient[Any]":
        raise FilesAPIUnsupportedError(type(self).__name__)
