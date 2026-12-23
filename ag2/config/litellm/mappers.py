# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from litellm.types.utils import Usage as LiteLLMUsage

from ag2.events import Usage


def normalize_usage(usage: LiteLLMUsage) -> Usage:
    """Map LiteLLM's usage onto ``Usage``.

    LiteLLM already counts cache reads and writes inside ``prompt_tokens`` for every
    provider, which is the meaning ADR 0036 gives the field. Cache writes arrive as
    ``cache_creation_tokens`` from Anthropic-style providers and as ``cache_write_tokens``
    from OpenAI.
    """
    prompt_details = usage.prompt_tokens_details
    completion_details = usage.completion_tokens_details
    cache_creation: int | None = None
    if prompt_details:
        # LiteLLM deletes these attributes, not just leaves them None, when the provider sent no value.
        cache_creation = getattr(prompt_details, "cache_creation_tokens", None)
        if cache_creation is None:
            cache_creation = getattr(prompt_details, "cache_write_tokens", None)
    return Usage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        cache_read_input_tokens=prompt_details.cached_tokens if prompt_details else None,
        cache_creation_input_tokens=cache_creation,
        thinking_tokens=completion_details.reasoning_tokens if completion_details else None,
    )
