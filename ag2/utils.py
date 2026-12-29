# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Callable
from functools import partial, wraps
from typing import Any

from anyio.to_thread import run_sync
from fast_depends import dependency_provider
from fast_depends.core import CallModel, build_call_model
from fast_depends.dependencies import Provider
from fast_depends.pydantic import PydanticSerializer
from fast_depends.utils import is_coroutine_callable

CONTEXT_OPTION_NAME = "__ctx__"
AGENT_CONTEXT_DEPENDENCY_KEY = "__ag2_agent__"
MODEL_CONFIG_CONTEXT_DEPENDENCY_KEY = "__ag2_model_config__"
# Maps each dependency key to the value the running agent was configured with
# (constructor, plugin defaults, or configuration inherited by a delegation).
# A context value that is not that same object was supplied for the request.
CONFIGURED_DEPENDENCIES_CONTEXT_KEY = "__ag2_configured_dependencies__"
# The prompt as the running agent composes it on its own, refreshed before each
# LLM call: after the agent's own middleware, before anything supplied for the
# current invocation only (plugin prompts, invocation middleware).
CONFIGURED_PROMPT_CONTEXT_KEY = "__ag2_configured_prompt__"


def _validate_timeout(timeout: float | None) -> None:
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("`timeout` must be a finite number > 0 seconds or None.")


def build_model(
    f: Callable[..., Any],
    *,
    sync_to_thread: bool = True,
    serialize_result: bool = True,
    use_fastdepends_errors: bool = False,
    provider: Provider | None = None,
) -> CallModel:
    return build_call_model(
        _to_async(f, sync_to_thread=sync_to_thread),
        dependency_provider=provider if provider is not None else dependency_provider,
        serializer_cls=PydanticSerializer(
            pydantic_config={"arbitrary_types_allowed": True},
            use_fastdepends_errors=use_fastdepends_errors,
        ),
        serialize_result=serialize_result,
    )


def _to_async(
    func: Callable[..., Any],
    *,
    sync_to_thread: bool = True,
) -> Callable[..., Any]:
    if is_coroutine_callable(func):
        return func

    if sync_to_thread:

        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            # A timeout must stop waiting even though the worker thread keeps running.
            return await run_sync(partial(func, *args, **kwargs), abandon_on_cancel=True)

    else:

        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

    return async_wrapper
