# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import inspect
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeAlias, overload

from fast_depends import Provider
from pydantic import create_model
from typing_extensions import TypeVar as TypeVar313

from ag2._invocation import _Invocation
from ag2.annotations import Context
from ag2.utils import build_model

from .proto import ResponseProto
from .schema import ResponseSchema

T = TypeVar313("T", default=str)

ResponseValidator: TypeAlias = Callable[
    [str, "Context", "Provider | None"],
    Awaitable[T],
]

ResponseHook: TypeAlias = Callable[..., Coroutine[Any, Any, T]] | Callable[..., T]


class CallableResponse(ResponseProto[T]):
    def __init__(
        self,
        validator: ResponseValidator[T],
        *,
        name: str,
        schema: dict[str, Any] | None,
        description: str | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.json_schema = schema
        self.system_prompt = None
        self.__execute = validator

    async def validate(
        self,
        content: str,
        context: "Context",
        provider: "Provider | None" = None,
    ) -> T:
        return await self.__execute(content, context, provider)


@overload
def response_schema(
    func: Callable[..., Coroutine[Any, Any, T]],
    *,
    name: str | None = None,
    description: str | None = None,
    schema: dict[str, Any] | None = None,
    sync_to_thread: bool = True,
    embed: bool = True,
) -> CallableResponse[T]: ...


@overload
def response_schema(
    func: Callable[..., T],
    *,
    name: str | None = None,
    description: str | None = None,
    schema: dict[str, Any] | None = None,
    sync_to_thread: bool = True,
    embed: bool = True,
) -> CallableResponse[T]: ...


@overload
def response_schema(
    func: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    schema: dict[str, Any] | None = None,
    sync_to_thread: bool = True,
    embed: bool = True,
) -> Callable[[ResponseHook[T]], CallableResponse[T]]: ...


def response_schema(
    func: ResponseHook[T] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    schema: dict[str, Any] | None = None,
    sync_to_thread: bool = True,
    embed: bool = True,
) -> Callable[[ResponseHook[T]], CallableResponse[T]] | CallableResponse[T]:
    def make_callable_schema(f: ResponseHook[T]) -> CallableResponse[T]:
        final_name = name or f.__name__

        validator, response_schema = _unwrap_message_to_fast_depends_decorator(
            f,
            final_name,
            sync_to_thread,
            embed,
        )

        return CallableResponse[T](
            validator,
            name=final_name,
            description=description or f.__doc__,
            schema=schema or response_schema.json_schema,
        )

    if func is not None:
        return make_callable_schema(func)
    return make_callable_schema


def _unwrap_message_to_fast_depends_decorator(
    func: ResponseHook[T],
    name: str,
    sync_to_thread: bool = True,
    embed: bool = True,
) -> tuple[ResponseValidator[T], ResponseSchema[Any]]:
    """Wrap ``func`` as a response validator. The returned schema describes the
    model's reply, which is ``func``'s input — not its ``T`` result."""
    model = build_model(func, sync_to_thread=sync_to_thread)

    dependant_params = model.flat_params

    if len(dependant_params) <= 1:
        if option := next(iter(dependant_params), None):
            is_multi_params = option.kind is inspect.Parameter.VAR_POSITIONAL
        else:
            is_multi_params = False
    else:
        is_multi_params = True

    schema: ResponseSchema[Any]
    if is_multi_params:
        fields: dict[str, Any] = {i.field_name: (i.field_type, i.default_value) for i in dependant_params}
        model_schema = ResponseSchema(create_model(name, **fields), embed=embed)
        schema = model_schema

        async def decode_wrapper(
            message: str,
            context: "Context",
            provider: "Provider | None",
        ) -> T:
            content = await model_schema.validate(message, context, provider)
            result: T = await _Invocation(model, content.model_dump(), provider=provider).run(context)
            return result

    else:
        option = dependant_params[0]
        single_schema = ResponseSchema(option.field_type, embed=embed)
        schema = single_schema

        async def decode_wrapper(
            message: str,
            context: "Context",
            provider: "Provider | None",
        ) -> T:
            content = await single_schema.validate(message, context, provider)
            result: T = await _Invocation(model, {option.field_name: content}, provider=provider).run(context)
            return result

    return decode_wrapper, schema
