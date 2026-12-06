# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator
from typing import Annotated, Any

import pytest
from fast_depends import Provider
from fast_depends.core import build_call_model
from pydantic import Field

from ag2 import Context, Depends, Inject, Variable
from ag2._invocation import _Invocation, _prepare_invocation
from ag2.events import ToolCallEvent, ToolResultEvent
from ag2.tools import tool
from ag2.utils import build_model


def _base(offset: Annotated[int, Inject()]) -> int:
    return offset


def _nested(multiplier: Annotated[int, Variable()]) -> int:
    return multiplier


def _override(level: int, factor: Annotated[int, Depends(_nested)]) -> int:
    return level * factor


def _root(level: int, answer: Annotated[int, Depends(_base)], context: Context) -> int:
    return level + answer


@pytest.mark.parametrize(
    "name", ["answer", "offset", "context", "__ctx__", "stack", "cache_dependencies", "nested", "dependency_provider"]
)
def test_reserved_argument_names(name: str) -> None:
    model = build_model(_root, provider=Provider())
    with pytest.raises(ValueError, match=name):
        _prepare_invocation(model, {name})


def test_active_override_changes_names_reserved_for_di() -> None:
    model = build_model(_root, provider=Provider())
    provider = Provider()
    provider.override(_base, _override)

    for name in ("factor", "multiplier"):
        with pytest.raises(ValueError, match=name):
            _prepare_invocation(model, {name}, provider=provider)

    _prepare_invocation(model, {"level", "offset"}, provider=provider)


def _root_with_ambiguous_name(offset: int, answer: Annotated[int, Depends(_base)]) -> int:
    return offset + answer


def test_di_reserves_names_even_when_public_in_another_scope() -> None:
    model = build_model(_root_with_ambiguous_name, provider=Provider())
    with pytest.raises(ValueError, match="offset"):
        _prepare_invocation(model, {"offset"})


def _offset_alias(offset: Annotated[int, Inject(cast=True), Field(validation_alias="value")]) -> int:
    return offset


def test_injected_fields_cannot_read_other_input_keys() -> None:
    with pytest.raises(ValueError, match="validation alias"):
        _prepare_invocation(build_model(_offset_alias), set())


def test_resolved_names_are_not_caller_inputs_or_di_bindings() -> None:
    model = build_model(_root, provider=Provider())
    with pytest.raises(ValueError, match="level"):
        _prepare_invocation(model, {"level"}, resolved_names={"level"})
    with pytest.raises(ValueError, match="offset"):
        _prepare_invocation(model, set(), resolved_names={"offset"})


def test_extra_dependencies_are_checked() -> None:
    model = build_call_model(_root, dependency_provider=Provider(), extra_dependencies=(Depends(_nested),))
    with pytest.raises(ValueError, match="multiplier"):
        _prepare_invocation(model, {"multiplier"})


def _nested_replacement() -> int:
    return 4


@pytest.mark.asyncio
async def test_checked_provider_graph_is_used_until_call_finishes(context: Context) -> None:
    model = build_model(_root, provider=Provider())
    provider = Provider()
    provider.override(_base, _override)
    context.variables["multiplier"] = 2

    invocation = _Invocation(model, {"level": 3}, provider=provider)
    provider.override(_nested, _nested_replacement)

    assert await invocation.run(context) == 9
    assert await _Invocation(model, {"level": 3}, provider=provider).run(context) == 15


def _format_label(label: str) -> str:
    return label.upper()


def _read_label(formatted: Annotated[str, Depends(_format_label)]) -> str:
    return formatted


def _echo_extra(**extras: Any) -> str:
    return str(extras["extra"])


@pytest.mark.asyncio
async def test_regular_tools_still_bind_dependency_inputs_and_extra_kwargs(context: Context) -> None:
    read = tool(_read_label)
    call = ToolCallEvent(name=read.name, arguments='{"label": "sample"}')
    assert await read(call, context) == ToolResultEvent.from_call(call, "SAMPLE")

    echo = tool(_echo_extra)
    call = ToolCallEvent(name=echo.name, arguments='{"extra": "sample"}')
    assert await echo(call, context) == ToolResultEvent.from_call(call, "sample")


async def _open_resource(state: Annotated[list[str], Inject()]) -> AsyncGenerator[list[str]]:
    state.append("open")
    try:
        yield state
    finally:
        state.append("closed")


def _use_resource(resource: Annotated[list[str], Depends(_open_resource)]) -> tuple[str, ...]:
    return tuple(resource)


@pytest.mark.asyncio
async def test_generator_dependencies_keep_their_lifetime(context: Context) -> None:
    state: list[str] = []
    context.dependencies["state"] = state
    use_resource = tool(_use_resource)
    call = ToolCallEvent(name=use_resource.name)
    assert await use_resource(call, context) == ToolResultEvent.from_call(call, ("open",))
    assert state == ["open", "closed"]
