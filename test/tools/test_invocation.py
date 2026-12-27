# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator
from typing import Annotated

import pytest
from fast_depends import Provider
from pydantic import AfterValidator, AliasChoices, Field, StringConstraints

from ag2 import Context, Depends, Inject, Variable, tool
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent


@pytest.mark.asyncio
async def test_nested_dependencies_bind_public_inputs_and_keep_their_lifetime(context: Context) -> None:
    async def open_notes(notes: Annotated[list[str], Inject()]) -> AsyncGenerator[list[str]]:
        notes.append("open")
        try:
            yield notes
        finally:
            notes.append("closed")

    def format_label(label: str, resource: Annotated[list[str], Depends(open_notes)]) -> str:
        return f"{label.upper()}: {', '.join(resource)}"

    @tool
    def read_label(formatted: Annotated[str, Depends(format_label)]) -> str:
        return formatted

    notes: list[str] = []
    context.dependencies["notes"] = notes
    call = ToolCallEvent(name=read_label.name, arguments='{"label": "sample"}')
    assert await read_label(call, context) == ToolResultEvent.from_call(call, "SAMPLE: open")
    assert notes == ["open", "closed"]


@pytest.mark.asyncio
async def test_ordinary_variadic_input(context: Context) -> None:
    @tool
    def echo(*items: object, title: str, **extras: object) -> str:
        return f"{title}: {items}, {extras['detail']}"

    call = ToolCallEvent(name=echo.name, arguments='{"title": "sample", "detail": "more"}')
    assert await echo(call, context) == ToolResultEvent.from_call(call, "sample: (), more")


@pytest.mark.asyncio
async def test_normalized_extra_keywords_coexist_with_dependencies(context: Context) -> None:
    def get_label() -> str:
        return "sample"

    @tool
    def caption(
        label: Annotated[str, Depends(get_label)],
        **extras: dict[Annotated[str, StringConstraints(to_lower=True)], object],
    ) -> str:
        return f"{label}: {extras['detail']}"

    call = ToolCallEvent(name=caption.name, arguments='{"Detail": "more"}')
    assert await caption(call, context) == ToolResultEvent.from_call(call, "sample: more")


@pytest.mark.asyncio
async def test_normalized_extra_keywords_cannot_replace_a_dependency(context: Context) -> None:
    def get_label() -> str:
        return "sample"

    def add_default_label(extras: dict[str, object]) -> dict[str, object]:
        return {"label": "default", **extras}

    @tool
    def caption(
        label: Annotated[str, Depends(get_label)],
        **extras: Annotated[dict[str, object], AfterValidator(add_default_label)],
    ) -> str:
        pytest.fail("A collision must be rejected before the tool body runs")

    # The caller supplies no arguments. The validator introduces the collision.
    result = await caption(ToolCallEvent(name=caption.name), context)
    assert isinstance(result, ToolErrorEvent)
    assert isinstance(result.error, ValueError)
    assert "reserved parameter names: label" in str(result.error)


@pytest.mark.asyncio
async def test_public_validation_aliases_still_work(context: Context) -> None:
    @tool
    def echo(title: Annotated[str, Field(validation_alias="caption")]) -> str:
        return title

    call = ToolCallEvent(name=echo.name, arguments='{"caption": "sample"}')
    assert await echo(call, context) == ToolResultEvent.from_call(call, "sample")


@pytest.mark.asyncio
async def test_active_provider_resolves_nested_dependencies(context: Context) -> None:
    def base() -> str:
        return "base"

    def configured_suffix(suffix: Annotated[str, Variable()]) -> str:
        return suffix

    def override(title: str, ending: Annotated[str, Depends(configured_suffix)]) -> str:
        return title + ending

    @tool
    def greet(title: str, greeting: Annotated[str, Depends(base)]) -> str:
        return greeting

    provider = context.dependency_provider = Provider()
    provider.override(base, override)
    context.variables["suffix"] = "!"
    call = ToolCallEvent(name=greet.name, arguments='{"title": "Hello"}')
    assert await greet(call, context) == ToolResultEvent.from_call(call, "Hello!")


@pytest.mark.asyncio
async def test_provider_changes_apply_to_the_next_tool_call(context: Context) -> None:
    provider = context.dependency_provider = Provider()

    def original() -> str:
        return "first"

    def replacement() -> str:
        return "second"

    async def update_provider() -> None:
        provider.override(original, replacement)

    def sibling(label: Annotated[str, Depends(original)]) -> str:
        return label

    @tool
    def caption(updated: Annotated[None, Depends(update_provider)], label: Annotated[str, Depends(sibling)]) -> str:
        return label

    # The runtime provider owns the graph below this dependency edge.
    provider.override(sibling, sibling)
    call = ToolCallEvent(name=caption.name)
    assert await caption(call, context) == ToolResultEvent.from_call(call, "first")
    assert await caption(call, context) == ToolResultEvent.from_call(call, "second")


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("variadic", ["args", "kwargs"])
async def test_variadic_definition_cannot_share_a_dependency_binding(
    context: Context, override: bool, variadic: str
) -> None:
    def label() -> str:
        return "label"

    def formatted(options: Annotated[str, Depends(label)]) -> str:
        return options

    def base() -> str:
        return "base"

    dependency = Depends(base if override else formatted)

    def positional(shown: Annotated[str, dependency], *options: str) -> str:
        return shown

    def keyword(shown: Annotated[str, dependency], **options: str) -> str:
        return shown

    # The tool receives no caller arguments in either case.
    exposed = tool(positional if variadic == "args" else keyword)
    if override:
        provider = context.dependency_provider = Provider()
        provider.override(base, formatted)

    call = ToolCallEvent(name=exposed.name)
    result = await exposed(call, context)
    assert isinstance(result, ToolErrorEvent)
    assert str(result.error) == "Variadic parameters conflict with dependency injection or MCP Resolve: options"


@pytest.mark.asyncio
async def test_public_default_does_not_replace_a_nested_injection(context: Context) -> None:
    def format_label(style: Annotated[str, Inject()]) -> str:
        return style.upper()

    @tool
    def read_label(style: str = "plain", *, formatted: Annotated[str, Depends(format_label)]) -> str:
        return f"{style}: {formatted}"

    context.dependencies["style"] = "sample"
    call = ToolCallEvent(name=read_label.name)
    assert await read_label(call, context) == ToolResultEvent.from_call(call, "plain: SAMPLE")


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("depends", [False, True])
async def test_tools_reject_caller_names_owned_by_di(context: Context, nested: bool, depends: bool) -> None:
    def get_label() -> str:
        pytest.fail("Argument validation must precede dependency execution")

    binding = Depends(get_label) if depends else Inject()

    def format_label(label: Annotated[str, binding]) -> str:
        return label.upper()

    def caption(formatted: Annotated[str, Depends(format_label)]) -> str:
        return formatted

    exposed = tool(caption if nested else format_label)
    call = ToolCallEvent(name=exposed.name, arguments='{"label": "sample"}')
    result = await exposed(call, context)
    assert isinstance(result, ToolErrorEvent)
    assert isinstance(result.error, ValueError)
    assert "reserved parameter names: label" in str(result.error)


@pytest.mark.asyncio
async def test_dependency_binding_can_validate_its_own_name(context: Context) -> None:
    @tool
    def caption(label: Annotated[str, Inject(cast=True), Field(validation_alias=AliasChoices("label"))]) -> str:
        return label

    context.dependencies["label"] = "sample"
    call = ToolCallEvent(name=caption.name)
    assert await caption(call, context) == ToolResultEvent.from_call(call, "sample")


@pytest.mark.asyncio
async def test_dependency_binding_cannot_use_an_alternate_validation_alias(context: Context) -> None:
    @tool
    def name(label: Annotated[str, Inject(cast=True), Field(validation_alias="title")]) -> str:
        return label

    call = ToolCallEvent(name=name.name)
    result = await name(call, context)
    assert isinstance(result, ToolErrorEvent)
    assert str(result.error) == "Parameter 'label' cannot use a different validation alias for a framework binding"


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ["[]", "null", "42"])
async def test_arguments_must_be_an_object(context: Context, arguments: str) -> None:
    @tool
    def label() -> str:
        return "label"

    call = ToolCallEvent(name=label.name, arguments=arguments)
    result = await label(call, context)
    assert isinstance(result, ToolErrorEvent)
    assert str(result.error) == "Invocation arguments must be a mapping with string keys"
