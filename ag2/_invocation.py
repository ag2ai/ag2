# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Collection, Mapping
from contextlib import AsyncExitStack
from copy import copy
from itertools import chain
from typing import TYPE_CHECKING, Any

from fast_depends import Provider
from fast_depends.core import CallModel
from fast_depends.exceptions import ValidationError as FastDependsValidationError
from fast_depends.library.serializer import Serializer
from fast_depends.pydantic import PydanticSerializer
from pydantic import AliasChoices, AliasPath, BaseModel, ValidationError

from .utils import CONTEXT_OPTION_NAME

if TYPE_CHECKING:
    from .context import ConversationContext
    from .mcp.tools import MCPExecutionContext


class NestedInputError(FastDependsValidationError):
    """Validation of a nested tool's own arguments, before its body runs."""


class InvocationArgumentsError(ValueError):
    """The caller supplied arguments that cannot be passed to FastDepends."""


def copy_call_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(arguments, Mapping):
        snapshot = dict(arguments)
        if all(isinstance(name, str) for name in snapshot):
            return snapshot
    raise InvocationArgumentsError("Invocation arguments must be a mapping with string keys")


def prepare_call(
    model: CallModel,
    arguments: Mapping[str, Any],
    *,
    provider: Provider | None = None,
    resolved_names: Collection[str] = (),
    wrap_input_errors: bool = False,
) -> CallModel:
    """Validate input bindings and snapshot the same dependency edges for execution.

    FastDepends shares keyword bindings with nested dependencies. Keep both
    declared and solver-generated input names distinct from DI across that graph.
    """
    controls = {CONTEXT_OPTION_NAME, "stack", "cache_dependencies", "nested", "dependency_provider"}
    resolved = set(resolved_names)
    _reject(resolved & controls, "MCP Resolve parameters use framework names")
    _reject(
        arguments.keys() & (controls | resolved),
        "Invocation arguments use reserved parameter names",
        InvocationArgumentsError,
    )

    # FastDepends merges the per-call provider at the root only. Each child then
    # uses its own provider. Keep those exact edges even if a resolver awaits.
    active = model.dependency_provider if provider is None else model.dependency_provider.merge(provider)
    root = copy(model)
    pending = [(model, root, active)]
    bound: dict[CallModel, CallModel] = {}
    injected: set[str] = set()
    synthesized: set[str] = set()
    raw_variadic: set[str] = set()
    while pending:
        source, target, active = pending.pop()
        local_di = source.dependencies.keys() | source.custom_fields.keys()
        local_resolved = resolved if target is root else set()
        protected = local_di | local_resolved
        variadic = {name for name in (source.args_name, source.kwargs_name) if name is not None}
        _reject(local_resolved & variadic, "MCP Resolve cannot bind variadic parameters")
        _check_binding_aliases(source, protected, variadic, local_resolved)
        injected.update(local_di)
        # _solve inserts these bindings before traversing dependencies, even
        # for a keyword-only call with no extra caller inputs.
        synthesized.update(variadic.intersection(source.alias_arguments))
        if protected:
            # Without normalization (e.g. an override with no serializer), a
            # raw variadic binding can expand into the final call after DI.
            raw_variadic.update(variadic.difference(source.alias_arguments))
        variadic_name = source.kwargs_name if protected else None
        wrap = wrap_input_errors and target is root
        if source.serializer is not None and (variadic_name is not None or wrap):
            target.serializer = _GuardArguments(source.serializer, variadic_name, protected, wrap)

        target.dependency_provider = Provider()
        for key in chain(source.dependencies.values(), source.extra_dependencies):
            child = active.get_dependant(key)
            if child not in bound:
                bound[child] = copy(child)
                pending.append((child, bound[child], child.dependency_provider))
            target.dependency_provider.dependencies[key] = bound[child]

    _reject(injected & (resolved | {CONTEXT_OPTION_NAME}), "Framework bindings conflict with dependency injection")
    _reject(
        synthesized & (injected | resolved), "Variadic parameters conflict with dependency injection or MCP Resolve"
    )
    _reject(resolved & raw_variadic, "MCP Resolve parameters conflict with variadic expansion")
    _reject(
        arguments.keys() & (injected | raw_variadic),
        "Invocation arguments use reserved parameter names",
        InvocationArgumentsError,
    )
    return root


def _reject(names: set[str], message: str, error: type[ValueError] = ValueError) -> None:
    if names:
        raise error(f"{message}: {', '.join(sorted(names))}")


def _check_binding_aliases(model: CallModel, protected: set[str], variadic: set[str], resolved: set[str]) -> None:
    if model.serializer is None:
        return
    serializer_model = getattr(model.serializer, "model", None)
    if (
        type(model.serializer_cls) is not PydanticSerializer
        or not isinstance(serializer_model, type)
        or not issubclass(serializer_model, BaseModel)
    ):
        _reject(protected, "Invocation serializer cannot verify framework bindings")
        return
    bound_names = protected | variadic
    for name, field in serializer_model.model_fields.items():
        alias = field.validation_alias
        if alias is None:
            continue
        for path in alias.choices if isinstance(alias, AliasChoices) else (alias,):
            if path == name or (isinstance(path, AliasPath) and path.path == [name]):
                continue
            if name in bound_names:
                # FastDepends writes these bindings by Python name. An alternate
                # validation path can read a different value after binding.
                raise ValueError(f"Parameter {name!r} cannot use a different validation alias for a framework binding")
            key = path.path[0] if isinstance(path, AliasPath) else path
            if isinstance(key, str) and key in resolved:
                _reject({key}, "Public parameters conflict with MCP Resolve")


class _GuardArguments(Serializer):
    """Distinguish nested input errors and check extra keywords before FastDepends merges them."""

    def __init__(
        self, serializer: Serializer, variadic: str | None, protected: set[str], wrap_input_errors: bool
    ) -> None:
        self.name = serializer.name
        self.options = serializer.options
        self.response_option = serializer.response_option
        self._serializer = serializer
        self._variadic = variadic
        self._protected = protected
        self._wrap_input_errors = wrap_input_errors

    def __call__(self, call_kwargs: dict[str, Any]) -> dict[str, Any]:
        try:
            normalized = self._serializer(call_kwargs)
        except ValidationError as exc:
            if not self._wrap_input_errors:
                raise
            # Mark only the root argument binding. Neither dependency execution
            # nor return validation runs inside this call.
            raise NestedInputError(
                incoming_options={},
                expected=self.options,
                locations=[e["loc"][0] for e in exc.errors(include_input=False) if e["loc"]],
                original_error=exc,
            ) from exc
        if self._variadic is None:
            return normalized
        if self._variadic in normalized:
            extras = normalized[self._variadic]
        elif self._variadic in call_kwargs:
            extras = call_kwargs[self._variadic]
        else:
            # FastDepends falls back to the remaining bindings after popping
            # the explicit keywords, so that fallback cannot replace them.
            return normalized
        # dict.update accepts pairs as well as mappings. Materialize once so we
        # validate the exact mapping the solver will expand, including iterators.
        extra_keywords = dict(extras)
        _reject(
            self._protected.intersection(extra_keywords),
            "Variadic arguments use reserved parameter names",
            InvocationArgumentsError,
        )
        normalized[self._variadic] = extra_keywords
        return normalized

    def get_aliases(self) -> tuple[str, ...]:
        return self._serializer.get_aliases()

    def response(self, value: Any) -> Any:
        return self._serializer.response(value)


async def execute_call(
    model: CallModel,
    arguments: Mapping[str, Any],
    context: "ConversationContext | MCPExecutionContext",
    *,
    resolved: Mapping[str, Any] | None = None,
) -> Any:
    """Execute a prepared model with already-checked caller and resolver bindings."""
    options = dict(arguments)
    if resolved is not None:
        options.update(resolved)
    options[CONTEXT_OPTION_NAME] = context
    async with AsyncExitStack() as stack:
        return await model.asolve(**options, stack=stack, cache_dependencies={})


async def guarded_call(
    model: CallModel,
    arguments: Mapping[str, Any],
    context: "ConversationContext | MCPExecutionContext",
    *,
    provider: Provider | None = None,
    wrap_input_errors: bool = False,
) -> Any:
    snapshot = copy_call_arguments(arguments)
    prepared = prepare_call(model, snapshot, provider=provider, wrap_input_errors=wrap_input_errors)
    return await execute_call(prepared, snapshot, context)
