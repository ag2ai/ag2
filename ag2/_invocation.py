# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Collection, Mapping
from contextlib import AsyncExitStack
from copy import copy
from itertools import chain
from typing import Any

from fast_depends import Provider
from fast_depends.core import CallModel
from pydantic import BaseModel

from .utils import CONTEXT_OPTION_NAME


def _prepare_invocation(
    model: CallModel,
    argument_names: Collection[str],
    *,
    provider: Provider | None = None,
    resolved_names: Collection[str] = (),
) -> CallModel:
    """Check input names and bind the same dependency graph for execution.

    FastDepends shares kwargs with dependencies by name. A name owned by DI
    anywhere in the active graph is therefore reserved, even if it is also an
    ordinary parameter in another scope. Rename one of the parameters to use
    both. Other inputs (including dependency-only inputs and extras) pass through.
    """
    supplied = set(argument_names)
    resolved = set(resolved_names)
    controls = {CONTEXT_OPTION_NAME, "stack", "cache_dependencies", "nested", "dependency_provider"}
    _reject_reserved(supplied & (controls | resolved))
    _reject_reserved(resolved & controls)
    provided = supplied | resolved

    # FastDepends merges the per-call provider at the root only. Below that,
    # each dependency looks up its own children in its own provider. Bind those
    # exact edges so registry changes during awaits cannot change the checked graph.
    active = model.dependency_provider if provider is None else model.dependency_provider.merge(provider)
    root = copy(model)
    pending = [(model, root, active)]
    bound: dict[CallModel, CallModel] = {}
    while pending:
        source, target, active = pending.pop()
        injected = source.dependencies.keys() | source.custom_fields.keys()
        _reject_reserved(provided & injected)
        _check_injected_aliases(source, injected | resolved if target is root else injected)

        target.dependency_provider = Provider()
        for key in chain(source.dependencies.values(), source.extra_dependencies):
            child = active.get_dependant(key)
            if child not in bound:
                bound[child] = copy(child)
                pending.append((child, bound[child], child.dependency_provider))
            target.dependency_provider.dependencies[key] = bound[child]
    return root


def _reject_reserved(names: set[str]) -> None:
    if names:
        raise ValueError(f"Invocation arguments use reserved parameter names: {', '.join(sorted(names))}")


def _check_injected_aliases(model: CallModel, injected: set[str]) -> None:
    # AG2 binds by Python name, but Pydantic can read from validation aliases
    # after DI. Don't allow an injected field to read from a different input key.
    serializer_model = getattr(model.serializer, "model", None)
    if not isinstance(serializer_model, type) or not issubclass(serializer_model, BaseModel):
        return
    for name in sorted(injected):
        field = serializer_model.model_fields.get(name)
        if field is not None and field.validation_alias not in (None, name):
            raise ValueError(f"Injected parameter {name!r} cannot use a different validation alias")


class _Invocation:
    """An invocation with caller inputs separated from framework-provided values."""

    def __init__(
        self,
        model: CallModel,
        arguments: Mapping[str, Any],
        *,
        provider: Provider | None = None,
        resolved_names: Collection[str] = (),
    ) -> None:
        if not isinstance(arguments, Mapping):
            raise TypeError("Invocation arguments must be a mapping")
        self._arguments = dict(arguments)
        self._resolved_names = frozenset(resolved_names)
        self._model = _prepare_invocation(
            model, self._arguments, provider=provider, resolved_names=self._resolved_names
        )

    @property
    def arguments(self) -> Mapping[str, Any]:
        return self._arguments.copy()

    async def run(self, context: object, *, resolved: Mapping[str, Any] | None = None) -> Any:
        resolved_arguments = {} if resolved is None else dict(resolved)
        if resolved_arguments.keys() != self._resolved_names:
            raise ValueError("Resolver outputs do not match the declared resolved parameters")
        options = self._arguments | resolved_arguments | {CONTEXT_OPTION_NAME: context}
        async with AsyncExitStack() as stack:
            return await self._model.asolve(**options, stack=stack, cache_dependencies={})
