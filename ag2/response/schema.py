# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import warnings
from dataclasses import is_dataclass
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, Union, get_args, get_origin, overload

from fast_depends import Provider
from pydantic import BaseModel, ConfigDict, Field, RootModel, TypeAdapter, create_model
from typing_extensions import TypeVar as TypeVar313

from ag2.annotations import Context
from ag2.types import ClassInfo

from .proto import ResponseProto

if TYPE_CHECKING:
    # Runtime typing_extensions may predate TypeForm (4.13); only the checker needs it.
    from typing_extensions import TypeForm

T = TypeVar313("T", default=str)


class ResponseSchema(ResponseProto[T]):
    @overload
    def __init__(
        self,
        types: "TypeForm[T]",
        /,
        name: str | None = None,
        description: str | None = None,
        embed: bool = True,
    ) -> None: ...

    @overload
    def __init__(
        self: "ResponseSchema[Any]",
        types: ClassInfo,
        /,
        name: str | None = None,
        description: str | None = None,
        embed: bool = True,
    ) -> None: ...

    def __init__(
        self,
        types: "TypeForm[Any] | ClassInfo",
        /,
        name: str | None = None,
        description: str | None = None,
        embed: bool = True,
    ) -> None:
        self.types = types
        self._adapter, self._embedded_type = make_adapter(types, embed=embed)
        schema = self._adapter.json_schema() if self._adapter else None

        if not name:
            name = schema_title if (schema_title := (schema or {}).pop("title", None)) else "ResponseSchema"
        self.name = name
        self.explicit_description = description or None  # the caller's, not a docstring fallback

        if not description:
            if schema_description := (schema or {}).pop("description", None):
                self.description = schema_description
            elif (docstring := getattr(strip_annotated(types), "__doc__", None)) and "PEP" not in docstring:
                self.description = docstring
            else:
                self.description = None
        else:
            self.description = description

        self.json_schema = schema
        self.system_prompt = None

    @overload
    @classmethod
    def ensure_schema(
        cls,
        obj: "None",
    ) -> "None": ...

    @overload
    @classmethod
    def ensure_schema(
        cls,
        obj: "ResponseProto[T]",
    ) -> "ResponseProto[T]": ...

    @overload
    @classmethod
    def ensure_schema(
        cls,
        obj: "TypeForm[T]",
    ) -> "ResponseSchema[T]": ...

    @overload
    @classmethod
    def ensure_schema(
        cls,
        obj: ClassInfo,
    ) -> "ResponseSchema[Any]": ...

    @classmethod
    def ensure_schema(
        cls,
        obj: "ResponseProto[T] | TypeForm[Any] | ClassInfo | None",
    ) -> "ResponseProto[T] | None":
        if obj is None:
            return None
        if isinstance(obj, ResponseProto):
            return obj
        return ResponseSchema[T](obj)

    @classmethod
    def from_schema(
        cls,
        schema: dict[str, Any],
        /,
        name: str,
        description: str | None = None,
    ) -> "RawSchema":
        return RawSchema(schema, name=name, description=description)

    async def validate(
        self,
        response: str,
        context: "Context",
        provider: "Provider | None" = None,
    ) -> T:
        # The constructor's overloads tie `T` to `types`; only the runtime type object knows it.
        result: T = self._decode(response)
        return result

    @property
    def embedded(self) -> bool:
        """Whether the value is wrapped as ``{"data": ...}`` because the type is not an object."""
        return self._embedded_type

    def _decode(self, response: str) -> Any:
        if self._adapter is None:
            return response
        result = self._adapter.validate_json(response)
        if self._embedded_type:
            return result.data
        return result


class RawSchema(ResponseProto[str]):
    def __init__(
        self,
        schema: dict[str, Any],
        /,
        name: str,
        description: str | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.json_schema = schema
        self.system_prompt = None

    async def validate(
        self,
        response: str,
        context: "Context",
        provider: "Provider | None" = None,
    ) -> str:
        warnings.warn(
            "RawSchema can't validate model response. "
            "It always return string as is. "
            "Please, validate content manually.",
            category=RuntimeWarning,
            stacklevel=2,
        )
        return response


def make_adapter(types: "TypeForm[Any] | ClassInfo", *, embed: bool = True) -> tuple[TypeAdapter[Any] | None, bool]:
    # Classify by the bare type, but build the adapter from the full annotated one so metadata is kept.
    bare = strip_annotated(types)
    origin = get_origin(bare)
    embedded_type = True

    # Only a bare ``str`` is plain text; ``Annotated[str, Field(...)]`` keeps its adapter so the metadata validates.
    if types is str:
        return None, True

    final_type: Any
    root_schema: dict[str, Any] | None = None
    if isinstance(bare, list | tuple):
        # Process `[T1, T2]` and `(T1, T2)`
        final_type = Union[tuple(bare)]  # noqa: UP007

    elif origin and origin in (Union, UnionType):
        # Process `typing.Union[T1, T2]` and `T1 | T2`
        final_type = types

    elif _is_safe_subclass(bare, RootModel):
        # RootModel serializes its root, which is not necessarily an object.
        final_type = types
        root_schema = TypeAdapter(final_type).json_schema()
        root = root_schema
        seen_refs: set[str] = set()
        while (ref := root.get("$ref")) and ref.startswith("#/$defs/") and ref not in seen_refs:
            seen_refs.add(ref)
            root = root_schema["$defs"][ref.removeprefix("#/$defs/")]
        embedded_type = root.get("type") != "object"

    elif any((
        is_dataclass(bare),
        origin and _is_safe_subclass(origin, dict),
        _is_safe_subclass(bare, BaseModel),
        _is_safe_subclass(bare, dict),
    )):
        embedded_type = False
        final_type = types

    else:
        # Process primitive types
        final_type = types

    if not embed:
        embedded_type = False

    if embedded_type:
        config = ConfigDict(title="ResponseSchema")
        if root_schema is not None:
            config["title"] = root_schema.get("title", "ResponseSchema")
            if "description" in root_schema:
                config["json_schema_extra"] = {"description": root_schema["description"]}
        final_type = create_model(
            "_EmbeddedSchema",
            __config__=config,
            data=(final_type, Field(description='Response with a one-field JSON `"{"data":...}"`')),
        )

    return TypeAdapter(final_type), embedded_type


def strip_annotated(types: "TypeForm[Any] | ClassInfo") -> "TypeForm[Any] | ClassInfo":
    """The type under any ``Annotated`` wrappers."""
    while get_origin(types) is Annotated:
        types = get_args(types)[0]
    return types


def _is_safe_subclass(obj: object, base: type | tuple[type, ...]) -> bool:
    """``issubclass`` for a class; for a typing form (``list[int]``, ``Literal[...]``) the type of the form."""
    if isinstance(obj, type):
        return issubclass(obj, base)
    return isinstance(obj, base)
