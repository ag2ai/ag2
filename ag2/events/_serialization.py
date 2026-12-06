# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Event serialization utilities."""

import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import lru_cache, reduce
from inspect import get_annotations
from operator import or_
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, Union, get_args, get_origin, get_type_hints
from uuid import UUID

from pydantic import BaseModel, TypeAdapter

import ag2

if TYPE_CHECKING:
    from .base import BaseEvent

# Wraps a plain dict whose keys collide with a wire marker, so data supplied by
# users, tools or remote peers is restored as a dict and never read as a type tag.
_DICT_MARKER = "__ag2_dict__"
_RESERVED_KEYS = frozenset({
    "__event__",
    "__enum__",
    "__exception__",
    "__bytes__",
    "__uuid__",
    "__dataclass__",
    "__pydantic__",
    _DICT_MARKER,
})


def _is_event_instance(value: Any) -> bool:
    return hasattr(type(value), "_event_fields_")


def event_record(event: "BaseEvent") -> tuple[str, dict[str, Any]]:
    """Keep the original envelope when writing back a raw record."""
    if isinstance(event, ag2.events.UnknownEvent):
        return event.type_name, event.data
    return _qualified_name(type(event)), event.to_dict()


def _qualified_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def event_to_dict(event: "BaseEvent") -> dict[str, Any]:
    """Serialize an event to a dictionary.

    Uses the event's __dict__ which contains all field values set by
    the EventMeta-generated __init__.
    """
    result: dict[str, Any] = {}
    for key, value in event.__dict__.items():
        if key.startswith("_"):
            continue
        result[key] = serialize_value(value)
    return result


def serialize_value(value: Any) -> Any:
    """Recursively serialize a value for JSON compatibility."""
    if _is_event_instance(value):
        name, data = event_record(value)
        return {**data, "__event__": name}
    if isinstance(value, Enum):
        return {"__enum__": _qualified_name(type(value)), "value": value.value}
    if isinstance(value, Exception):
        return {"__exception__": type(value).__name__, "message": str(value)}
    if isinstance(value, dict):
        serialized = {k: serialize_value(v) for k, v in value.items()}
        if _RESERVED_KEYS.intersection(serialized):
            return {_DICT_MARKER: serialized}
        return serialized
    if isinstance(value, (list, tuple)):
        return [serialize_value(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, UUID):
        return {"__uuid__": str(value)}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__dataclass__": _qualified_name(type(value)),
            "data": {f.name: serialize_value(getattr(value, f.name)) for f in fields(value)},
        }
    if isinstance(value, BaseModel):
        return {
            "__pydantic__": _qualified_name(type(value)),
            "data": serialize_value(value.model_dump(mode="python")),
        }
    # Primitives (str, int, float, bool, None) pass through
    return value


@lru_cache(maxsize=256)
def _field_types(cls: type) -> dict[str, Any]:
    # Resolve Python declarations only, never strings supplied in a record.
    try:
        return get_type_hints(cls, include_extras=True)
    except NameError:
        # A TYPE_CHECKING-only reference need not prevent decoding other fields.
        return {key: hint for base in reversed(cls.__mro__) for key, hint in get_annotations(base).items()}


def _variants(hint: Any) -> tuple[Any, ...]:
    origin = get_origin(hint)
    if origin is Annotated:
        return _variants(get_args(hint)[0])
    if origin in (Union, UnionType):
        return tuple(variant for member in get_args(hint) for variant in _variants(member))
    return (hint,)


def _container_args(hint: Any, *origins: type) -> tuple[Any, ...]:
    return next((get_args(variant) for variant in _variants(hint) if get_origin(variant) in origins), ())


def deserialize_event_fields(
    cls: type,
    payload: dict[str, Any],
    field_decoders: Mapping[str, Callable[[Any], Any]] | None,
) -> dict[str, Any]:
    """Decode declared public fields using their annotations or caller-supplied decoders."""
    known = {key for base in cls.__mro__ for key in getattr(base, "_event_fields_", ())}
    hints = _field_types(cls)
    result: dict[str, Any] = {}
    for key, value in payload.items():
        if key in known and not key.startswith("_"):
            decoder = field_decoders.get(key) if field_decoders is not None else None
            result[key] = decoder(value) if decoder is not None else deserialize_value(value, hints.get(key, Any))
    return result


def read_event_record(type_name: object, data: dict[str, Any]) -> "ag2.events.UnknownEvent":
    """Keep a JSON record untyped when no event schema was supplied by code."""
    if not isinstance(type_name, str) or not type_name:
        raise ValueError("An event record must have a nonempty string type")
    return ag2.events.UnknownEvent(type_name=type_name, data=data)


def _deserialize_nested_event(value: dict[str, Any], hint: Any) -> "BaseEvent":
    tag = value["__event__"]
    data = {key: item for key, item in value.items() if key != "__event__"}
    candidates = tuple(
        cls for cls in _variants(hint) if isinstance(cls, type) and issubclass(cls, ag2.events.BaseEvent)
    )
    for cls in candidates:
        if _qualified_name(cls) == tag:
            return cls.from_dict(data)
    if candidates:
        raise ValueError(f"Event type not declared for this field: {tag!r}")
    return read_event_record(tag, data)


def _declared_models(hint: Any) -> tuple[type[BaseModel], ...]:
    return tuple(cls for cls in _variants(hint) if isinstance(cls, type) and issubclass(cls, BaseModel))


def _deserialize_mapping(value: dict[str, Any], hint: Any = Any) -> dict[str, Any]:
    if len(models := _declared_models(hint)) == 1:
        fields = models[0].model_fields
        return {
            key: deserialize_value(item, fields[key].annotation if key in fields else Any)
            for key, item in value.items()
        }
    args = _container_args(hint, dict, Mapping)
    item_hint = args[1] if args else Any
    return {key: deserialize_value(item, item_hint) for key, item in value.items()}


def _deserialize_dataclass(value: dict[str, Any], hint: Any) -> Any:
    tag = value["__dataclass__"]
    data = value.get("data", {})
    if not isinstance(data, dict):
        raise ValueError("__dataclass__ data must be an object")
    candidates = tuple(cls for cls in _variants(hint) if isinstance(cls, type) and is_dataclass(cls))
    if not candidates:
        return _deserialize_mapping(data)
    for cls in candidates:
        if _qualified_name(cls) == tag:
            hints = _field_types(cls)
            return cls(**{
                f.name: deserialize_value(data[f.name], hints.get(f.name, Any))
                for f in fields(cls)
                if f.init and f.name in data
            })
    raise ValueError(f"Dataclass type not declared for this field: {tag!r}")


def _deserialize_model(value: dict[str, Any], hint: Any) -> Any:
    data = value.get("data", {})
    models = _declared_models(hint)
    if not models:
        return deserialize_value(data)
    for cls in models:
        if _qualified_name(cls) == value["__pydantic__"]:
            return cls.model_validate(deserialize_value(data, cls))
    # An older producer can name a different class. Validate within the declared schema only.
    if len(models) == 1:
        return models[0].model_validate(deserialize_value(data, models[0]))
    return TypeAdapter[BaseModel](reduce(or_, models)).validate_python(deserialize_value(data))


def _deserialize_enum(value: dict[str, Any], hint: Any) -> Any:
    member = value["value"]
    for cls in _variants(hint):
        if isinstance(cls, type) and issubclass(cls, Enum) and _qualified_name(cls) == value["__enum__"]:
            try:
                return cls(member)
            except ValueError:
                break  # A retired member remains readable as its raw value.
    return member


def deserialize_value(value: Any, hint: Any = Any) -> Any:
    """Decode tagged values without resolving Python types from input strings."""
    if isinstance(value, list):
        if args := _container_args(hint, tuple):
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(deserialize_value(item, args[0]) for item in value)
            return tuple(deserialize_value(item, args[i] if i < len(args) else Any) for i, item in enumerate(value))
        args = _container_args(hint, list, Sequence)
        return [deserialize_value(item, args[0] if args else Any) for item in value]
    if not isinstance(value, dict):
        return value
    if _DICT_MARKER in value:
        inner = value[_DICT_MARKER]
        if not isinstance(inner, dict):
            raise ValueError(f"{_DICT_MARKER} must wrap an object")
        return _deserialize_mapping(inner, hint)
    if "__event__" in value:
        return _deserialize_nested_event(value, hint)
    variants = _variants(hint)
    if "__bytes__" in value:
        return base64.b64decode(value["__bytes__"]) if bytes in variants else value
    if "__uuid__" in value:
        if UUID not in variants:
            return value
        raw_uuid = value["__uuid__"]
        if not isinstance(raw_uuid, str):
            raise ValueError("__uuid__ must contain a string")
        return UUID(raw_uuid)
    if "__enum__" in value:
        return _deserialize_enum(value, hint)
    if "__exception__" in value:
        return Exception(value.get("message", "")) if Exception in variants else value
    if "__dataclass__" in value:
        return _deserialize_dataclass(value, hint)
    if "__pydantic__" in value:
        return _deserialize_model(value, hint)
    return _deserialize_mapping(value, hint)
