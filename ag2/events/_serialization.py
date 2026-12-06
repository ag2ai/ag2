# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Event serialization utilities."""

import base64
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import reduce
from inspect import get_annotations
from operator import or_
from types import SimpleNamespace, UnionType
from typing import TYPE_CHECKING, Annotated, Any, Union, get_args, get_origin, get_type_hints
from uuid import UUID

from pydantic import BaseModel, TypeAdapter

import ag2

if sys.version_info >= (3, 14):
    from annotationlib import Format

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


def _declared_annotations(owner: type) -> dict[str, Any]:
    if sys.version_info >= (3, 14):
        try:
            return get_annotations(owner, format=Format.FORWARDREF)
        except (NameError, AttributeError, TypeError):
            # If a lazy declaration fails, read the expressions without evaluating them.
            return get_annotations(owner, format=Format.STRING)
    return get_annotations(owner)


def _deserialize_field(cls: type, name: str, value: Any) -> Any:
    if not isinstance(value, (list, dict)):
        return value

    for owner in cls.__mro__:
        annotations = _declared_annotations(owner)
        if name not in annotations:
            continue

        # Resolve only the trusted Python declaration for this field, not its wire value.
        annotation_holder = SimpleNamespace(__annotations__={name: annotations[name]})
        module = sys.modules.get(owner.__module__)
        try:
            annotation = get_type_hints(
                annotation_holder, vars(module) if module is not None else {}, dict(vars(owner)), include_extras=True
            )[name]
        except (NameError, AttributeError, TypeError):
            return value
        return deserialize_value(value, annotation)

    return value


def _declared_alternatives(annotation: Any) -> Iterator[Any]:
    origin = get_origin(annotation)
    if origin is Annotated:
        yield from _declared_alternatives(get_args(annotation)[0])
    elif origin in (Union, UnionType):
        for member in get_args(annotation):
            yield from _declared_alternatives(member)
    else:
        yield annotation


def _container_annotation(declared: tuple[Any, ...], origins: tuple[type, ...]) -> Any:
    matches = [annotation for annotation in declared if get_origin(annotation) in origins]
    if len(matches) > 1:
        raise ValueError("Ambiguous container annotation")
    return matches[0] if matches else None


def deserialize_event_fields(
    cls: type,
    payload: dict[str, Any],
    field_decoders: Mapping[str, Callable[[Any], Any]] | None,
) -> dict[str, Any]:
    """Decode declared public fields using their annotations or caller-supplied decoders."""
    known = {key for base in cls.__mro__ for key in getattr(base, "_event_fields_", ())}
    result: dict[str, Any] = {}
    for key, value in payload.items():
        if key not in known or key.startswith("_"):
            continue
        decoder = field_decoders.get(key) if field_decoders is not None else None
        if decoder is not None:
            result[key] = decoder(value)
            continue
        try:
            result[key] = _deserialize_field(cls, key, value)
        except (TypeError, ValueError) as exc:
            exc.add_note(f"While decoding {cls.__name__}.{key}; override with field_decoders[{key!r}]")
            raise
    return result


def read_event_record(type_name: object, data: dict[str, Any]) -> "ag2.events.UnknownEvent":
    """Keep a JSON record untyped when no event schema was supplied by code."""
    if not isinstance(type_name, str) or not type_name:
        raise ValueError("An event record must have a nonempty string type")
    return ag2.events.UnknownEvent(type_name=type_name, data=data)


def _deserialize_nested_event(value: dict[str, Any], declared: tuple[Any, ...]) -> "BaseEvent":
    tag = value["__event__"]
    data = {key: item for key, item in value.items() if key != "__event__"}
    candidates = tuple(cls for cls in declared if isinstance(cls, type) and issubclass(cls, ag2.events.BaseEvent))
    for cls in candidates:
        if _qualified_name(cls) == tag:
            return cls.from_dict(data)
    if candidates:
        raise ValueError(f"Event type not declared for this field: {tag!r}")
    return read_event_record(tag, data)


def _declared_models(declared: tuple[Any, ...]) -> tuple[type[BaseModel], ...]:
    return tuple(cls for cls in declared if isinstance(cls, type) and issubclass(cls, BaseModel))


def _deserialize_mapping(value: dict[str, Any], declared: tuple[Any, ...] = ()) -> dict[str, Any]:
    models = _declared_models(declared)
    if len(models) == 1:
        fields = models[0].model_fields
        return {
            key: deserialize_value(item, fields[key].annotation if key in fields else Any)
            for key, item in value.items()
        }
    mapping = _container_annotation(declared, (dict, Mapping))
    args = get_args(mapping)
    item_annotation = args[1] if args else Any
    return {key: deserialize_value(item, item_annotation) for key, item in value.items()}


def _deserialize_sequence(values: list[Any], declared: tuple[Any, ...]) -> list[Any] | tuple[Any, ...]:
    sequence = _container_annotation(declared, (list, tuple, Sequence))
    args = get_args(sequence)
    if get_origin(sequence) is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(deserialize_value(item, args[0]) for item in values)
        return tuple(deserialize_value(item, args[i] if i < len(args) else Any) for i, item in enumerate(values))
    return [deserialize_value(item, args[0] if args else Any) for item in values]


def _deserialize_dataclass(value: dict[str, Any], declared: tuple[Any, ...]) -> Any:
    tag = value["__dataclass__"]
    data = value.get("data", {})
    if not isinstance(data, dict):
        raise ValueError("__dataclass__ data must be an object")
    candidates = tuple(cls for cls in declared if isinstance(cls, type) and is_dataclass(cls))
    if not candidates:
        return _deserialize_mapping(data)
    for cls in candidates:
        if _qualified_name(cls) == tag:
            return cls(**{
                f.name: _deserialize_field(cls, f.name, data[f.name]) for f in fields(cls) if f.init and f.name in data
            })
    raise ValueError(f"Dataclass type not declared for this field: {tag!r}")


def _deserialize_model(value: dict[str, Any], declared: tuple[Any, ...]) -> Any:
    data = value.get("data", {})
    models = _declared_models(declared)
    if not models:
        return deserialize_value(data)
    for model in models:
        # With one declared model, the label is not needed to select a schema.
        if len(models) == 1 or _qualified_name(model) == value["__pydantic__"]:
            return model.model_validate(deserialize_value(data, model))
    # SDK subclasses can use other labels. Validate against the declared models, not the label.
    return TypeAdapter[BaseModel](reduce(or_, models)).validate_python(deserialize_value(data))


def _deserialize_enum(value: dict[str, Any], declared: tuple[Any, ...]) -> Any:
    member = value["value"]
    for cls in declared:
        if isinstance(cls, type) and issubclass(cls, Enum) and _qualified_name(cls) == value["__enum__"]:
            try:
                return cls(member)
            except ValueError:
                break  # A retired member remains readable as its raw value.
    return member


def deserialize_value(value: Any, annotation: Any = Any) -> Any:
    """Decode tagged values without resolving Python types from input strings."""
    if not isinstance(value, (list, dict)):
        return value

    declared = tuple(_declared_alternatives(annotation))
    if isinstance(value, list):
        return _deserialize_sequence(value, declared)
    if _DICT_MARKER in value:
        inner = value[_DICT_MARKER]
        if not isinstance(inner, dict):
            raise ValueError(f"{_DICT_MARKER} must wrap an object")
        return _deserialize_mapping(inner, declared)
    if "__event__" in value:
        return _deserialize_nested_event(value, declared)
    if "__bytes__" in value:
        return base64.b64decode(value["__bytes__"]) if bytes in declared else value
    if "__uuid__" in value:
        if UUID not in declared:
            return value
        raw_uuid = value["__uuid__"]
        if not isinstance(raw_uuid, str):
            raise ValueError("__uuid__ must contain a string")
        return UUID(raw_uuid)
    if "__enum__" in value:
        return _deserialize_enum(value, declared)
    if "__exception__" in value:
        return Exception(value.get("message", "")) if Exception in declared else value
    if "__dataclass__" in value:
        return _deserialize_dataclass(value, declared)
    if "__pydantic__" in value:
        return _deserialize_model(value, declared)
    return _deserialize_mapping(value, declared)
