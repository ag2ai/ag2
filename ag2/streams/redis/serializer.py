# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
from enum import Enum
from typing import Any, cast

from ag2.events import BaseEvent
from ag2.events._serialization import read_event_record, serialize_value


class Serializer(Enum):
    """Serialization format for Redis storage and pub/sub transport."""

    JSON = "json"  # default
    PICKLE = "pickle"
    """Pickle, preserving exact Python types.

    Unpickling runs arbitrary code: anyone who can write to the stream's Redis keys
    or Pub/Sub channel can execute code in every process that reads it. Use it only
    with a Redis you fully trust.
    """


def serialize(obj: Any, fmt: Serializer) -> bytes:
    """Serialize an event to bytes using the specified format."""
    if fmt is Serializer.PICKLE:
        return pickle.dumps(obj)
    return json.dumps(serialize_value(obj)).encode()


def deserialize(data: bytes, fmt: Serializer) -> BaseEvent:
    """Deserialize bytes back to an event using the specified format."""
    if fmt is Serializer.PICKLE:
        return cast("BaseEvent", pickle.loads(data))  # noqa: S301
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError("Redis JSON event must be an object")
    event_type = payload.pop("__event__", None)
    return read_event_record(event_type, payload)
