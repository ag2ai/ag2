# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared event-serialization layer."""

import datetime
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel

from ag2 import TaskSpec
from ag2.compact import CompactionSummary
from ag2.events import (
    BaseEvent,
    BinaryInput,
    BinaryType,
    DataInput,
    ModelMessage,
    ModelRequest,
    TaskStarted,
    ToolCallEvent,
)
from ag2.files import FileProvider, UploadedFile


class _Outer:
    """Container for a nested custom event class."""

    class NestedEvent(BaseEvent):
        value: str


def _round_trip(value: object) -> object:
    message = ModelMessage("test", metadata={"value": value})
    payload = json.loads(json.dumps(message.to_dict()))
    return ModelMessage.from_dict(payload).metadata["value"]


class TestPrimitives:
    @pytest.mark.parametrize("value", [None, "hello", 42, 3.14, True, False])
    def test_primitive_round_trip(self, value: object) -> None:
        assert _round_trip(value) == value


class TestBytes:
    def test_bytes_round_trip(self) -> None:
        raw = b"\x12\x34\x00\x99\xff\xab"
        result = _round_trip(raw)
        assert result == raw
        assert isinstance(result, bytes)

    def test_bytearray_round_trip(self) -> None:
        raw = bytearray(b"\x01\x02\x03")
        # bytearray serializes as bytes — round-trip yields bytes (acceptable)
        result = _round_trip(raw)
        assert result == bytes(raw)

    def test_bytes_inside_dict(self) -> None:
        payload = {"signature": b"\x12\x34", "name": "weather"}
        assert _round_trip(payload) == payload

    def test_bytes_inside_list(self) -> None:
        payload = [b"\x01", b"\x02"]
        assert _round_trip(payload) == payload


class TestUUID:
    def test_uuid_round_trip(self) -> None:
        u = uuid4()
        result = _round_trip(u)
        assert result == u
        assert isinstance(result, UUID)


class _SamplePriority(Enum):
    LOW = 1
    HIGH = 2


class _Prioritized(BaseEvent):
    priorities: dict[str, _SamplePriority]


class TestEnum:
    def test_plain_enum_inside_typed_dict_preserves_identity(self) -> None:
        event = _Prioritized(priorities={"next": _SamplePriority.HIGH})
        restored = _Prioritized.from_dict(json.loads(json.dumps(event.to_dict())))
        assert restored.priorities["next"] is _SamplePriority.HIGH

    def test_untyped_enum_preserves_raw_value(self) -> None:
        assert _round_trip(_SamplePriority.HIGH) == 2

    def test_removed_member_of_declared_enum_preserves_raw_value(self) -> None:
        name = f"{_SamplePriority.__module__}.{_SamplePriority.__qualname__}"
        event = _Prioritized.from_dict({"priorities": {"old": {"__enum__": name, "value": 0}}})
        assert event.priorities == {"old": 0}


@dataclass
class _SamplePoint:
    x: int
    y: int
    label: str = "origin"


class _PointEvent(BaseEvent):
    point: _SamplePoint


class TestDataclass:
    def test_dataclass_round_trip_in_declared_field(self) -> None:
        event = _PointEvent(point=_SamplePoint(1, 2, "p"))
        assert _PointEvent.from_dict(json.loads(json.dumps(event.to_dict()))) == event

    def test_dataclass_tag_cannot_override_declared_type(self) -> None:
        with pytest.raises(ValueError, match="not declared"):
            _PointEvent.from_dict({"point": {"__dataclass__": "example.OtherPoint", "data": {"x": 1, "y": 2}}})

    def test_untyped_dataclass_remains_readable_as_data(self) -> None:
        event = DataInput(_SamplePoint(1, 2))
        assert _round_trip(event) == DataInput({"x": 1, "y": 2, "label": "origin"})

    def test_task_spec_round_trip(self) -> None:
        event = TaskStarted(task_id="1", agent_name="test", objective="test", spec=TaskSpec("title"))
        assert _round_trip(event) == event


class _SamplePydanticModel(BaseModel):
    name: str
    count: int
    payload: bytes | None = None


class _ModelEvent(BaseEvent):
    model: _SamplePydanticModel


class TestPydantic:
    def test_pydantic_round_trip_in_declared_field(self) -> None:
        event = _ModelEvent(model=_SamplePydanticModel(name="img", count=1, payload=b"\xff\xd8\xff"))
        assert _ModelEvent.from_dict(json.loads(json.dumps(event.to_dict()))) == event

    def test_legacy_sdk_subclass_uses_the_declared_model(self) -> None:
        event = _ModelEvent.from_dict({
            "model": {"__pydantic__": "example.LegacySubclass", "data": {"name": "old", "count": 1}},
        })
        assert event.model == _SamplePydanticModel(name="old", count=1)


def test_unknown_type_inside_dict_passes_through() -> None:
    """``to_dict`` leaves unsupported values for the caller's JSON fallback."""
    when = datetime.datetime(2026, 4, 29)
    message = ModelMessage("test", metadata={"when": when})
    assert message.to_dict()["metadata"] == {"when": when}


class TestEventRoundTrip:
    def test_simple_event(self) -> None:
        event = ModelMessage("hello world")
        assert _round_trip(event) == event

    def test_tool_call_event(self) -> None:
        event = ToolCallEvent(id="abc", name="search", arguments='{"q": "ag2"}')
        assert _round_trip(event) == event

    def test_compaction_summary_round_trip(self) -> None:
        event = CompactionSummary(summary="earlier conversation", event_count=4)
        assert _round_trip(event) == event

    def test_uploaded_file_round_trip(self) -> None:
        event = UploadedFile("file-1", provider=FileProvider.OPENAI)
        restored = _round_trip(event)
        assert isinstance(restored, UploadedFile)
        assert restored == event
        assert restored.provider is FileProvider.OPENAI

    def test_unmarked_event_requires_a_direct_call(self) -> None:
        event = _Outer.NestedEvent(value="custom")
        with pytest.raises(ValueError, match="event type"):
            _round_trip(event)
        assert _Outer.NestedEvent.from_dict(json.loads(json.dumps(event.to_dict()))) == event

    def test_binary_input_kind_survives_round_trip(self) -> None:
        """``BinaryInput.kind`` must come back as the enum, not its string value (#3084)."""
        event = ModelRequest([BinaryInput(b"\x89PNG", media_type="image/png", kind=BinaryType.IMAGE)])
        result = _round_trip(event)
        assert isinstance(result, ModelRequest)
        part = result.parts[0]
        assert isinstance(part, BinaryInput)
        assert part.kind is BinaryType.IMAGE
        assert part.data == b"\x89PNG"


class TestUntrustedMarkers:
    @pytest.mark.parametrize(
        "marker",
        [
            "__event__",
            "__enum__",
            "__bytes__",
            "__uuid__",
            "__dataclass__",
            "__pydantic__",
            "__exception__",
            "__ag2_dict__",
        ],
    )
    def test_user_dict_marker_round_trip(self, marker: str) -> None:
        payload: dict[str, Any] = {marker: "example.Sample", "data": {"__dataclass__": "example.Sample"}}
        request = ModelRequest([DataInput(payload)])
        restored = ModelRequest.from_dict(json.loads(json.dumps(request.to_dict())))
        part = restored.parts[0]
        assert isinstance(part, DataInput)
        assert part.data == payload

    @pytest.mark.parametrize("marker", ["__dataclass__", "__pydantic__"])
    def test_unknown_value_tag_in_metadata_only_restores_data(self, marker: str) -> None:
        payload = {"content": "ok", "metadata": {"value": {marker: "example.Sample", "data": {"label": "ok"}}}}
        assert ModelMessage.from_dict(payload).metadata == {"value": {"label": "ok"}}

    def test_from_dict_rejects_unregistered_event_tag(self) -> None:
        payload = {"content": "ok", "metadata": {"value": {"__event__": "example.Sample"}}}
        with pytest.raises(ValueError, match="example.Sample"):
            ModelMessage.from_dict(payload)

    def test_unknown_event_field_is_not_deserialized(self) -> None:
        payload = {"content": "ok", "untrusted": {"__dataclass__": "example_unregistered.Sample"}}
        assert ModelMessage.from_dict(payload).content == "ok"
