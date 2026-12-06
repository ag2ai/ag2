# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared event-serialization layer."""

import datetime
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any
from uuid import UUID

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
    ModelResponse,
    TaskStarted,
    ToolCallEvent,
    ToolCallsEvent,
    UnknownEvent,
)
from ag2.files import FileProvider, UploadedFile
from ag2.types import SendableMessage


class _Outer:
    """Container for a nested custom event class."""

    class NestedEvent(BaseEvent):
        value: str


class _EventContainer(BaseEvent):
    event: BaseEvent


def _decode_nested_event(data: dict[str, Any]) -> _Outer.NestedEvent:
    if data.get("__event__") != f"{__name__}._Outer.NestedEvent":
        raise ValueError("Expected the application event label")
    return _Outer.NestedEvent.from_dict(data)


class _RecordEvent(BaseEvent):
    record_id: UUID
    data: list[bytes]
    error: Exception


def _json_payload(event: BaseEvent) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(json.dumps(event.to_dict()))
    return payload


def _round_trip_metadata(value: object) -> object:
    message = ModelMessage("test", metadata={"value": value})
    return ModelMessage.from_dict(_json_payload(message)).metadata["value"]


class TestPrimitiveValues:
    @pytest.mark.parametrize("value", [None, "hello", 42, 3.14, True, False])
    def test_primitive_round_trip(self, value: object) -> None:
        assert _round_trip_metadata(value) == value

    def test_marker_values_round_trip_in_declared_fields(self) -> None:
        event = _RecordEvent(
            record_id=UUID("12345678-1234-5678-1234-567812345678"),
            data=[b"\x01\x02\x03"],
            error=Exception("not available"),
        )

        restored = _RecordEvent.from_dict(_json_payload(event))

        assert restored.record_id == event.record_id
        assert restored.data == event.data
        assert isinstance(restored.error, Exception)
        assert restored.error.args == event.error.args

    def test_untyped_marker_values_remain_dicts(self) -> None:
        record_id = "12345678-1234-5678-1234-567812345678"
        value = {
            "record_id": UUID(record_id),
            "data": [b"\x01", bytearray(b"\x02\x03")],
            "error": ValueError("not available"),
        }

        assert _round_trip_metadata(value) == {
            "record_id": {"__uuid__": record_id},
            "data": [{"__bytes__": "AQ=="}, {"__bytes__": "AgM="}],
            "error": {"__exception__": "ValueError", "message": "not available"},
        }


class _SamplePriority(Enum):
    LOW = 1
    HIGH = 2


class _Prioritized(BaseEvent):
    priorities: dict[str, _SamplePriority]


class TestEnum:
    def test_plain_enum_inside_typed_dict_preserves_identity(self) -> None:
        event = _Prioritized(priorities={"next": _SamplePriority.HIGH})
        restored = _Prioritized.from_dict(_json_payload(event))
        assert restored.priorities["next"] is _SamplePriority.HIGH

    def test_untyped_enum_preserves_raw_value(self) -> None:
        assert _round_trip_metadata(_SamplePriority.HIGH) == 2

    def test_removed_member_of_declared_enum_preserves_raw_value(self) -> None:
        name = f"{_SamplePriority.__module__}.{_SamplePriority.__qualname__}"
        event = _Prioritized.from_dict({"priorities": {"old": {"__enum__": name, "value": 0}}})
        priorities: object = event.priorities
        assert priorities == {"old": 0}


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
        assert _PointEvent.from_dict(_json_payload(event)) == event

    def test_dataclass_tag_cannot_override_declared_type(self) -> None:
        with pytest.raises(ValueError, match="not declared"):
            _PointEvent.from_dict({"point": {"__dataclass__": "example.OtherPoint", "data": {"x": 1, "y": 2}}})

    def test_untyped_dataclass_remains_readable_as_data(self) -> None:
        assert _round_trip_metadata(_SamplePoint(1, 2)) == {"x": 1, "y": 2, "label": "origin"}

    def test_task_spec_round_trip(self) -> None:
        event = TaskStarted(task_id="1", agent_name="test", objective="test", spec=TaskSpec("title"))
        assert TaskStarted.from_dict(_json_payload(event)) == event


class _SamplePydanticModel(BaseModel):
    name: str
    count: int
    payload: bytes | None = None


class _ModelEvent(BaseEvent):
    model: _SamplePydanticModel


class TestPydantic:
    def test_pydantic_round_trip_in_declared_field(self) -> None:
        event = _ModelEvent(model=_SamplePydanticModel(name="img", count=1, payload=b"\xff\xd8\xff"))
        assert _ModelEvent.from_dict(_json_payload(event)) == event

    def test_untyped_pydantic_model_remains_readable_as_data(self) -> None:
        model = _SamplePydanticModel(name="img", count=1)
        assert _round_trip_metadata(model) == {"name": "img", "count": 1, "payload": None}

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
    def test_declared_nested_events_round_trip(self) -> None:
        call = ToolCallEvent(id="abc", name="search", arguments='{"q": "ag2"}')
        event = ModelResponse(ModelMessage("I'll search for that."), tool_calls=ToolCallsEvent([call]))

        assert ModelResponse.from_dict(_json_payload(event)) == event

    def test_compaction_summary_round_trip(self) -> None:
        event = CompactionSummary(summary="earlier conversation", event_count=4)
        assert CompactionSummary.from_dict(_json_payload(event)) == event

    def test_uploaded_file_round_trip(self) -> None:
        event = UploadedFile("file-1", provider=FileProvider.OPENAI)
        restored = UploadedFile.from_dict(_json_payload(event))
        assert restored == event
        assert restored.provider is FileProvider.OPENAI

    def test_custom_event_round_trips_when_called_directly(self) -> None:
        event = _Outer.NestedEvent(value="custom")
        assert _Outer.NestedEvent.from_dict(_json_payload(event)) == event

    @pytest.mark.parametrize(
        ("event_class", "fields"),
        [(ModelMessage, {"content": "hello world"}), (_Outer.NestedEvent, {"value": "custom"})],
    )
    def test_untyped_events_preserve_raw_records(self, event_class: type[BaseEvent], fields: dict[str, Any]) -> None:
        event = event_class(**fields)
        assert _round_trip_metadata(event) == UnknownEvent(
            type_name=f"{event_class.__module__}.{event_class.__qualname__}", data=event.to_dict()
        )

    def test_field_decoder_receives_raw_value_and_selects_subclass(self) -> None:
        event = _EventContainer(event=_Outer.NestedEvent(value="custom"))
        payload = _json_payload(event)

        restored = _EventContainer.from_dict(payload, field_decoders={"event": _decode_nested_event})

        assert restored == event

    def test_binary_input_kind_survives_round_trip(self) -> None:
        """``BinaryInput.kind`` must come back as the enum, not its string value (#3084)."""
        event = BinaryInput(b"\x89PNG", media_type="image/png", kind=BinaryType.IMAGE)
        restored = BinaryInput.from_dict(_json_payload(event))
        assert restored == event
        assert restored.kind is BinaryType.IMAGE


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
        payload: dict[str, SendableMessage] = {marker: "example.Sample", "data": {"__dataclass__": "example.Sample"}}
        event = DataInput(payload)
        assert DataInput.from_dict(_json_payload(event)) == event

    @pytest.mark.parametrize("marker", ["__dataclass__", "__pydantic__"])
    def test_unknown_value_tag_in_metadata_only_restores_data(self, marker: str) -> None:
        payload = {"content": "ok", "metadata": {"value": {marker: "example.Sample", "data": {"label": "ok"}}}}
        assert ModelMessage.from_dict(payload).metadata == {"value": {"label": "ok"}}

    def test_unknown_event_field_is_ignored(self) -> None:
        payload = {"content": "ok", "extra": "added by another version"}
        restored = ModelMessage.from_dict(payload)
        assert restored == ModelMessage("ok")
        assert "extra" not in restored.to_dict()
