# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""JSON round trips for framework events and their data."""

import datetime
import json
from typing import Any
from uuid import UUID

import pytest

from ag2 import TaskSpec
from ag2.compact import CompactionSummary
from ag2.events import (
    BaseEvent,
    BinaryInput,
    BinaryResult,
    BinaryType,
    DataInput,
    DocumentInput,
    Input,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TaskCompleted,
    TaskFailed,
    TaskStarted,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    UnknownEvent,
    Usage,
    UsageEvent,
)
from ag2.files import FileProvider, UploadedFile
from ag2.types import SendableMessage


def _json_payload(event: BaseEvent) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(json.dumps(event.to_dict()))
    return payload


def _round_trip_metadata(value: object) -> object:
    message = ModelMessage("test", metadata={"value": value})
    return ModelMessage.from_dict(_json_payload(message)).metadata["value"]


def _decode_request_parts(parts: list[dict[str, Any]]) -> list[Input]:
    inputs: list[Input] = []
    for part in parts:
        match part.get("__event__"):
            case "ag2.events.input_events.TextInput":
                inputs.append(TextInput.from_dict(part))
            case "ag2.events.input_events.BinaryInput":
                inputs.append(BinaryInput.from_dict(part))
            case label:
                raise ValueError(f"Unsupported request input: {label!r}")
    return inputs


def test_model_request_decoder_restores_text_and_attachment() -> None:
    request = ModelRequest([
        TextInput("Read the attachment"),
        DocumentInput(data=b"%PDF-1.7", media_type="application/pdf"),
    ])
    payload = _json_payload(request)

    with pytest.raises(ValueError, match="Event type not declared"):
        ModelRequest.from_dict(payload)

    assert ModelRequest.from_dict(payload, field_decoders={"parts": _decode_request_parts}) == request


def test_model_response_restores_tool_calls_and_generated_file() -> None:
    call = ToolCallEvent(id="abc", name="search", arguments='{"q": "ag2"}')
    response = ModelResponse(
        ModelMessage("I'll search for that."),
        tool_calls=ToolCallsEvent([call]),
        files=[BinaryResult(data=b"%PDF-1.7", metadata={"filename": "report.pdf"})],
    )

    assert ModelResponse.from_dict(_json_payload(response)) == response


def test_model_response_rejects_input_as_its_message() -> None:
    request = ModelRequest([TextInput("User question")])
    [input_record] = _json_payload(request)["parts"]

    with pytest.raises(ValueError, match="Event type not declared"):
        ModelResponse.from_dict({"message": input_record})


def test_compaction_summary_round_trip() -> None:
    event = CompactionSummary(summary="earlier conversation", event_count=4)
    assert CompactionSummary.from_dict(_json_payload(event)) == event


def test_task_spec_round_trip() -> None:
    event = TaskStarted(task_id="1", agent_name="worker", objective="Research", spec=TaskSpec("title"))
    assert TaskStarted.from_dict(_json_payload(event)) == event


@pytest.mark.parametrize("annotation", ["UnavailableResultType", "ag2.UnavailableResultType", 'str | "Result"'])
def test_unresolvable_annotation_leaves_only_its_field_raw(monkeypatch: pytest.MonkeyPatch, annotation: str) -> None:
    event = TaskCompleted(
        task_id="1",
        agent_name="worker",
        objective="Research",
        task_stream=UUID(int=1),
        path=("parent",),
        result=TaskSpec("Follow-up task"),
    )
    payload = _json_payload(event)
    monkeypatch.setitem(TaskCompleted.__annotations__, "result", annotation)

    restored = TaskCompleted.from_dict(payload)

    assert restored.result == payload["result"]
    assert restored.task_stream == event.task_stream
    assert restored.path == ("parent",)


def test_task_spec_rejects_a_different_dataclass() -> None:
    event = TaskCompleted(task_id="1", agent_name="worker", objective="Research", task_stream=UUID(int=1))
    usage_record = _json_payload(event)["usage"]

    with pytest.raises(ValueError, match="Dataclass type not declared"):
        TaskStarted.from_dict({"task_id": "1", "agent_name": "worker", "objective": "Research", "spec": usage_record})


def test_task_completed_restores_stream_id_and_usage() -> None:
    event = TaskCompleted(
        task_id="1",
        agent_name="worker",
        objective="Research",
        task_stream=UUID("12345678-1234-5678-1234-567812345678"),
        usage=Usage(prompt_tokens=5, completion_tokens=2),
    )
    restored = TaskCompleted.from_dict(_json_payload(event))
    assert restored == event


def test_task_failed_restores_error_message() -> None:
    event = TaskFailed(task_id="1", agent_name="worker", objective="Research", error=ValueError("Source unavailable"))
    restored = TaskFailed.from_dict(_json_payload(event))
    assert isinstance(restored.error, Exception)
    assert restored.error.args == ("Source unavailable",)


def test_archived_usage_keeps_the_rollup_breakdown_and_path() -> None:
    model_call = UsageEvent(Usage(prompt_tokens=5, completion_tokens=2), model="worker-model")
    archived = UsageEvent(model_call.usage, kind="subtask", path=("worker", "leaf"), parts=[model_call])

    restored = UsageEvent.from_dict(_json_payload(archived))

    assert restored.parts == [model_call]
    assert restored.path == ("worker", "leaf")


def test_uploaded_file_round_trip() -> None:
    event = UploadedFile("file-1", provider=FileProvider.OPENAI)
    restored = UploadedFile.from_dict(_json_payload(event))
    assert restored == event
    assert restored.provider is FileProvider.OPENAI


def test_uploaded_file_with_retired_provider_remains_readable() -> None:
    restored = UploadedFile.from_dict({
        "file_id": "file-1",
        "provider": {"__enum__": "ag2.files.types.FileProvider", "value": "retired-provider"},
    })
    provider: object = restored.provider
    assert provider == "retired-provider"


def test_binary_input_kind_survives_round_trip() -> None:
    """``BinaryInput.kind`` must come back as the enum, not its string value (#3084)."""
    event = BinaryInput(b"\x89PNG", media_type="image/png", kind=BinaryType.IMAGE)
    restored = BinaryInput.from_dict(_json_payload(event))
    assert restored == event
    assert restored.kind is BinaryType.IMAGE


@pytest.mark.parametrize("value", [None, "hello", 42, 3.14, True, False])
def test_metadata_primitive_round_trip(value: object) -> None:
    assert _round_trip_metadata(value) == value


def test_untyped_marker_values_remain_data() -> None:
    value = {
        "record_id": UUID("12345678-1234-5678-1234-567812345678"),
        "data": [b"\x01", bytearray(b"\x02\x03")],
        "error": ValueError("not available"),
        "provider": FileProvider.OPENAI,
        "attachment": BinaryResult(b"%PDF-1.7"),
    }

    assert _round_trip_metadata(value) == {
        "record_id": {"__uuid__": "12345678-1234-5678-1234-567812345678"},
        "data": [{"__bytes__": "AQ=="}, {"__bytes__": "AgM="}],
        "error": {"__exception__": "ValueError", "message": "not available"},
        "provider": "openai",
        "attachment": {"data": {"__bytes__": "JVBERi0xLjc="}, "metadata": {}},
    }


def test_to_dict_leaves_unsupported_metadata_for_the_callers_json_fallback() -> None:
    when = datetime.datetime(2026, 4, 29)
    message = ModelMessage("test", metadata={"when": when})
    assert message.to_dict()["metadata"] == {"when": when}


def test_event_in_untyped_metadata_stays_a_raw_record() -> None:
    event = TextInput("hello world")
    assert _round_trip_metadata(event) == UnknownEvent(
        type_name="ag2.events.input_events.TextInput", data=event.to_dict()
    )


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
def test_user_dict_marker_round_trip(marker: str) -> None:
    payload: dict[str, SendableMessage] = {marker: "example.Sample", "data": {"__dataclass__": "example.Sample"}}
    event = DataInput(payload)
    assert DataInput.from_dict(_json_payload(event)) == event


@pytest.mark.parametrize("marker", ["__dataclass__", "__pydantic__"])
def test_unknown_value_tag_in_metadata_only_restores_data(marker: str) -> None:
    payload = {"content": "ok", "metadata": {"value": {marker: "example.Sample", "data": {"label": "ok"}}}}
    assert ModelMessage.from_dict(payload).metadata == {"value": {"label": "ok"}}


def test_unknown_event_field_is_ignored() -> None:
    payload = {"content": "ok", "extra": "added by another version"}
    restored = ModelMessage.from_dict(payload)
    assert restored == ModelMessage("ok")
    assert "extra" not in restored.to_dict()
