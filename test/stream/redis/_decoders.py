# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from ag2.compact import CompactionSummary
from ag2.events import BaseEvent, DrainedModelRequest, ModelRequest, ModelResponse, TextInput, UnknownEvent, UsageEvent


def decode_text_parts(parts: list[dict[str, Any]]) -> list[TextInput]:
    return [TextInput.from_dict(part) for part in parts]


def decode_text_turn(record: UnknownEvent) -> BaseEvent | None:
    if record.type_name == "ag2.events.input_events.ModelRequest":
        return ModelRequest.from_dict(record.data, field_decoders={"parts": decode_text_parts})
    if record.type_name == "ag2.events.input_events.DrainedModelRequest":
        return DrainedModelRequest.from_dict(record.data, field_decoders={"parts": decode_text_parts})
    if record.type_name == "ag2.events.types.ModelResponse":
        return ModelResponse.from_dict(record.data)
    if record.type_name == "ag2.events.types.UsageEvent":
        return UsageEvent.from_dict(record.data)
    if record.type_name == "ag2.compact.CompactionSummary":
        return CompactionSummary.from_dict(record.data)
    return None
