# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from a2a.types import Message, Part, Role
from fast_depends.pydantic import PydanticSerializer

from ag2 import AudioInput
from ag2.a2a.extension import CONTEXT_UPDATE_METADATA_KEY
from ag2.a2a.mappers.messages import build_user_message, extract_context_update, parse_message
from ag2.a2a.mappers.parts import struct_to_dict
from ag2.events import TextInput

_SERIALIZER = PydanticSerializer(pydantic_config={"arbitrary_types_allowed": True}, use_fastdepends_errors=False)


class TestExtraMetadata:
    def test_extra_metadata_merged_alongside_context_update(self) -> None:
        msg = build_user_message(
            [TextInput("hi")],
            serializer=_SERIALIZER,
            context_update={"k": "v"},
            extra_metadata={"trace_id": "abc"},
        )

        assert extract_context_update(msg) == {"k": "v"}
        assert struct_to_dict(msg.metadata)["trace_id"] == "abc"

    def test_extra_metadata_alone(self) -> None:
        msg = build_user_message([TextInput("hi")], serializer=_SERIALIZER, extra_metadata={"trace_id": "abc"})

        assert struct_to_dict(msg.metadata) == {"trace_id": "abc"}
        assert extract_context_update(msg) == {}

    def test_ag2_keys_win_on_collision(self) -> None:
        msg = build_user_message(
            [TextInput("hi")],
            serializer=_SERIALIZER,
            context_update={"real": True},
            extra_metadata={CONTEXT_UPDATE_METADATA_KEY: {"fake": True}},
        )

        assert extract_context_update(msg) == {"real": True}

    def test_no_metadata_when_both_empty(self) -> None:
        msg = build_user_message([TextInput("hi")], serializer=_SERIALIZER)

        assert not msg.HasField("metadata")


def test_empty_text_input_round_trips() -> None:
    msg = build_user_message([TextInput("")], serializer=_SERIALIZER)

    [restored] = parse_message(msg).inputs

    assert restored == TextInput("")


def test_audio_url_keeps_its_kind_even_for_an_unknown_mime_type() -> None:
    url = "https://example.test/recording.m4a"
    msg = Message(role=Role.ROLE_USER, parts=[Part(url=url, media_type="audio/mp4")])

    assert parse_message(msg).inputs == [AudioInput(url)]
