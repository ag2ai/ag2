# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import patch

from ag2.events import (
    ClientToolCallEvent,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
)


class TestClientToolCallEventFromCall:
    """from_call must link back to the original call via parent_id."""

    def test_parent_id_matches_original_id(self) -> None:
        original = ToolCallEvent(name="search", arguments='{"q": "test"}')
        client_call = ClientToolCallEvent.from_call(original)
        assert client_call.id == original.id

    def test_name_and_arguments_preserved(self) -> None:
        original = ToolCallEvent(name="calc", arguments='{"x": 1}')
        client_call = ClientToolCallEvent.from_call(original)
        assert client_call.name == original.name
        assert client_call.arguments == original.arguments


class TestToolErrorEventContent:
    """Traceback must be stored in result.parts[0] via from_call."""

    def test_content_contains_original_error(self) -> None:
        call = ToolCallEvent(name="test_tool")
        try:
            raise ValueError("test error message")
        except Exception as e:
            event = ToolErrorEvent.from_call(call, e)

        [part] = event.result.parts
        assert isinstance(part, TextInput)
        assert "ValueError" in part.content
        assert "test error message" in part.content

    def test_content_does_not_return_none_type(self) -> None:
        call = ToolCallEvent(name="t")
        try:
            raise RuntimeError("something broke")
        except Exception as e:
            event = ToolErrorEvent.from_call(call, e)

        [part] = event.result.parts
        assert isinstance(part, TextInput)
        assert "NoneType" not in part.content


class TestSerializedArgumentsCache:
    """serialized_arguments must cache even when the result is an empty dict."""

    def test_empty_dict_is_cached(self) -> None:
        tc = ToolCallEvent(name="tool", arguments="{}")
        with patch.object(json, "loads", wraps=json.loads) as mock_loads:
            result = tc.serialized_arguments
            _ = tc.serialized_arguments
            assert mock_loads.call_count == 1
            assert result == {}

    def test_non_empty_dict_is_cached(self) -> None:
        tc = ToolCallEvent(name="tool", arguments='{"key": "value"}')
        with patch.object(json, "loads", wraps=json.loads) as mock_loads:
            result = tc.serialized_arguments
            _ = tc.serialized_arguments
            assert mock_loads.call_count == 1
            assert result == {"key": "value"}


class TestSerializedArgumentsEmptyInput:
    """serialized_arguments must handle an empty string without crashing."""

    def test_empty_string_returns_empty_dict(self) -> None:
        tc = ToolCallEvent(name="tool", arguments="")
        assert tc.serialized_arguments == {}

    def test_setter_updates_cache(self) -> None:
        tc = ToolCallEvent(name="tool", arguments='{"a": 1}')

        with patch.object(json, "loads", wraps=json.loads) as mock_loads:
            assert tc.serialized_arguments == {"a": 1}

            tc.serialized_arguments = {"b": 2}
            assert tc.serialized_arguments == {"b": 2}

            assert mock_loads.call_count == 1


class TestReplayArgumentsMalformedJson:
    """replay_arguments must not re-raise on malformed JSON.

    The execution side already turned the bad call into a ToolErrorEvent;
    replaying the raw string keeps the conversation alive instead of
    crashing on every subsequent turn.
    """

    def test_replay_arguments_returns_raw_string(self) -> None:
        tc = ToolCallEvent(name="tool", arguments='{"a": ')
        assert tc.replay_arguments() == '{"a": '

    def test_to_api_returns_raw_string(self) -> None:
        tc = ToolCallEvent(id="c1", name="tool", arguments='{"a": ')
        assert tc.to_api() == {
            "id": "c1",
            "type": "function",
            "function": {"arguments": '{"a": ', "name": "tool"},
        }

    def test_replay_arguments_round_trips_valid_json(self) -> None:
        tc = ToolCallEvent(name="tool", arguments='{"a": 1}')
        assert tc.replay_arguments() == '{"a": 1}'


def test_object_replay_uses_current_arguments_after_an_edit() -> None:
    call = ToolCallEvent(name="tool", arguments='{"a": 1}')
    assert call.serialized_arguments == {"a": 1}

    call.arguments = '{"a": 2}'

    assert call.replay_arguments_dict() == {"a": 2}


def test_string_replay_uses_current_arguments_after_an_edit() -> None:
    call = ToolCallEvent(name="tool", arguments='{"a": 1}')
    assert call.serialized_arguments == {"a": 1}

    call.arguments = '{"a": 2}'

    assert call.replay_arguments() == '{"a": 2}'


def test_string_replay_returns_raw_string_when_edited_to_malformed_json() -> None:
    call = ToolCallEvent(name="tool", arguments='{"a": 1}')
    assert call.serialized_arguments == {"a": 1}

    call.arguments = '{"a": '

    assert call.replay_arguments() == '{"a": '
