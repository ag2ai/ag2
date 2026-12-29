# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2.events import (
    BaseEvent,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolNotFoundEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import ToolNotFoundError
from ag2.extensions.compaction_verifier import Action, actions_from_events, call_signature, make_boundary, select_cuts

from ._helpers import action, fetch, login, record_trajectory


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ('{"b": 2, "a": 1}', 'f({"a":1,"b":2})'),
        ('{"a":1,"b":2}', 'f({"a":1,"b":2})'),
        ('{"a": 1}', 'f({"a":1})'),
        ('{"a": "1"}', 'f({"a":"1"})'),
        ('{"nested": {"z": "é", "a": 1}}', 'f({"nested":{"a":1,"z":"é"}})'),
        ("", "f({})"),
        ("{}", "f({})"),
        (' {"a": ', 'f({"a":)'),
    ],
)
def test_call_signature_canonicalizes_json_and_strips_malformed_text(arguments: str, expected: str) -> None:
    assert call_signature("f", arguments) == expected


class TestActionsFromEvents:
    def test_out_of_order_results_are_paired_in_call_order(self) -> None:
        ok = ToolCallEvent("get", arguments='{"k": "x"}', id="1")
        bad = ToolCallEvent("get", arguments='{"k": "y"}', id="2")
        events = [
            ModelResponse(tool_calls=ToolCallsEvent([ok, bad])),
            ToolResultsEvent([
                ToolErrorEvent.from_call(bad, KeyError("y")),
                ToolResultEvent.from_call(ok, "KeyError: not an actual failure"),
            ]),
        ]

        assert actions_from_events(events) == [
            Action("1", "get", '{"k": "x"}', 'get({"k":"x"})', False),
            Action("2", "get", '{"k": "y"}', 'get({"k":"y"})', True, "KeyError"),
        ]

    def test_unknown_tool_is_blocked(self) -> None:
        call = ToolCallEvent("nope", id="1")
        result = ToolNotFoundEvent.from_call(call, ToolNotFoundError("nope"))

        assert actions_from_events([ToolCallsEvent([call]), ToolResultsEvent([result])]) == [
            action(call, "ToolNotFoundError")
        ]

    def test_a_call_without_a_result_is_not_an_action(self) -> None:
        call = ToolCallEvent("get", id="1")

        assert actions_from_events([ModelResponse(tool_calls=ToolCallsEvent([call]))]) == []

    def test_containers_and_individual_events_count_once(self) -> None:
        call = ToolCallEvent("get", id="1", arguments='{"k": "a"}')
        result = ToolResultEvent.from_call(call, "v")
        events = [
            ModelResponse(tool_calls=ToolCallsEvent([call])),
            ToolCallsEvent([call]),
            ToolCallEvent("get", id="1", arguments='{"k":"a"}'),
            result,
            ToolResultsEvent([result]),
        ]

        assert actions_from_events(events) == [action(call)]

    def test_an_identical_call_after_a_result_counts_again(self) -> None:
        call = ToolCallEvent("fetch", arguments='{"i": 1}', id="call_0")
        response = ModelResponse(tool_calls=ToolCallsEvent([call]))
        result = ToolResultsEvent([ToolResultEvent.from_call(call, "ok")])

        assert actions_from_events([response, result, response, result]) == [action(call), action(call)]

    def test_parallel_calls_numbered_per_response(self) -> None:
        events: list[BaseEvent] = []
        expected: list[Action] = []
        for turn in range(2):
            a = ToolCallEvent("get", arguments=f'{{"k": "a{turn}"}}', id="call_0")
            b = ToolCallEvent("get", arguments=f'{{"k": "b{turn}"}}', id="call_1")
            events += [
                ModelResponse(tool_calls=ToolCallsEvent([a, b])),
                ToolResultsEvent([ToolResultEvent.from_call(a, "v"), ToolErrorEvent.from_call(b, KeyError("b"))]),
            ]
            expected.extend([action(a), action(b, "KeyError")])

        assert actions_from_events(events) == expected

    def test_cuts_count_calls_at_their_answering_event(self) -> None:
        a, b = ToolCallEvent("f", id="call_0"), ToolCallEvent("g", id="call_0")
        events = [
            ModelResponse(tool_calls=ToolCallsEvent([a])),
            ToolResultsEvent([ToolResultEvent.from_call(a, "1")]),
            ModelResponse(tool_calls=ToolCallsEvent([b])),
            ToolResultsEvent([ToolResultEvent.from_call(b, "2")]),
        ]

        assert select_cuts(events, every=1, min_prefix=1) == [2]
        assert make_boundary(events, 2).prefix == (action(a),)
        assert make_boundary(events, 4).prefix == (action(a), action(b))

    def test_two_calls_sharing_an_id_in_one_response_cannot_be_paired(self) -> None:
        a, b = ToolCallEvent("f", id="x"), ToolCallEvent("g", id="x")

        with pytest.raises(ValueError, match="ModelResponse at 0 holds several calls with one id"):
            actions_from_events([ModelResponse(tool_calls=ToolCallsEvent([a, b]))])

    def test_an_id_reused_before_its_call_is_answered_cannot_be_paired(self) -> None:
        a, b = ToolCallEvent("f", id="x"), ToolCallEvent("g", id="x")

        with pytest.raises(ValueError, match="call id 'x' at 1 .*still awaiting its result"):
            actions_from_events([ToolCallsEvent([a]), ToolCallsEvent([b])])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ollama_ids", [False, True])
    async def test_reads_real_rounds_in_order_even_if_call_ids_restart(self, ollama_ids: bool) -> None:
        events = await record_trajectory(fetches=6, ollama_ids=ollama_ids)
        ids = ["call_0"] * 7 if ollama_ids else [f"rec-{i}" for i in range(7)]

        assert actions_from_events(events) == [
            action(login(ids[0])),
            *(action(fetch(item, call_id)) for item, call_id in zip("abcdef", ids[1:], strict=True)),
        ]
