# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest
from dirty_equals import IsPartialDict
from openai.types.responses.response_create_params import PromptCacheOptions

from ag2 import Context
from ag2.config import OpenAIResponsesConfig
from ag2.config.openai.events import OpenAIPromptCacheDiagnostics
from ag2.events import Usage
from test.config._helpers import recording

from ._helpers import MockAPI, ask_client, config, response, streaming_config


def _miss_payload(**overrides: str) -> dict[str, object]:
    return {
        "type": "cache_miss",
        "reason": "tools_changed",
        "cache_missed_tokens": 1792,
        "comparison_reusable_tokens": 256,
        **overrides,
    }


def _miss(*, reason: str = "tools_changed", comparison_response_id: str | None = None) -> OpenAIPromptCacheDiagnostics:
    return OpenAIPromptCacheDiagnostics(
        "cache_miss",
        reason=reason,
        cache_missed_tokens=1792,
        comparison_reusable_tokens=256,
        comparison_response_id=comparison_response_id,
    )


@pytest.mark.asyncio
class TestRequestingDiagnostics:
    @pytest.mark.parametrize("enabled", [False, True])
    async def test_comparison_requires_opt_in_and_an_earlier_id(self, context: Context, enabled: bool) -> None:
        api = MockAPI(*(httpx2.Response(200, json=response(response_id=i)) for i in ["resp_1", "", "resp_3", "resp_4"]))
        async with api.client() as http:
            client = OpenAIResponsesConfig(
                model="gpt-5", api_key="test", http_client=http, prompt_cache_diagnostics=enabled
            ).create()
            for _ in range(4):
                await ask_client(client, context)
        # An empty id leaves the previous comparison standing.
        expected = [None, "resp_1", "resp_1", "resp_3"] if enabled else [None] * 4
        for body, previous in zip(api.bodies, expected, strict=True):
            if previous is None:
                assert "prompt_cache_options" not in body
            else:
                assert body == IsPartialDict({"prompt_cache_options": {"comparison_response_id": previous}})

    @pytest.mark.parametrize(
        ("options", "comparison"),
        [
            ({"mode": "implicit", "ttl": "30m"}, "resp_1"),
            ({"comparison_response_id": "resp_chosen"}, "resp_chosen"),
        ],
    )
    async def test_chaining_respects_caller_options_and_reports_unechoed_id(
        self, context: Context, options: PromptCacheOptions, comparison: str
    ) -> None:
        api = MockAPI(
            httpx2.Response(200, json=response()),
            httpx2.Response(200, json=response(response_id="resp_2", prompt_cache_diagnostics=_miss_payload())),
        )
        original = options.copy()
        captured = recording(context.stream)
        async with api.client() as http:
            client = OpenAIResponsesConfig(
                model="gpt-5",
                api_key="test",
                http_client=http,
                prompt_cache_diagnostics=True,
                prompt_cache_options=options,
            ).create()
            await ask_client(client, context)
            await ask_client(client, context)
        assert options == original
        assert api.bodies == [
            IsPartialDict({"prompt_cache_options": original}),
            IsPartialDict({"prompt_cache_options": {**original, "comparison_response_id": comparison}}),
        ]
        assert captured == [_miss(comparison_response_id=comparison)]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, []),
        ({"prompt_cache_diagnostics": {"type": "cache_hit"}}, [OpenAIPromptCacheDiagnostics("cache_hit")]),
        (
            {"prompt_cache_diagnostics": {"type": "comparison_response_not_found"}},
            [OpenAIPromptCacheDiagnostics("comparison_response_not_found")],
        ),
        ({"prompt_cache_diagnostics": {"type": "unavailable"}}, [OpenAIPromptCacheDiagnostics("unavailable")]),
        ({"prompt_cache_diagnostics": _miss_payload()}, [_miss()]),
        (
            {"prompt_cache_diagnostics": _miss_payload(reason="moon_phase_changed")},
            [_miss(reason="moon_phase_changed")],
        ),
        (
            {"prompt_cache_diagnostics": _miss_payload(type="cache_evicted")},
            [OpenAIPromptCacheDiagnostics("cache_evicted")],
        ),
        ({"prompt_cache_diagnostics": {"cache_missed_tokens": 8}}, []),
        (
            {
                "prompt_cache_diagnostics": _miss_payload(),
                "prompt_cache_options": {"mode": "implicit", "ttl": "30m", "comparison_response_id": "resp_0"},
            },
            [_miss(comparison_response_id="resp_0")],
        ),
    ],
    ids=[
        "absent",
        "hit",
        "not-found",
        "unavailable",
        "miss",
        "unknown-reason",
        "unknown-outcome",
        "missing-type",
        "echoed-id",
    ],
)
async def test_diagnostics_are_transient_and_separate_from_measured_usage(
    context: Context, streaming: bool, fields: dict[str, object], expected: list[OpenAIPromptCacheDiagnostics]
) -> None:
    payload = {**response(), **fields}
    model = (
        streaming_config([{"type": "response.completed", "sequence_number": 1, "response": payload}])
        if streaming
        else config(payload)
    )
    captured = recording(context.stream)
    result = await ask_client(model.create(), context)
    assert captured == expected
    assert list(await context.stream.history.get_events()) == []
    assert result.usage == Usage(
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        thinking_tokens=0,
    )
