# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.compact import CompactStrategy, CompactionSummary, SummarizeCompact, TailWindowCompact
from ag2.events import BaseEvent, ModelMessage, ModelResponse, ToolResultsEvent, Usage, UsageEvent
from ag2.extensions.compaction_verifier import (
    Boundary,
    CompactedContext,
    ContextSize,
    IdentityCompact,
    compact_context,
    make_boundary,
    resumable_cuts,
    select_cuts,
)
from ag2.knowledge import KnowledgeStore
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import TOKEN, action, fetch, login, record, record_trajectory


class DropTrigger:
    async def compact(self, events: list[BaseEvent], context: Context, store: KnowledgeStore | None) -> list[BaseEvent]:
        return events[:-1]


@pytest.mark.parametrize(("every", "min_prefix"), [(0, 1), (1, 0), (-1, 1), (1, -1)])
def test_select_cuts_rejects_non_positive_spacing(every: int, min_prefix: int) -> None:
    with pytest.raises(ValueError, match="every and min_prefix must be at least 1"):
        select_cuts([], every=every, min_prefix=min_prefix)


@pytest.mark.asyncio
class TestCuts:
    @pytest.mark.parametrize("ollama_ids", [False, True])
    async def test_cuts_follow_complete_rounds_and_skip_the_last(self, ollama_ids: bool) -> None:
        events = await record_trajectory(fetches=6, ollama_ids=ollama_ids)
        rounds = [i for i, event in enumerate(events, 1) if isinstance(event, ToolResultsEvent)]

        assert len(rounds) == 7
        assert resumable_cuts(events) == rounds
        assert select_cuts(events, every=2, min_prefix=3) == [rounds[2], rounds[4]]
        for count in (3, 5):
            cut = rounds[count - 1]
            calls = [login("call_0" if ollama_ids else "rec-0")]
            calls.extend(
                fetch(item, "call_0" if ollama_ids else f"rec-{i}") for i, item in enumerate("abcd"[: count - 1], 1)
            )
            prefix = tuple(action(call) for call in calls)
            boundary = make_boundary(events, cut, trajectory=3)

            assert boundary == Boundary(
                trajectory=3,
                cut=cut,
                context=tuple(events[:cut]),
                prefix=prefix,
                history=frozenset(a.signature for a in prefix),
                history_tools=frozenset({"login", "fetch"}),
            )
            assert boundary.context[-1] is events[cut - 1]

    async def test_spacing_counts_executed_actions_not_rounds(self) -> None:
        events = await record(TestConfig(login(), [fetch("a", "a"), fetch("b", "b")], fetch("c", "c"), "done"))
        _, second, _ = resumable_cuts(events)

        assert select_cuts(events, min_prefix=3) == [second]

    async def test_a_run_without_tool_calls_has_no_cut(self) -> None:
        events = await record(TestConfig("nothing to fetch"))

        assert resumable_cuts(events) == []
        assert select_cuts(events, every=1, min_prefix=1) == []

    @pytest.mark.parametrize("cut", [-1, 0, 1, 100])
    async def test_invalid_cut_is_rejected(self, boundary: Boundary, cut: int) -> None:
        with pytest.raises(ValueError, match=f"cut {cut} is not right after a ToolResultsEvent"):
            make_boundary(boundary.context, cut)


def test_context_size_excludes_usage_telemetry() -> None:
    events = [ModelResponse(ModelMessage("abcdefgh")), UsageEvent(Usage(prompt_tokens=100))]

    assert ContextSize.of(events) == ContextSize(events=1, tokens=2)


@pytest.mark.asyncio
class TestCompactContext:
    async def test_tail_window_keeps_only_the_last_complete_round(self) -> None:
        events = await record_trajectory(fetches=6)
        boundary = make_boundary(events, resumable_cuts(events)[5])

        post = await compact_context(TailWindowCompact(target=5), boundary)

        assert post == CompactedContext(events=boundary.context[-5:], usage=())
        assert post.events[-1] is boundary.context[-1]
        assert post.size.events == 5 < boundary.size.events
        assert post.size.tokens < boundary.size.tokens

    @pytest.mark.parametrize("strategy", [IdentityCompact(), TailWindowCompact(target=2)])
    async def test_identity_and_a_window_too_small_for_one_round_keep_history(
        self, boundary: Boundary, strategy: CompactStrategy
    ) -> None:
        assert await compact_context(strategy, boundary) == CompactedContext(boundary.context, ())

    async def test_a_strategy_that_drops_the_trigger_is_rejected(self, boundary: Boundary) -> None:
        with pytest.raises(ValueError, match="same trigger"):
            await compact_context(DropTrigger(), boundary)

    async def test_summarization_spend_is_separate_from_the_compacted_history(self, boundary: Boundary) -> None:
        usage = Usage(prompt_tokens=100, completion_tokens=20)
        response = ModelResponse(ModelMessage("logged in"), usage=usage, provider="local", model="summary")
        config = TrackingConfig(TestConfig(response))

        post = await compact_context(SummarizeCompact(target=5, config=config), boundary)

        (call,) = config.calls
        (prompt,) = call.input_texts
        assert f"Tool: {TOKEN}" in prompt
        assert "value of a" not in prompt
        assert post == CompactedContext(
            (CompactionSummary(summary="logged in", event_count=len(boundary.context) - 5), *boundary.context[-5:]),
            (UsageEvent(usage, kind="compaction"),),
        )
        (spent,) = post.usage
        assert (spent.provider, spent.model) == ("local", "summary")
