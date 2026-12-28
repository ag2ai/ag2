# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import threading
from functools import partial
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import torch

from ag2.eval import Feedback, InMemoryTraceSource, Scorer, Task, Trace, TraceRef, evaluate_traces
from ag2.eval.scorers import Attribution
from ag2.events import ModelMessage, ModelResponse, ToolCallEvent, ToolResultEvent
from ag2.extensions.mi4afa import (
    ActivationExtractor,
    ActivationSite,
    Conversation,
    ProbeAttributor,
    Turn,
    probe_failure_attribution,
)

from ._models import build_extractor


@pytest.fixture()
def fitted(tmp_path: Path) -> ProbeAttributor:
    # At the embedding site the last token is the whole signal. Teach the probe that '!' marks the mistake.
    source = build_extractor(tmp_path)
    extractor = ActivationExtractor(source.model, source.tokenizer, sites=[ActivationSite(0, "resid_pre")])
    attributor = ProbeAttributor(extractor, epochs=20)
    train = Conversation("Q", "A", (Turn("A", "plan."), Turn("B", "call()"), Turn("C", "wrong!")), 2, "C")
    validation = Conversation("Q2", "B", (Turn("B", "incorrect!"), Turn("A", "finish.")), 0, "B")
    attributor.fit([train], validation=[validation])
    return attributor


def _trace() -> Trace:
    call = ToolCallEvent("search", arguments="{}")
    return Trace(
        events=[
            ModelResponse(ModelMessage("plan.")),
            ModelResponse(message=None),
            call,
            ToolResultEvent.from_call(call, "wrong price!"),
            ModelResponse(ModelMessage("answer $65.")),
        ],
        exception=None,
        duration_ms=0,
    )


async def _score(scorer: Scorer, trace: Trace, reference_outputs: dict[str, object] | None = None) -> Feedback:
    task = Task(task_id="t", inputs={"input": "How much did I save?"})
    [feedback] = await scorer(
        inputs=task.inputs, outputs={}, reference_outputs=reference_outputs, trace=trace, task=task
    )
    return feedback


def _record_prompt(
    forwards: list[tuple[int, torch.Tensor]],
    module: torch.nn.Module,
    args: tuple[object, ...],
    kwargs: dict[str, torch.Tensor],
) -> None:
    forwards.append((threading.get_ident(), kwargs["input_ids"]))


@pytest.mark.asyncio
class TestProbeScorer:
    @pytest.mark.parametrize(("subagents", "speaker"), [({}, "tool:search"), ({"search": "researcher"}, "researcher")])
    async def test_names_responsible_agent_and_maps_past_skipped_events(
        self, fitted: ProbeAttributor, subagents: dict[str, str], speaker: str
    ) -> None:
        scorer = probe_failure_attribution(fitted, key="blame", agent_name="planner", subagents=subagents)
        conversation = Conversation(
            "How much did I save?",
            "$55",
            (
                Turn("planner", "plan."),
                Turn("planner", "calls search({})"),
                Turn(speaker, "wrong price!"),
                Turn("planner", "answer $65."),
            ),
        )
        logit = float(fitted.score_turns(conversation)[2])
        reason = f"probe at L0.resid_pre scores turn 2 ({speaker}) highest, logit {logit:.3f}"

        feedback = await _score(scorer, _trace(), {"answer": "$55"})

        assert scorer.key == "blame"
        assert feedback == Feedback(key="blame", value=speaker, comment=reason)
        assert (
            feedback.detail
            == Attribution(
                failed=True, error_mode="other", decisive_step=3, responsible_agent=speaker, reasoning=reason
            ).model_dump()
        )

    @pytest.mark.parametrize(
        ("reference_outputs", "field", "expected"),
        [
            (None, None, ""),
            ({"answer": 55}, None, "55"),
            ({"answer": "$55", "unit": "USD"}, "answer", "$55"),
            ({"answer": "$55", "unit": "USD"}, "missing", ""),
            ({"answer": "$55", "unit": "USD"}, None, '{"answer": "$55", "unit": "USD"}'),
        ],
    )
    async def test_decoder_receives_expected_prompt_off_the_event_loop(
        self, fitted: ProbeAttributor, reference_outputs: dict[str, object] | None, field: str | None, expected: str
    ) -> None:
        scorer = probe_failure_attribution(fitted, agent_name="planner", ground_truth_field=field)
        trace = Trace(
            events=[ModelResponse(), ModelResponse(ModelMessage("only turn!"))], exception=None, duration_ms=0
        )
        conversation = Conversation("How much did I save?", expected, (Turn("planner", "only turn!"),))
        encoded = fitted.extractor.encode(conversation)
        forwards: list[tuple[int, torch.Tensor]] = []
        decoder: torch.nn.Module = fitted.extractor.model.get_decoder()
        with decoder.register_forward_pre_hook(partial(_record_prompt, forwards), with_kwargs=True):
            feedback = await _score(scorer, trace, reference_outputs)

        [(thread_id, input_ids)] = forwards
        assert thread_id != threading.get_ident()
        torch.testing.assert_close(input_ids, torch.tensor([encoded.input_ids]))
        attribution = fitted.attribute(conversation)
        assert feedback == Feedback(key="failure_probe", value="planner", comment=attribution.reasoning)
        assert feedback.detail == {**attribution.model_dump(), "decisive_step": 1}

    async def test_non_finite_scores_blame_nobody(self, fitted: ProbeAttributor) -> None:
        fitted.probe.weight[0] = float("nan")
        feedback = await _score(probe_failure_attribution(fitted), _trace())
        assert feedback == Feedback(
            key="failure_probe",
            comment=(
                "scorer raised: ValueError: probe scores contain NaN or infinity; "
                "check the activations and the probe tensors"
            ),
        )
        assert feedback.detail is None

    async def test_no_turns_does_not_require_a_fitted_probe(self, tmp_path: Path) -> None:
        scorer = probe_failure_attribution(ProbeAttributor(build_extractor(tmp_path)))
        feedback = await _score(scorer, Trace(events=[], exception=None, duration_ms=0))
        assert feedback == Feedback(key="failure_probe", comment="trace has no turns to attribute")
        assert feedback.detail is None

    async def test_evaluate_traces_aggregates_blame(self, fitted: ProbeAttributor, tmp_path: Path) -> None:
        source = InMemoryTraceSource([
            (TraceRef("r1", task_id="r1"), _trace()),
            (TraceRef("r2", task_id="r2"), _trace()),
        ])
        result = await evaluate_traces(source, scorers=[probe_failure_attribution(fitted)], store_dir=tmp_path)
        assert result.value_counts("failure_probe") == {"tool:search": 2}
        assert result.aggregates.errors == 0
