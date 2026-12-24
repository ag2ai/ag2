# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch

from ag2.eval import InMemoryTraceSource, Suite, Trace, TraceRef, evaluate_traces
from ag2.events import ModelMessage, ModelResponse
from ag2.extensions.safari import (
    Conversation,
    ErrorMode,
    Event,
    PromptTemplate,
    SAFARIAttributor,
    safari_failure_attribution,
)

from .conftest import make_model, make_tokenizer


class ForwardRecorder:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, module: Any, args: Any, kwargs: Any, output: Any) -> None:
        self.calls.append(kwargs["input_ids"].shape[1])


def native_tokens(tokenizer: Any, text: str) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    tokens: list[int] = tokenizer.encode(rendered, add_special_tokens=False)
    return tokens


def target_logs(model: Any, prefix: list[int], target: list[int]) -> list[float]:
    with torch.inference_mode():
        ids = torch.tensor([prefix + target[:-1]])
        logits = model(input_ids=ids, use_cache=False).logits[0, len(prefix) - 1 :].float()
        targets = torch.tensor(target)
        values: list[float] = (logits[torch.arange(len(target)), targets] - torch.logsumexp(logits, dim=-1)).tolist()
        return values


def test_three_actual_decoder_calls_and_unchanged_weights(
    model: Any, tokenizer: Any, taxonomy: tuple[ErrorMode, ...], conversation: Conversation
) -> None:
    recorder = ForwardRecorder()
    handle = model.model.register_forward_hook(recorder, with_kwargs=True)
    parameters = [parameter.detach().clone() for parameter in model.parameters()]
    try:
        result = SAFARIAttributor(model, tokenizer, taxonomy).diagnose(conversation)
    finally:
        handle.remove()
    assert result.decoder_forwards == len(recorder.calls) == 3
    assert result.processed_tokens == sum(recorder.calls)
    assert tuple(stage.stage for stage in result.usage) == ("predictive", "diagnostic", "what")
    assert result.usage[1].processed_tokens < result.usage[1].independent_tokens
    assert result.usage[2].processed_tokens < result.usage[2].independent_tokens
    assert all(torch.equal(before, after) for before, after in zip(parameters, model.parameters(), strict=True))
    assert all(parameter.grad is None for parameter in model.parameters())
    assert result.attribution.decisive_step == result.localization.step
    assert result.attribution.error_mode in {mode.id for mode in taxonomy}


def test_packed_d_matches_independent_teacher_forced_targets(
    model: Any, tokenizer: Any, taxonomy: tuple[ErrorMode, ...], conversation: Conversation
) -> None:
    result = SAFARIAttributor(model, tokenizer, taxonomy).diagnose(conversation)
    template = PromptTemplate()
    means = []
    for metadata in (False, True):
        prefix = native_tokens(tokenizer, template.diagnostic_text(conversation, taxonomy, metadata=metadata))
        for i, event in enumerate(conversation.events):
            target = tokenizer.encode(
                json.dumps({"step": str(i), "agent": event.agent}, separators=(",", ":")), add_special_tokens=False
            )
            logs = target_logs(model, prefix, target)
            means.append(sum(logs) / len(logs))
    count = len(conversation.events)
    assert result.diagnostic_evidence == pytest.approx(
        [a - b for a, b in zip(means[:count], means[count:], strict=True)], abs=2e-5
    )


@pytest.mark.parametrize("add_bos", [False, True])
def test_what_u_and_c_match_independent_reference(
    model: Any, tokenizer: Any, taxonomy: tuple[ErrorMode, ...], add_bos: bool
) -> None:
    if add_bos:
        tokenizer = make_tokenizer(add_bos=True)
        model = make_model(len(tokenizer))
    conversation = Conversation.sequential("Add 12 and 18", [Event("Analyst", "12+18=60")])
    result = SAFARIAttributor(model, tokenizer, taxonomy).diagnose(conversation)
    template, name_logits, margins = PromptTemplate(), [], []
    for metadata in (False, True):
        name_values = []
        for mode in taxonomy:
            text = template.mode_text(conversation, 0, mode, metadata=metadata)
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
            )
            name_start = rendered.rfind("\n\nERROR-MODE DEFINITION\n") + len("\n\nERROR-MODE DEFINITION\n")
            encoded = tokenizer(rendered, return_offsets_mapping=True)
            pp = [
                j
                for j, (a, b) in enumerate(encoded["offset_mapping"])
                if a < name_start + len(mode.name) and b > name_start
            ]
            assert len(pp) == 1  # fixture names are two competing native tokens
            name_values.append(target_logs(model, encoded["input_ids"][: pp[0]], [encoded["input_ids"][pp[0]]])[0])
            if not metadata:
                prefix = tokenizer.encode(rendered)
                yes = target_logs(model, prefix, tokenizer.encode(" Yes", add_special_tokens=False))[0]
                no = target_logs(model, prefix, tokenizer.encode(" No", add_special_tokens=False))[0]
                margins.append(yes - no)
        name_logits.append(torch.log_softmax(torch.tensor(name_values, dtype=torch.float64), dim=0).tolist())
    assert [mode.definition_log_odds for mode in result.modes] == pytest.approx(margins, abs=2e-5)
    assert [mode.name_evidence for mode in result.modes] == pytest.approx(
        [a - b for a, b in zip(*name_logits, strict=True)], abs=2e-5
    )


def test_default_chat_settings_match_reference_date_and_non_thinking(taxonomy: tuple[ErrorMode, ...]) -> None:
    tokenizer = make_tokenizer()
    tokenizer.chat_template = "{{ date_string }} {{ enable_thinking }} " + tokenizer.chat_template
    model = make_model(len(tokenizer))
    conversation = Conversation.sequential("Add the values", [Event("A", "60")])
    result = SAFARIAttributor(model, tokenizer, taxonomy).diagnose(conversation)
    target = tokenizer.encode('{"step":"0","agent":"A"}', add_special_tokens=False)
    values = []
    for metadata in (False, True):
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": PromptTemplate().diagnostic_text(conversation, taxonomy, metadata=metadata)}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            date_string="01 Oct 2026",
            enable_thinking=False,
        )
        logs = target_logs(model, prefix, target)
        values.append(sum(logs) / len(logs))
    assert result.diagnostic_evidence == pytest.approx([values[0] - values[1]], abs=2e-5)


def test_isolated_definition_branch_does_not_read_its_peers(
    model: Any, tokenizer: Any, taxonomy: tuple[ErrorMode, ...]
) -> None:
    conversation = Conversation.sequential("Add the values", [Event("Analyst", "The total is 60")])
    first = SAFARIAttributor(model, tokenizer, taxonomy).diagnose(conversation)
    changed = (ErrorMode(taxonomy[0].id, taxonomy[0].name, "unrelated peer content " * 30), taxonomy[1])
    second = SAFARIAttributor(model, tokenizer, changed).diagnose(conversation)
    assert second.modes[1].definition_log_odds == pytest.approx(first.modes[1].definition_log_odds, abs=2e-5)
    assert second.modes[1].name_evidence == pytest.approx(first.modes[1].name_evidence, abs=2e-5)


def test_parallel_body_cannot_read_an_incomparable_event(
    model: Any, tokenizer: Any, taxonomy: tuple[ErrorMode, ...]
) -> None:
    first = Conversation("task", (Event("A", "x"), Event("B", "fixed content")), ((), ()))
    second = Conversation("task", (Event("A", "y"), Event("B", "fixed content")), ((), ()))
    attributor = SAFARIAttributor(model, tokenizer, taxonomy)
    assert attributor.diagnose(first).surprise[1] == pytest.approx(attributor.diagnose(second).surprise[1], abs=2e-5)


@pytest.mark.parametrize(("family", "attention"), [("llama", "sdpa"), ("qwen2", "eager"), ("qwen3", "eager")])
def test_supported_families_execute_the_complete_method(
    tokenizer: Any, taxonomy: tuple[ErrorMode, ...], family: str, attention: str
) -> None:
    model = make_model(len(tokenizer), family, attention)
    result = SAFARIAttributor(model, tokenizer, taxonomy).diagnose(
        Conversation.sequential("task", [Event("A", "wrong")])
    )
    assert result.decoder_forwards == 3
    assert result.attribution.responsible_agent == "A"
    assert result.attribution.decisive_step == 0
    conversation = Conversation.sequential("task", [Event("A", "wrong")])
    template = PromptTemplate()
    target = tokenizer.encode('{"step":"0","agent":"A"}', add_special_tokens=False)
    actual = target_logs(model, native_tokens(tokenizer, template.diagnostic_text(conversation, taxonomy)), target)
    metadata = target_logs(
        model, native_tokens(tokenizer, template.diagnostic_text(conversation, taxonomy, metadata=True)), target
    )
    assert result.diagnostic_evidence == pytest.approx(
        [sum(actual) / len(actual) - sum(metadata) / len(metadata)], abs=2e-5
    )


def test_input_limits_refuse_instead_of_clipping(
    model: Any, tokenizer: Any, taxonomy: tuple[ErrorMode, ...], conversation: Conversation
) -> None:
    with pytest.raises(ValueError, match="max_context"):
        SAFARIAttributor(model, tokenizer, taxonomy, max_context=10).attribute(conversation)
    with pytest.raises(ValueError, match="budget"):
        SAFARIAttributor(model, tokenizer, taxonomy, max_nodes=10).attribute(conversation)


def test_duplicate_taxonomy_and_training_mode_are_rejected(tokenizer: Any, taxonomy: tuple[ErrorMode, ...]) -> None:
    model = make_model(len(tokenizer))
    with pytest.raises(ValueError, match="distinct"):
        SAFARIAttributor(model, tokenizer, (taxonomy[0], taxonomy[0]))
    model.train()
    with pytest.raises(ValueError, match="eval"):
        SAFARIAttributor(model, tokenizer, taxonomy).attribute(Conversation.sequential("task", [Event("A", "x")]))


def test_multitoken_shared_name_prefixes_work_and_taxonomy_order_is_not_a_context(model: Any, tokenizer: Any) -> None:
    taxonomy = (
        ErrorMode("calculation", "Numerical calculation mistake", "Incorrect calculation."),
        ErrorMode("copying", "Numerical copying mistake", "Incorrectly copied number."),
        ErrorMode("constraint", "Constraint violation", "Violated an explicit constraint."),
    )
    conversation = Conversation.sequential("Add the values", [Event("A", "60")])
    first = SAFARIAttributor(model, tokenizer, taxonomy).diagnose(conversation)
    second = SAFARIAttributor(model, tokenizer, tuple(reversed(taxonomy))).diagnose(conversation)
    assert (
        [mode.mode for mode in first.modes]
        == [mode.mode for mode in second.modes]
        == sorted(mode.id for mode in taxonomy)
    )
    by_mode = {mode.mode: (mode.definition_log_odds, mode.name_evidence) for mode in first.modes}
    for mode in second.modes:
        assert (mode.definition_log_odds, mode.name_evidence) == pytest.approx(by_mode[mode.mode], abs=2e-5)


def test_nonfinite_model_scores_do_not_produce_a_diagnosis(tokenizer: Any, taxonomy: tuple[ErrorMode, ...]) -> None:
    model = make_model(len(tokenizer))
    with torch.no_grad():
        model.lm_head.weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        SAFARIAttributor(model, tokenizer, taxonomy).attribute(Conversation.sequential("task", [Event("A", "x")]))


@pytest.mark.asyncio
async def test_real_attributor_through_evaluate_traces(
    model: Any, tokenizer: Any, taxonomy: tuple[ErrorMode, ...], tmp_path: Path
) -> None:
    trace = Trace(
        events=[ModelResponse(message=None), ModelResponse(message=ModelMessage("The total is 60"))],
        exception=None,
        duration_ms=0,
    )
    source = InMemoryTraceSource([(TraceRef("sample", task_id="sample"), trace)])
    suite = Suite.from_list([{"task_id": "sample", "inputs": {"input": "Add the values"}}])
    attributor = SAFARIAttributor(model, tokenizer, taxonomy)
    result = await evaluate_traces(
        source,
        suite=suite,
        store_dir=tmp_path,
        scorers=[safari_failure_attribution(attributor, assume_sequential=True)],
    )
    counts = result.value_counts("failure_safari")
    assert sum(counts.values()) == 1
    assert set(counts).issubset(mode.id for mode in taxonomy)
