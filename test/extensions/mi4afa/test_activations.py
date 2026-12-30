# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gc
import weakref
from functools import partial
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import torch
from transformers import (
    CLIPVisionConfig,
    GPT2Config,
    GPT2LMHeadModel,
    LlavaConfig,
    LlavaForConditionalGeneration,
    OPTConfig,
    OPTForCausalLM,
)

from ag2.extensions.mi4afa import (
    ActivationExtractor,
    ActivationSite,
    Conversation,
    ConversationActivations,
    PromptEncoding,
)
from ag2.testing import Gate

from ._helpers import make_conversation
from ._models import build_extractor, build_model


@pytest.fixture()
def extractor(tmp_path: Path) -> ActivationExtractor:
    return build_extractor(tmp_path)


def _record_input(
    inputs: list[torch.Tensor], module: torch.nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor
) -> None:
    inputs.append(args[0].detach())


def _record_forward(
    requested: list[object], module: torch.nn.Module, args: tuple[object, ...], kwargs: dict[str, object]
) -> None:
    requested.append(kwargs["output_hidden_states"])


async def _extract_when_ready(
    gate: Gate, extractor: ActivationExtractor, conversation: Conversation
) -> ConversationActivations:
    await gate.pause()
    return await asyncio.to_thread(extractor.extract, conversation)


class TestExtraction:
    def test_sites_and_model_identity(self, extractor: ActivationExtractor) -> None:
        assert extractor.num_layers == 2
        assert extractor.model_id is None
        assert extractor.sites == extractor.available_sites()
        assert [str(site) for site in extractor.sites] == [
            "L0.resid_pre",
            "L0.mlp_in",
            "L1.resid_pre",
            "L1.mlp_in",
            "L2.resid_final",
        ]
        named = build_model(len(extractor.tokenizer), name="local/tiny-llama")
        assert ActivationExtractor(named, extractor.tokenizer).model_id == "local/tiny-llama"

    def test_matches_full_lm_and_independent_mlp_inputs(self, extractor: ActivationExtractor) -> None:
        conversation = make_conversation()
        encoding = extractor.encode(conversation)
        activations = extractor.extract(conversation)

        mlp_inputs: list[torch.Tensor] = []
        decoder: torch.nn.Module = extractor.model.get_decoder()
        hook = partial(_record_input, mlp_inputs)
        with (
            decoder.get_submodule("layers.0.mlp").register_forward_hook(hook),
            decoder.get_submodule("layers.1.mlp").register_forward_hook(hook),
            torch.no_grad(),
        ):
            output = extractor.model(input_ids=torch.tensor([encoding.input_ids]), output_hidden_states=True)
        first, second, final = output.hidden_states
        expected = torch.stack([first, mlp_inputs[0], second, mlp_inputs[1], final])

        assert activations.conversation == conversation
        assert activations.sites == extractor.available_sites()
        assert activations.values.shape == (5, 4, 16)
        assert not activations.values.requires_grad
        torch.testing.assert_close(activations.values, expected[:, 0, list(encoding.turn_positions)])

    @pytest.mark.parametrize(
        ("sites", "needs_residuals"),
        [
            ((ActivationSite(1, "mlp_in"),), False),
            ((ActivationSite(1, "mlp_in"), ActivationSite(0, "mlp_in")), False),
            ((ActivationSite(0, "mlp_in"), ActivationSite(1, "resid_pre")), True),
            ((ActivationSite(2, "resid_final"),), True),
        ],
    )
    def test_subset_and_override(
        self, extractor: ActivationExtractor, sites: tuple[ActivationSite, ...], needs_residuals: bool
    ) -> None:
        conversation = make_conversation(3)
        full = extractor.extract(conversation)
        subset = ActivationExtractor(extractor.model, extractor.tokenizer, sites=sites)
        requested: list[object] = []
        decoder: torch.nn.Module = extractor.model.get_decoder()
        with decoder.register_forward_pre_hook(partial(_record_forward, requested), with_kwargs=True):
            actual = subset.extract(conversation)
        assert requested == [needs_residuals]
        assert actual.sites == sites
        torch.testing.assert_close(actual.values, full.values[[full.sites.index(site) for site in sites]])

        override = subset.extract(conversation, sites=[ActivationSite(0, "resid_pre")])
        assert override.sites == (ActivationSite(0, "resid_pre"),)
        torch.testing.assert_close(override.values, full.values[:1])
        assert subset.sites == sites

    def test_resid_final_is_normalized_decoder_output(self, extractor: ActivationExtractor) -> None:
        conversation = make_conversation(3)
        encoding = extractor.encode(conversation)
        [final] = extractor.extract_encoded(conversation, encoding, sites=[ActivationSite(2, "resid_final")]).values
        with torch.no_grad():
            last = extractor.model.get_decoder()(input_ids=torch.tensor([encoding.input_ids])).last_hidden_state
        torch.testing.assert_close(final, last[0, list(encoding.turn_positions)])

    @pytest.mark.asyncio
    async def test_concurrent_extraction_matches_serial(self, extractor: ActivationExtractor) -> None:
        conversations = [make_conversation(n, tag=str(n)) for n in (2, 3, 4, 5)]
        serial = extractor.extract_many(conversations)
        gate = Gate()
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(_extract_when_ready(gate, extractor, item)) for item in conversations]
            await gate.wait_until_running(len(tasks))
            gate.release()
        for conversation, expected, task in zip(conversations, serial, tasks, strict=True):
            actual = task.result()
            assert actual.conversation == expected.conversation == conversation
            assert actual.sites == expected.sites == extractor.sites
            torch.testing.assert_close(actual.values, expected.values)

    @pytest.mark.parametrize("invalid_token", [False, True])
    def test_model_does_not_retain_capture_hooks(self, extractor: ActivationExtractor, invalid_token: bool) -> None:
        # A dangling capture hook retains its extractor for the lifetime of the model.
        temporary = ActivationExtractor(extractor.model, extractor.tokenizer)
        reference = weakref.ref(temporary)
        conversation = make_conversation(2)
        if invalid_token:
            bad = PromptEncoding((0, len(extractor.tokenizer)), (0, 1))
            with pytest.raises(IndexError, match="out of range"):
                temporary.extract_encoded(conversation, bad)
        else:
            temporary.extract(conversation)
        del temporary
        gc.collect()
        assert reference() is None
        assert extractor.extract(conversation).values.shape == (5, 2, 16)


class TestExtractionErrors:
    @pytest.mark.parametrize(
        ("sites", "message"), [([ActivationSite(5, "mlp_in")], r"L5\.mlp_in"), ([], "at least one site")]
    )
    def test_invalid_sites(self, extractor: ActivationExtractor, sites: list[ActivationSite], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            ActivationExtractor(extractor.model, extractor.tokenizer, sites=sites).extract(make_conversation())

    def test_mismatched_encoding(self, extractor: ActivationExtractor) -> None:
        encoding = extractor.encode(make_conversation(3))
        with pytest.raises(ValueError, match="3 turn positions but the conversation has 2 turns"):
            extractor.extract_encoded(make_conversation(2), encoding)

    def test_exact_context_limit(self, extractor: ActivationExtractor) -> None:
        conversation = make_conversation(3)
        length = len(extractor.encode(conversation).input_ids)
        tokenizer = extractor.tokenizer
        exact = ActivationExtractor(build_model(len(tokenizer), max_position_embeddings=length), tokenizer)
        torch.testing.assert_close(exact.extract(conversation).values, extractor.extract(conversation).values)
        shorter = ActivationExtractor(build_model(len(tokenizer), max_position_embeddings=length - 1), tokenizer)
        with pytest.raises(ValueError, match=f"the prompt has {length} tokens, more than the {length - 1}"):
            shorter.extract(conversation)

    def test_context_limit_from_nested_text_config(self, extractor: ActivationExtractor) -> None:
        text = build_model(len(extractor.tokenizer), layers=1, max_position_embeddings=32)
        vision = CLIPVisionConfig(
            hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=8, patch_size=4
        )
        config = LlavaConfig(text_config=text.config, vision_config=vision)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            model = LlavaForConditionalGeneration(config)
        model.train(False)
        with pytest.raises(ValueError, match="more than the 32 the model supports"):
            ActivationExtractor(model, extractor.tokenizer).extract(make_conversation(2))

    def test_unsupported_decoder(self, extractor: ActivationExtractor) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=8, n_head=2, n_layer=1, n_positions=16))
        with pytest.raises(TypeError, match="no decoder layers to probe"):
            ActivationExtractor(model, extractor.tokenizer).available_sites()

    def test_decoder_without_mlp(self, extractor: ActivationExtractor) -> None:
        config = OPTConfig(
            vocab_size=len(extractor.tokenizer), hidden_size=8, num_hidden_layers=1, num_attention_heads=2, ffn_dim=16
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            model = OPTForCausalLM(config)
        model.train(False)
        with pytest.raises(TypeError, match="no mlp submodule to hook"):
            ActivationExtractor(model, extractor.tokenizer).extract(make_conversation())
