# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import torch

from ag2.eval.scorers import Attribution
from ag2.extensions.mi4afa import (
    ActivationExtractor,
    ActivationSite,
    Conversation,
    ConversationActivations,
    FitReport,
    LogisticProbe,
    ProbeAttributor,
    PromptTemplate,
    SiteScore,
    Turn,
)

from ._helpers import build_tokenizer, make_conversation
from ._models import build_model


@pytest.fixture()
def attributor(tmp_path: Path) -> ProbeAttributor:
    # The cached examples must not be re-extracted: their prompts exceed this tiny model's context.
    tokenizer = build_tokenizer(tmp_path)
    model = build_model(len(tokenizer), max_position_embeddings=32)
    return ProbeAttributor(ActivationExtractor(model, tokenizer), device="cpu", epochs=15)


def _example(
    step: int = 1, *, peaks: tuple[int, int] | None = None, turns: int = 5, tag: str = ""
) -> ConversationActivations:
    """One discriminating coordinate per site, with a controllable false positive at either site."""
    conversation = make_conversation(turns, mistake_step=step, tag=tag)
    sites = (ActivationSite(0, "resid_pre"), ActivationSite(0, "mlp_in"))
    values = torch.zeros(2, turns, 16)
    for index, peak in enumerate(peaks or (step, step)):
        values[index, peak, 0] = 1
    return ConversationActivations(conversation, sites, values)


@pytest.fixture()
def fitted(attributor: ProbeAttributor) -> ProbeAttributor:
    attributor.fit([_example(step) for step in range(5)])
    return attributor


class TestSiteSelection:
    @pytest.mark.parametrize(("fraction", "held_count"), [(0.2, 5), (0.3, 7)])
    def test_selects_on_validation_not_test_and_refits_on_all_training_rows(
        self, attributor: ProbeAttributor, fraction: float, held_count: int
    ) -> None:
        train = []
        for i in range(23):
            step = i % 5
            example = _example(step, peaks=(step, (step + 1) % 5), tag=str(i))
            # Both sites correlate with the mistake, but a distractor always outranks it at the second.
            example.values[1, step, 0] = 0.5
            # Distinct magnitudes make the final probe's normalization sensitive to the refit.
            example.values.mul_(i + 1)
            train.append(example)
        test = [_example(i, peaks=((i + 1) % 5, i)) for i in range(5)]
        first, second = train[0].sites

        report = attributor.fit(train, validation_fraction=fraction, seed=3)

        expected = (SiteScore(first, 1, 1, held_count), SiteScore(second, 0, 0, held_count))
        assert report == FitReport(first, expected, 23, held_count)
        reference = LogisticProbe.fit(
            torch.cat([item.values[0] for item in train]),
            torch.cat([item.values[0, :, 0] > 0 for item in train]).float(),
            epochs=15,
        )
        torch.testing.assert_close(attributor.probe.state_dict(), reference.state_dict())
        probe = attributor.probe
        assert attributor.sweep_sites(train, test) == (SiteScore(first, 0, 0, 5), SiteScore(second, 1, 1, 5))
        assert attributor.site == first
        assert attributor.probe is probe
        assert attributor.evaluate(test) == SiteScore(first, 0, 0, 5)

    def test_seed_controls_a_disjoint_conversation_split(self, attributor: ProbeAttributor) -> None:
        # Identical features, opposite labels: training on either conversation must miss the other step.
        # Only the second conversation has the same speaker on both turns, revealing which was held out.
        site = ActivationSite(0, "resid_pre")
        values = torch.tensor([[[1.0], [0.0]]])
        first = make_conversation(2, mistake_step=0)
        second = Conversation("Q", "A", (Turn("Coder", "start"), Turn("Coder", "error")), 1, "Coder")
        train = [ConversationActivations(conversation, (site,), values) for conversation in (first, second)]
        reports = set()
        for seed in range(8):
            report = attributor.fit(train, validation_fraction=0.5, seed=seed)
            assert attributor.fit(train, validation_fraction=0.5, seed=seed) == report
            reports.add(report)

        assert reports == {FitReport(site, (SiteScore(site, agent_hit, 0, 1),), 2, 1) for agent_hit in (0, 1)}

    @pytest.mark.parametrize(
        ("peaks", "winner", "accuracies"),
        [
            ((0, 1), 1, ((0, 0), (1, 1))),
            ((4, 1), 1, ((1, 0), (1, 1))),
            ((2, 4), 1, ((0, 0), (1, 0))),
            ((1, 1), 0, ((1, 1), (1, 1))),
        ],
        ids=["validation", "step-before-agent", "agent-breaks-step-tie", "earlier-site-breaks-tie"],
    )
    def test_explicit_validation_is_not_trained_on(
        self,
        attributor: ProbeAttributor,
        peaks: tuple[int, int],
        winner: int,
        accuracies: tuple[tuple[int, int], tuple[int, int]],
    ) -> None:
        train = _example(2, turns=3)
        validation = _example(1, peaks=peaks)
        first, second = train.sites
        expected = (SiteScore(first, *accuracies[0], 1), SiteScore(second, *accuracies[1], 1))

        report = attributor.fit([train], validation=[validation])

        assert report == FitReport(train.sites[winner], expected, 1, 1)
        assert attributor.evaluate([validation]) == expected[winner]
        torch.testing.assert_close(attributor.probe.mean, train.values[winner].mean(0, keepdim=True))
        assert int(attributor.score_turns(validation).argmax()) == peaks[winner]

    @pytest.mark.parametrize(
        ("predicted", "labelled", "expected"),
        [
            ("Coder", "Coder", 1),
            ("Expert", "Expert_1", 1),
            ("Expert_1", "Expert", 1),
            ("Expert_1", "Expert_1", 1),
            ("Expert_1", "Expert_10", 0),
            ("A", "Assistant", 0),
            ("Assistant", "A", 0),
            ("", "Coder", 0),
            ("Coder", "", 0),
            ("Coder", None, 0),
        ],
    )
    def test_agent_accuracy_ignores_only_numbered_suffixes(
        self, fitted: ProbeAttributor, predicted: str, labelled: str | None, expected: int
    ) -> None:
        conversation = Conversation("Q", "A", (Turn("P", "start"), Turn(predicted, "error")), 1, labelled)
        example = replace(_example(turns=2), conversation=conversation)
        assert fitted.evaluate([example]) == SiteScore(fitted.site, expected, 1, 1)

    def test_attributes_unlabelled_cached_turns(self, fitted: ProbeAttributor) -> None:
        example = replace(_example(2), conversation=make_conversation(5, mistake_step=None))
        logits = fitted.score_turns(example)
        assert logits.shape == (5,)
        assert logits.device.type == "cpu"
        assert int(logits.argmax()) == 2
        assert fitted.attribute(example) == Attribution(
            failed=True,
            error_mode="other",
            decisive_step=2,
            responsible_agent="Verification_Expert",
            reasoning=f"probe at L0.resid_pre scores turn 2 (Verification_Expert) highest, logit {float(logits[2]):.3f}",
        )


class TestAttributionErrors:
    @pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1])
    def test_degenerate_fraction(self, attributor: ProbeAttributor, fraction: float) -> None:
        with pytest.raises(ValueError, match="validation_fraction"):
            attributor.fit([_example(0), _example(1)], validation_fraction=fraction)

    def test_one_conversation_cannot_be_split(self, attributor: ProbeAttributor) -> None:
        with pytest.raises(ValueError, match="at least two conversations"):
            attributor.fit([_example()])

    def test_one_turn_training_with_explicit_validation(self, attributor: ProbeAttributor) -> None:
        with pytest.raises(ValueError, match="at least two training rows, got 1"):
            attributor.fit([_example(0, turns=1)], validation=[_example(turns=2)])
        assert not attributor.is_fitted

    def test_empty_training_set(self, attributor: ProbeAttributor) -> None:
        with pytest.raises(ValueError, match="no conversations given"):
            attributor.fit([])

    def test_unlabelled_training_data(self, attributor: ProbeAttributor) -> None:
        unlabelled = replace(_example(), conversation=make_conversation(5, mistake_step=None))
        with pytest.raises(ValueError, match="mistake_step"):
            attributor.fit([_example(), unlabelled])

    def test_mismatched_training_and_test_sites(self, attributor: ProbeAttributor) -> None:
        example = _example()
        subset = replace(example, sites=example.sites[:1], values=example.values[:1])
        with pytest.raises(ValueError, match="same sites"):
            attributor.sweep_sites([example], [subset])

    def test_cached_data_missing_fitted_site(self, fitted: ProbeAttributor) -> None:
        example = _example()
        subset = replace(example, sites=example.sites[1:], values=example.values[1:])
        with pytest.raises(ValueError, match=r"not extracted at L0\.resid_pre"):
            fitted.attribute(subset)

    def test_unfitted(self, attributor: ProbeAttributor) -> None:
        assert not attributor.is_fitted
        with pytest.raises(RuntimeError, match="not fitted"):
            attributor.attribute(_example())
        with pytest.raises(RuntimeError, match="not fitted"):
            _ = attributor.probe

    def test_non_finite_scores(self, fitted: ProbeAttributor) -> None:
        example = _example()
        example.values[:, 2, 0] = float("nan")
        with pytest.raises(ValueError, match="NaN or infinity"):
            fitted.attribute(example)


@pytest.fixture()
def trained(tmp_path: Path) -> ProbeAttributor:
    tokenizer = build_tokenizer(tmp_path)
    model = build_model(len(tokenizer), name="local/tiny-llama")
    extractor = ActivationExtractor(
        model,
        tokenizer,
        template=PromptTemplate(prefix="Audit this failure.\n", with_step=False),
        chat_template_kwargs={"date_string": "26 Jul 2024"},
    )
    attributor = ProbeAttributor(extractor, epochs=10, lr=0.03, l2=0.002)
    conversations = [make_conversation(3 + i % 3, mistake_step=i % 3, tag=str(i)) for i in range(8)]
    report = attributor.fit(conversations)
    assert tuple(score.site for score in report.validation) == extractor.available_sites()
    assert report.site == attributor.site
    return attributor


class TestModelAndPersistence:
    def test_cached_and_live_attribution_agree(self, trained: ProbeAttributor) -> None:
        examples = [make_conversation(3, tag="first"), make_conversation(4, tag="second")]
        cached = trained.extract(examples)
        assert [item.conversation for item in cached] == examples
        assert trained.evaluate(examples) == trained.evaluate(cached)
        for conversation, activations in zip(examples, cached, strict=True):
            logits = trained.score_turns(activations)
            step = int(logits.argmax())
            agent = conversation.history[step].name
            torch.testing.assert_close(trained.score_turns(conversation), logits)
            assert trained.attribute(conversation) == Attribution(
                failed=True,
                error_mode="other",
                decisive_step=step,
                responsible_agent=agent,
                reasoning=f"probe at {trained.site} scores turn {step} ({agent}) highest, logit {float(logits[step]):.3f}",
            )

    def test_from_local_checkpoint(self, trained: ProbeAttributor, tmp_path: Path) -> None:
        source = trained.extractor
        source.model.save_pretrained(tmp_path)
        source.tokenizer.save_pretrained(tmp_path)
        loaded = ProbeAttributor.from_pretrained(
            tmp_path,
            dtype=torch.float32,
            sites=[trained.site],
            template=source.template,
            chat_template_kwargs=source.chat_template_kwargs,
            epochs=5,
        )
        assert loaded.extractor.model_id == str(tmp_path)
        assert loaded.device == torch.device("cpu")
        assert not loaded.is_fitted
        assert loaded.epochs == 5
        conversation = make_conversation()
        [actual] = loaded.extract([conversation])
        assert actual.sites == (trained.site,)
        assert loaded.extractor.encode(conversation) == source.encode(conversation)
        torch.testing.assert_close(actual.values, source.extract(conversation, sites=[trained.site]).values)

    def test_save_and_load_round_trip(self, trained: ProbeAttributor, tmp_path: Path) -> None:
        source = trained.extractor
        path = tmp_path / "probe"
        trained.save(path)
        assert sorted(file.name for file in path.iterdir()) == ["probe.json", "probe.safetensors"]
        assert json.loads((path / "probe.json").read_text(encoding="utf-8")) == {
            "format": "ag2.mi4afa.probe",
            "version": 1,
            "model_id": "local/tiny-llama",
            "model_fingerprint": {
                "model_type": "llama",
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "intermediate_size": 32,
                "vocab_size": len(source.tokenizer),
            },
            "site": asdict(trained.site),
            "template": asdict(source.template),
            "chat_template_kwargs": {"date_string": "26 Jul 2024"},
            "probe": {"epochs": 10, "lr": 0.03, "l2": 0.002},
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = ProbeAttributor.load(path, source.model, source.tokenizer)
        assert loaded.is_fitted
        assert loaded.site == trained.site
        assert loaded.extractor.chat_template_kwargs == source.chat_template_kwargs
        assert loaded.extractor.template == source.template
        assert (loaded.epochs, loaded.lr, loaded.l2) == (10, 0.03, 0.002)
        torch.testing.assert_close(loaded.probe.state_dict(), trained.probe.state_dict())
        torch.testing.assert_close(loaded.score_turns(make_conversation()), trained.score_turns(make_conversation()))

    @pytest.mark.parametrize(
        ("legacy", "reason"), [(False, "its architecture matches"), (True, "records no architecture to compare")]
    )
    def test_load_at_another_path_warns(
        self, trained: ProbeAttributor, tmp_path: Path, legacy: bool, reason: str
    ) -> None:
        trained.save(tmp_path)
        if legacy:
            config_file = tmp_path / "probe.json"
            config = json.loads(config_file.read_text(encoding="utf-8"))
            del config["model_fingerprint"]
            config_file.write_text(json.dumps(config), encoding="utf-8")
        tokenizer = trained.extractor.tokenizer
        model = build_model(len(tokenizer), name="copy/tiny-llama")
        with pytest.warns(
            UserWarning, match=f"trained on 'local/tiny-llama' and is loaded with 'copy/tiny-llama'.*{reason}"
        ):
            loaded = ProbeAttributor.load(tmp_path, model, tokenizer)
        torch.testing.assert_close(loaded.score_turns(make_conversation()), trained.score_turns(make_conversation()))

    def test_different_architecture(self, trained: ProbeAttributor, tmp_path: Path) -> None:
        trained.save(tmp_path)
        tokenizer = trained.extractor.tokenizer
        with pytest.raises(ValueError, match="different architecture: num_hidden_layers 2 vs 3"):
            ProbeAttributor.load(tmp_path, build_model(len(tokenizer), layers=3), tokenizer)

    @pytest.mark.parametrize("config", [{"format": "foreign"}, {"format": "ag2.mi4afa.probe", "version": 99}])
    def test_foreign_files(self, attributor: ProbeAttributor, tmp_path: Path, config: dict[str, object]) -> None:
        (tmp_path / "probe.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="not a mi4afa probe"):
            ProbeAttributor.load(tmp_path, attributor.extractor.model, attributor.extractor.tokenizer)
