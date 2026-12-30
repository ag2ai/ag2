# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import torch

from ag2.extensions.mi4afa import LogisticProbe


def _separable(rows: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(rows, 8, generator=generator) * 5 + 3
    return features, (features[:, 2] > 9).float()


class TestLogisticProbe:
    def test_separates_a_rare_class(self) -> None:
        features, labels = _separable(400)
        assert 0 < labels.sum() < len(labels) * 0.2

        probe = LogisticProbe.fit(features, labels)
        predictions = probe.score(features) > 0

        assert (predictions == labels.bool()).float().mean() > 0.95
        assert probe.weight.abs().argmax() == 2
        torch.testing.assert_close(probe.mean, features.mean(0, keepdim=True))
        torch.testing.assert_close(probe.std, features.std(0, keepdim=True))

    def test_positive_class_is_up_weighted(self) -> None:
        features = torch.zeros(50, 4)
        features[:, 0] = torch.linspace(0, 1, 50)
        features[17, 1] = 1.0
        labels = torch.zeros(50)
        labels[17] = 1.0

        scores = LogisticProbe.fit(features, labels).score(features)

        torch.testing.assert_close(scores > 0, labels.bool())
        assert int(scores.argmax()) == 17

    def test_inference_tensors_train_deterministically(self) -> None:
        features, labels = _separable()
        with torch.inference_mode():
            frozen = features.clone()
        with torch.no_grad():
            first = LogisticProbe.fit(frozen, labels, epochs=20)
        second = LogisticProbe.fit(features, labels, epochs=20)

        torch.testing.assert_close(first.state_dict(), second.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(first.score(frozen), second.score(features))
        assert not first.score(features).requires_grad

    def test_state_dict_round_trip(self) -> None:
        features, labels = _separable()
        probe = LogisticProbe.fit(features, labels, epochs=20)
        state = probe.state_dict()
        restored = LogisticProbe.from_state_dict(state).to("cpu")

        assert set(state) == {"weight", "bias", "mean", "std"}
        assert all(t.device.type == "cpu" and t.is_contiguous() for t in state.values())
        torch.testing.assert_close(restored.state_dict(), state)
        torch.testing.assert_close(restored.score(features), probe.score(features))

    def test_bfloat16_inputs_are_standardized_and_scored_in_float32(self) -> None:
        probe = LogisticProbe(
            weight=torch.tensor([2.0, -1.0]),
            bias=torch.tensor([0.5]),
            mean=torch.tensor([[3.0, 4.0]]),
            std=torch.tensor([[2.0, 1.0]]),
        )
        features = torch.tensor([[5, 5], [1, 4], [3, 4]], dtype=torch.bfloat16)
        torch.testing.assert_close(probe.score(features), torch.tensor([1.5, -1.5, 0.5]))


class TestProbeErrors:
    def test_fit_needs_two_rows(self) -> None:
        with pytest.raises(ValueError, match="at least two training rows, got 1"):
            LogisticProbe.fit(torch.zeros(1, 16), torch.ones(1))

    @pytest.mark.parametrize(("label", "one_turn_hint"), [(0.0, False), (1.0, True)])
    def test_fit_needs_both_classes(self, label: float, one_turn_hint: bool) -> None:
        with pytest.raises(ValueError, match="mistake and non-mistake rows") as raised:
            LogisticProbe.fit(torch.zeros(4, 3), torch.full((4,), label))
        assert ("one-turn conversations" in str(raised.value)) is one_turn_hint

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_fit_rejects_non_finite_features(self, bad: float) -> None:
        features, labels = _separable()
        features[5, 1] = bad
        with pytest.raises(ValueError, match="NaN or infinity"):
            LogisticProbe.fit(features, labels)

    def test_fit_rejects_standardization_overflow(self) -> None:
        features, labels = _separable()
        features[:, 0] = 3e38
        with pytest.raises(ValueError, match="too large to standardize"):
            LogisticProbe.fit(features, labels)

    def test_fit_rejects_divergence(self) -> None:
        features, labels = _separable()
        with pytest.raises(ValueError, match="probe training diverged"):
            LogisticProbe.fit(features, labels, epochs=3, lr=1e30)

    @pytest.mark.parametrize("corrupt_weights", [True, False])
    def test_score_rejects_non_finite_logits(self, corrupt_weights: bool) -> None:
        features, labels = _separable()
        probe = LogisticProbe.fit(features, labels, epochs=5)
        if corrupt_weights:
            probe.weight[0] = float("nan")
        else:
            features[3, 0] = float("nan")
        with pytest.raises(ValueError, match="NaN or infinity"):
            probe.score(features)
