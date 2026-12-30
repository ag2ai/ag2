# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Import the public API under a process-local policy denying one optional SDK."""

import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@dataclass
class ImportPolicy:
    dependency: str
    active: bool = True
    denied: bool = False

    def deny_import(self, event: str, args: tuple[object, ...]) -> None:
        if self.active and event == "import" and args[0] == self.dependency:
            self.denied = True
            raise ModuleNotFoundError(f"No module named {self.dependency!r}", name=self.dependency)


@contextmanager
def deny_dependency(dependency: str) -> Generator[str]:
    # In a minimal environment an earlier prerequisite may already be missing.
    dependencies = ("torch", "safetensors", "transformers")
    missing = next(name for name in dependencies if name == dependency or find_spec(name) is None)
    policy = ImportPolicy(dependency)
    sys.addaudithook(policy.deny_import)
    try:
        yield missing
        assert missing not in sys.modules
        if missing == dependency:
            assert policy.denied
    finally:
        policy.active = False


@contextmanager
def missing_dependency(name: str, dependency: str) -> Generator[None]:
    with pytest.raises(ImportError) as caught:
        yield
    assert str(caught.value) == (
        f'{name} requires optional dependencies. Install with `pip install "torch>=2.5,<3" '
        '"transformers>=4.57,<6" "safetensors>=0.4.3,<1"`'
    )
    cause = caught.value.__cause__
    assert isinstance(cause, ModuleNotFoundError)
    assert cause.name == dependency


def check_lightweight_api() -> None:
    conversation = Conversation("q", "a", (Turn("A", "x"),))
    assert PromptTemplate(prefix="", postfix="Judge.").chunks(conversation) == [
        "The problem is: q\nThe answer for the problem is: a\nHere's the conversation history:",
        "0 - A: x",
        "Judge.",
    ]
    trace = Trace(events=[ModelResponse(ModelMessage("x"))], exception=None, duration_ms=0)
    assert conversation_from_trace(trace, question="q", ground_truth="a", agent_name="A") == TraceConversation(
        conversation, (0,)
    )


def check_tensor_fallbacks(missing: str) -> None:
    conversation = Conversation("q", "a", (Turn("A", "x"),))
    with missing_dependency("ConversationActivations", missing):
        ConversationActivations(conversation, (ActivationSite(0, "resid_pre"),), torch.zeros(1, 1, 2))
    with missing_dependency("LogisticProbe", missing):
        LogisticProbe(weight=torch.ones(2), bias=torch.zeros(1), mean=torch.zeros(1, 2), std=torch.ones(1, 2))


def check_model_fallbacks(missing: str) -> None:
    with TemporaryDirectory() as directory:
        tokenizer = build_tokenizer(Path(directory))
        model = build_model(len(tokenizer))
        with missing_dependency("ActivationExtractor", missing):
            ActivationExtractor(model, tokenizer)
        extractor = RealExtractor(model, tokenizer)
        with missing_dependency("ProbeAttributor", missing):
            ProbeAttributor(extractor)
        attributor = RealAttributor(extractor, epochs=1)
        attributor.fit([make_conversation()], validation=[make_conversation(tag="validation")])
        with missing_dependency("probe_failure_attribution", missing):
            probe_failure_attribution(attributor)


if __name__ == "__main__":
    with deny_dependency(sys.argv[1]) as missing:
        from ag2.eval import Trace
        from ag2.events import ModelMessage, ModelResponse
        from ag2.extensions.mi4afa import (
            ActivationExtractor,
            ActivationSite,
            Conversation,
            ConversationActivations,
            LogisticProbe,
            ProbeAttributor,
            PromptTemplate,
            TraceConversation,
            Turn,
            conversation_from_trace,
            probe_failure_attribution,
        )

        check_lightweight_api()

    # Keep the exported fallbacks above. Only now allow the SDKs to build real arguments for them.
    if find_spec("torch") is not None:
        pytest.importorskip("torch")
        import torch

        check_tensor_fallbacks(missing)
        if all(find_spec(name) is not None for name in ("safetensors", "transformers", "tokenizers", "jinja2")):
            from ag2.extensions.mi4afa.activations import ActivationExtractor as RealExtractor
            from ag2.extensions.mi4afa.attributor import ProbeAttributor as RealAttributor

            from ._helpers import build_tokenizer, make_conversation
            from ._models import build_model

            check_model_fallbacks(missing)
