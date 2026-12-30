# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("jinja2")
pytest.importorskip("tokenizers")

from tokenizers import normalizers, processors
from transformers import BatchEncoding, RoCBertTokenizer

from ag2.extensions.mi4afa import Conversation, PromptTemplate, Turn, TurnPositionError, build_prompt

from ._helpers import CHATML_TEMPLATE, build_tokenizer, make_conversation

TRIMMING_TEMPLATE = (
    "<|bos|>{% for message in messages %}<|im_start|>{{ message['role'] }}\n\n{{ message['content'] | trim }}<|im_end|>"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n\n{% endif %}"
)


class TestPromptEncoding:
    @pytest.mark.parametrize(
        "history",
        [
            pytest.param(make_conversation(5).history, id="plain"),
            pytest.param((Turn("A", "vérifié ✓ 日本語"), Turn("B", "naïve café")), id="unicode"),
            pytest.param((Turn("A", ""), Turn("B", "   "), Turn("C", "done.")), id="empty-content"),
            pytest.param((Turn("A", "same text"),) * 3, id="repeated-turns"),
            pytest.param((Turn("A", "word " * 400), Turn("B", "short")), id="long-turn"),
            pytest.param((Turn("A", "ends with newline\n\n"), Turn("B", "x")), id="trailing-newlines"),
        ],
    )
    @pytest.mark.parametrize("chat_template", [CHATML_TEMPLATE, TRIMMING_TEMPLATE], ids=["chatml", "trimming"])
    def test_positions_hold_last_character(self, tmp_path: Path, history: tuple[Turn, ...], chat_template: str) -> None:
        tokenizer = build_tokenizer(tmp_path, chat_template)
        conversation = Conversation("Q?", "A", history)
        template = PromptTemplate(prefix="  Read this:\n", with_step=False)
        encoding = build_prompt(conversation, tokenizer, template=template)

        messages = template.messages(conversation)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        assert isinstance(rendered, str)
        reference = tokenizer.backend_tokenizer.encode(rendered, add_special_tokens=False)
        assert encoding.input_ids == tuple(reference.ids)
        assert encoding.turn_positions == tuple(sorted(set(encoding.turn_positions)))
        search_from = 0
        for chunk, position in zip(template.chunks(conversation)[1:-1], encoding.turn_positions, strict=True):
            end = rendered.index(chunk, search_from) + len(chunk)
            token_start, token_end = reference.offsets[position]
            assert token_start <= end - 1 < token_end
            search_from = end

    def test_chat_template_variables_and_token_ids(self, tmp_path: Path) -> None:
        tokenizer = build_tokenizer(tmp_path)
        conversation = make_conversation(6)
        encoding = build_prompt(conversation, tokenizer, chat_template_kwargs={"date_string": "26 Jul 2024"})
        reference = tokenizer.apply_chat_template(
            PromptTemplate().messages(conversation),
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            date_string="26 Jul 2024",
        )
        assert isinstance(reference, BatchEncoding)
        assert encoding.input_ids == tuple(reference["input_ids"])
        decoded = tokenizer.decode(list(encoding.input_ids))
        assert isinstance(decoded, str)
        assert decoded.startswith("26 Jul 2024|")

    def test_empty_token_spans_do_not_replace_content(self, tmp_path: Path) -> None:
        tokenizer = build_tokenizer(tmp_path)
        tokenizer.backend_tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)
        conversation = Conversation("Q", "A", (Turn("A", ""), Turn("B", "yes")))
        encoding = build_prompt(conversation, tokenizer)
        assert [tokenizer.decode([encoding.input_ids[i]]) for i in encoding.turn_positions] == [":", "s"]


class TestTurnPositionErrors:
    def test_template_that_rewrites_content(self, tmp_path: Path) -> None:
        tokenizer = build_tokenizer(
            tmp_path, "{% for message in messages %}{{ message['content'] | upper }}{% endfor %}"
        )
        with pytest.raises(TurnPositionError, match="altered"):
            build_prompt(make_conversation(2), tokenizer)

    def test_normalization_removes_a_turn(self, tmp_path: Path) -> None:
        tokenizer = build_tokenizer(tmp_path)
        tokenizer.backend_tokenizer.normalizer = normalizers.Replace("1 - B: vanish", "")
        conversation = Conversation("Q", "A", (Turn("A", "keep"), Turn("B", "vanish")))
        with pytest.raises(TurnPositionError, match="no token overlaps turn 1"):
            build_prompt(conversation, tokenizer)

    def test_tokenizer_without_offset_support(self, tmp_path: Path) -> None:
        # RoCBert's Python tokenizer encodes text but explicitly rejects offset requests.
        vocab = {"[UNK]": 0, "hello": 1}
        (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        for filename in ("word_shape.json", "word_pronunciation.json"):
            (tmp_path / filename).write_text(json.dumps(vocab), encoding="utf-8")
        tokenizer = RoCBertTokenizer.from_pretrained(tmp_path, local_files_only=True, chat_template=CHATML_TEMPLATE)
        assert isinstance(tokenizer, RoCBertTokenizer)
        assert tokenizer("hello", add_special_tokens=False)["input_ids"] == [1]

        with pytest.raises(TurnPositionError, match="fast tokenizer") as caught:
            build_prompt(make_conversation(2), tokenizer)
        assert isinstance(caught.value.__cause__, NotImplementedError)
        assert "offset" in str(caught.value.__cause__)
