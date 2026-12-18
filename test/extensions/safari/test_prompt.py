# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from typing import Any

import pytest

from ag2.extensions.safari import Conversation, ErrorMode, Event, PromptTemplate


@pytest.fixture
def reference_inputs() -> tuple[Conversation, tuple[ErrorMode, ...], dict[str, Any]]:
    fixture = json.loads((Path(__file__).parent / "fixtures/prompts.json").read_text())
    conversation = Conversation.sequential(fixture["task"], [Event(**event) for event in fixture["events"]])
    taxonomy = tuple(ErrorMode(**mode) for mode in fixture["taxonomy"])
    return conversation, taxonomy, fixture


@pytest.mark.parametrize("metadata", [False, True])
def test_diagnostic_matches_original_prompt_and_schema_order(
    reference_inputs: tuple[Conversation, tuple[ErrorMode, ...], dict[str, Any]], metadata: bool
) -> None:
    conversation, taxonomy, fixture = reference_inputs
    assert (
        PromptTemplate().diagnostic_text(conversation, taxonomy, metadata=metadata)
        == fixture["diagnostic"]["metadata" if metadata else "full"]
    )


@pytest.mark.parametrize("metadata", [False, True])
def test_definition_matches_original_prompt_and_recorded_whitespace(
    reference_inputs: tuple[Conversation, tuple[ErrorMode, ...], dict[str, Any]], metadata: bool
) -> None:
    conversation, taxonomy, fixture = reference_inputs
    mode = next(mode for mode in taxonomy if mode.id == fixture["selected_mode"])
    assert (
        PromptTemplate().mode_text(conversation, fixture["selected_event"], mode, metadata=metadata)
        == fixture["what"]["metadata" if metadata else "full"]
    )
