# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""SAFARI: training-free failure localization and error classification."""

from ag2.exceptions import missing_additional_dependency

from .prompt import PromptTemplate
from .readout import localize
from .scorer import safari_failure_attribution
from .trace import TraceConversation, conversation_from_trace
from .types import Conversation, Diagnosis, ErrorMode, Event, GroupScore, Localization, ModeScore, StageUsage

try:
    from .attributor import SAFARIAttributor
except ImportError as e:
    SAFARIAttributor = missing_additional_dependency(  # type: ignore[misc]
        "SAFARIAttributor", 'torch>=2.5,<3" "transformers>=4.57,<6', e
    )

__all__ = (
    "Conversation",
    "Diagnosis",
    "ErrorMode",
    "Event",
    "GroupScore",
    "Localization",
    "ModeScore",
    "PromptTemplate",
    "SAFARIAttributor",
    "StageUsage",
    "TraceConversation",
    "conversation_from_trace",
    "localize",
    "safari_failure_attribution",
)
