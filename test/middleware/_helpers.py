# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from typing import Annotated

from ag2 import Context, Inject
from ag2.events import BaseEvent, BuiltinToolCallEvent, BuiltinToolResultEvent, Input
from test._helpers import DurableReasoning


def advance(context: Context) -> str:
    context.variables["step"] = context.variables.get("step", 0) + 1
    return "advanced"


def supplied_status(value: Annotated[Sequence[Input] | Input | None, Inject()]) -> Sequence[Input] | Input | None:
    return value


def web_search_round() -> tuple[BaseEvent, BaseEvent, BaseEvent]:
    call = BuiltinToolCallEvent("web_search", id="ws_1")
    return DurableReasoning("plan"), call, BuiltinToolResultEvent.from_call(call, "ok")
