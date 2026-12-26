# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from ag2 import Context, ToolResult
from ag2.config.openai.events import OpenAIShellCommandChunk, OpenAIShellOutputChunk
from ag2.events import ModelMessage, ModelMessageChunk, TextInput, is_conversational
from ag2.tools.builtin.shell import SHELL_TOOL_NAME
from test.config._helpers import recording

from ._helpers import (
    ask_client,
    calls,
    response,
    results,
    shell_call,
    shell_output,
    streaming_config,
    text_delta,
)


@pytest.mark.asyncio
async def test_shell_increments_are_transient_and_separate_from_assistant_text(context: Context) -> None:
    command = shell_call()
    output = shell_output()
    events = [
        {
            "type": "response.shell_call_command.added",
            "sequence_number": 1,
            "output_index": 0,
            "command_index": 0,
            "command": "",
        },
        {
            "type": "response.shell_call_command.delta",
            "sequence_number": 2,
            "output_index": 0,
            "command_index": 0,
            "delta": "echo ",
        },
        {
            "type": "response.shell_call_command.delta",
            "sequence_number": 3,
            "output_index": 0,
            "command_index": 0,
            "delta": "hi",
        },
        {
            "type": "response.shell_call_command.done",
            "sequence_number": 4,
            "output_index": 0,
            "command_index": 0,
            "command": "echo hi",
        },
        {
            "type": "response.shell_call_command.delta",
            "sequence_number": 5,
            "output_index": 0,
            "command_index": 1,
            "delta": "ls",
        },
        {"type": "response.output_item.done", "sequence_number": 6, "output_index": 0, "item": command},
        {
            "type": "response.shell_call_output_content.delta",
            "sequence_number": 7,
            "output_index": 1,
            "command_index": 0,
            "item_id": "sho_1",
            "delta": {"stdout": "hi\n", "stderr": None},
        },
        {
            "type": "response.shell_call_output_content.delta",
            "sequence_number": 8,
            "output_index": 1,
            "command_index": 1,
            "item_id": "sho_1",
            "delta": {"stdout": None, "stderr": "warning\n"},
        },
        {
            "type": "response.shell_call_output_content.delta",
            "sequence_number": 9,
            "output_index": 1,
            "command_index": 1,
            "item_id": "sho_1",
            "delta": {"stdout": "both\n", "stderr": "at once\n"},
        },
        {"type": "response.output_item.done", "sequence_number": 10, "output_index": 1, "item": output},
        {**text_delta("all done", 11), "output_index": 2},
        {"type": "response.completed", "sequence_number": 12, "response": response(command, output)},
    ]
    captured = recording(context.stream)
    reply = await ask_client(streaming_config(events).create(), context)
    [call] = calls(captured)
    [result] = results(captured)
    assert (call.id, call.name, json.loads(call.arguments)) == (
        "sh_1",
        SHELL_TOOL_NAME,
        {"commands": ["echo hi", "ls"]},
    )
    assert (result.parent_id, result.name) == ("sh_1", SHELL_TOOL_NAME)
    assert result.result == ToolResult(
        TextInput("hi\n"),
        TextInput("warning\n"),
        metadata={"commands": ["echo hi", "ls"], "status": "completed", "outputs": output["output"]},
    )
    assert captured == [
        OpenAIShellCommandChunk("echo ", command_index=0, output_index=0),
        OpenAIShellCommandChunk("hi", command_index=0, output_index=0),
        OpenAIShellCommandChunk("ls", command_index=1, output_index=0),
        call,
        OpenAIShellOutputChunk(command_index=0, output_index=1, item_id="sho_1", stdout="hi\n"),
        OpenAIShellOutputChunk(command_index=1, output_index=1, item_id="sho_1", stderr="warning\n"),
        OpenAIShellOutputChunk(command_index=1, output_index=1, item_id="sho_1", stdout="both\n", stderr="at once\n"),
        result,
        ModelMessageChunk("all done"),
        ModelMessage("all done"),
    ]
    assert reply.message == ModelMessage("all done")
    assert list(await context.stream.history.get_events()) == [call, result]
    assert not any(
        is_conversational(e) for e in captured if isinstance(e, (OpenAIShellCommandChunk, OpenAIShellOutputChunk))
    )
