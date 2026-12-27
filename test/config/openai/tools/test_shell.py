# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config import OpenAIResponsesConfig
from ag2.config.openai.mappers import tool_to_responses_api
from ag2.events import ModelMessage
from ag2.exceptions import ClientExecutedShellUnsupportedError
from ag2.tools.builtin.shell import (
    ContainerAutoEnvironment,
    ContainerReferenceEnvironment,
    NetworkPolicy,
    ShellTool,
)

from .._helpers import MockAPI, ask_client


@pytest.mark.asyncio
async def test_no_environment(context: Context) -> None:
    tool = ShellTool()

    [schema] = await tool.schemas(context)

    assert tool_to_responses_api(schema) == {"type": "shell"}


@pytest.mark.asyncio
async def test_container_auto(context: Context) -> None:
    tool = ShellTool(environment=ContainerAutoEnvironment())

    [schema] = await tool.schemas(context)

    assert tool_to_responses_api(schema) == {"type": "shell", "environment": {"type": "container_auto"}}


@pytest.mark.asyncio
async def test_container_auto_with_network_policy(context: Context) -> None:
    tool = ShellTool(
        environment=ContainerAutoEnvironment(network_policy=NetworkPolicy(allowed_domains=["example.com"]))
    )

    [schema] = await tool.schemas(context)

    assert tool_to_responses_api(schema) == {
        "type": "shell",
        "environment": {
            "type": "container_auto",
            "network_policy": {"type": "allowlist", "allowed_domains": ["example.com"]},
        },
    }


@pytest.mark.asyncio
async def test_container_reference(context: Context) -> None:
    tool = ShellTool(environment=ContainerReferenceEnvironment(container_id="cntr_xyz"))

    [schema] = await tool.schemas(context)

    assert tool_to_responses_api(schema) == {
        "type": "shell",
        "environment": {"type": "container_reference", "container_id": "cntr_xyz"},
    }


@pytest.mark.asyncio
async def test_a_shell_with_no_environment_is_refused(
    context: Context, responses_api: MockAPI, responses_config: OpenAIResponsesConfig
) -> None:
    [schema] = await ShellTool().schemas(context)

    with pytest.raises(ClientExecutedShellUnsupportedError, match="ContainerAutoEnvironment"):
        await ask_client(responses_config.create(), context, tools=[schema])
    assert responses_api.requests == []


@pytest.mark.asyncio
async def test_a_hosted_shell_reaches_the_request(
    context: Context, responses_api: MockAPI, responses_config: OpenAIResponsesConfig
) -> None:
    [schema] = await ShellTool(environment=ContainerAutoEnvironment()).schemas(context)

    result = await ask_client(responses_config.create(), context, tools=[schema])
    assert result.message == ModelMessage("ok")
    assert responses_api.body == IsPartialDict({
        "tools": [{"type": "shell", "environment": {"type": "container_auto"}}]
    })
