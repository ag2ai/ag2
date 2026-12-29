# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config import OpenAIResponsesConfig
from ag2.config.openai.mappers import extract_skills_for_shell, merge_skills_into_shell_tools, tool_to_responses_api
from ag2.tools.builtin.shell import ContainerAutoEnvironment, ContainerReferenceEnvironment, NetworkPolicy, ShellTool
from ag2.tools.builtin.skills import Skill, SkillsTool
from ag2.tools.builtin.web_search import WebSearchTool
from ag2.tools.schemas import ToolSchema

from .._helpers import MockAPI, ask_client


@pytest.mark.asyncio
async def test_extract_skill_references(context: Context) -> None:
    schemas = await SkillsTool(
        "skill_abc", Skill("skill_def", version="2"), Skill("skill_ghi", version="latest")
    ).schemas(context)
    assert extract_skills_for_shell(schemas) == [
        {"type": "skill_reference", "skill_id": "skill_abc"},
        {"type": "skill_reference", "skill_id": "skill_def", "version": "2"},
        {"type": "skill_reference", "skill_id": "skill_ghi", "version": "latest"},
    ]


@pytest.mark.asyncio
async def test_skills_alone_create_a_hosted_shell(
    context: Context, responses_api: MockAPI, responses_config: OpenAIResponsesConfig
) -> None:
    schemas = await SkillsTool("skill_abc").schemas(context)

    await ask_client(responses_config.create(), context, tools=schemas)

    assert responses_api.body == IsPartialDict({
        "tools": [
            {
                "type": "shell",
                "environment": {
                    "type": "container_auto",
                    "skills": [{"type": "skill_reference", "skill_id": "skill_abc"}],
                },
            }
        ]
    })
    assert "include" not in responses_api.body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("shell", "options"),
    [
        (None, {}),
        (ShellTool(), {}),
        (
            ShellTool(
                environment=ContainerAutoEnvironment(network_policy=NetworkPolicy(allowed_domains=["example.com"]))
            ),
            {"network_policy": {"type": "allowlist", "allowed_domains": ["example.com"]}},
        ),
    ],
    ids=["added", "bare", "allowlist"],
)
async def test_skills_attach_to_one_hosted_shell(
    context: Context,
    responses_api: MockAPI,
    responses_config: OpenAIResponsesConfig,
    shell: ShellTool | None,
    options: dict[str, object],
) -> None:
    schemas: list[ToolSchema] = [*await WebSearchTool().schemas(context)]
    if shell is not None:
        schemas.extend(await shell.schemas(context))
    schemas.extend(await SkillsTool("skill_abc", Skill("skill_def", version="2")).schemas(context))
    await ask_client(responses_config.create(), context, tools=schemas)
    assert responses_api.body == IsPartialDict({
        "tools": [
            {"type": "web_search"},
            {
                "type": "shell",
                "environment": {
                    "type": "container_auto",
                    **options,
                    "skills": [
                        {"type": "skill_reference", "skill_id": "skill_abc"},
                        {"type": "skill_reference", "skill_id": "skill_def", "version": "2"},
                    ],
                },
            },
        ],
        "include": ["web_search_call.action.sources"],
    })


@pytest.mark.asyncio
async def test_skills_reject_existing_container(
    context: Context, responses_api: MockAPI, responses_config: OpenAIResponsesConfig
) -> None:
    shell = ShellTool(environment=ContainerReferenceEnvironment(container_id="cont_1"))
    schemas: list[ToolSchema] = [*await shell.schemas(context)]
    schemas.extend(await SkillsTool("skill_abc").schemas(context))
    with pytest.raises(ValueError, match="ContainerReferenceEnvironment"):
        await ask_client(responses_config.create(), context, tools=schemas)
    assert responses_api.requests == []


@pytest.mark.asyncio
async def test_merge_noop_without_skills(context: Context) -> None:
    [schema] = await ShellTool().schemas(context)
    assert merge_skills_into_shell_tools([tool_to_responses_api(schema)], []) == [{"type": "shell"}]
