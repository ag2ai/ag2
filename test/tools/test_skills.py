# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, Context, MemoryStream
from ag2.events import BuiltinToolCallEvent, ToolResultEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import Skill, SkillsTool
from ag2.tools.builtin.skills import SkillsToolSchema


@pytest.mark.asyncio
async def test_strings_become_skill_objects(context: Context) -> None:
    t = SkillsTool("pptx", "xlsx")

    [schema] = await t.schemas(context)

    assert isinstance(schema, SkillsToolSchema)
    assert schema.type == "skills"
    assert schema.skills == [Skill(id="pptx"), Skill(id="xlsx")]


@pytest.mark.asyncio
async def test_skill_objects_preserved(context: Context) -> None:
    t = SkillsTool(Skill("openai-spreadsheets"), Skill("skill_abc123", version="2"))

    [schema] = await t.schemas(context)

    assert schema.skills == [
        Skill(id="openai-spreadsheets", version=None),
        Skill(id="skill_abc123", version="2"),
    ]


@pytest.mark.asyncio
async def test_mixed_strings_and_skill_objects(context: Context) -> None:
    t = SkillsTool("pptx", Skill("xlsx", version="20251013"))

    [schema] = await t.schemas(context)

    assert schema.skills == [
        Skill(id="pptx", version=None),
        Skill(id="xlsx", version="20251013"),
    ]


@pytest.mark.asyncio
async def test_no_args_produces_empty_skills(context: Context) -> None:
    t = SkillsTool()

    [schema] = await t.schemas(context)

    assert schema.skills == []


@pytest.mark.asyncio
async def test_provider_skill_call_has_no_local_result() -> None:
    stream = MemoryStream()
    results: list[ToolResultEvent] = []
    stream.where(ToolResultEvent).subscribe(results.append)
    tracking = TrackingConfig(TestConfig(BuiltinToolCallEvent(name="skills"), "done"))
    agent = Agent("slides", config=tracking, tools=[SkillsTool("pptx")])

    reply = await agent.ask("Make slides", stream=stream)

    assert reply.body == "done"
    [call] = tracking.calls
    assert call.tools == (SkillsToolSchema(skills=[Skill("pptx")]),)
    assert results == []
