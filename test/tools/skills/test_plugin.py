# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from ag2 import Agent, TextInput
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.exceptions import ToolNotFoundError
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.skills import LocalRuntime, SkillPlugin


@pytest.mark.asyncio
class TestSkillPlugin:
    async def test_injects_catalog_into_prompt(self, skill_tree: Path) -> None:
        tracking = TrackingConfig(TestConfig("done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill_tree)])

        await agent.ask("hi")

        [call] = tracking.calls
        [catalog] = call.prompt
        assert "<available_skills>" in catalog
        assert "<name>react-best-practices</name>" in catalog
        assert "<description>Best practices for React development</description>" in catalog
        assert "<name>markdown-guide</name>" in catalog
        assert "call load_skill(name)" in catalog
        location = skill_tree / "react-best-practices" / "SKILL.md"
        assert f"<location>{location}</location>" in catalog
        assert "Use functional components and hooks." not in catalog

    async def test_empty_skills_contributes_nothing(self, tmp_path: Path) -> None:
        tracking = TrackingConfig(TestConfig("done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(tmp_path / "empty")])

        await agent.ask("hi")

        [call] = tracking.calls
        assert call.prompt == ()
        assert call.tools == ()

    async def test_empty_skills_cannot_be_loaded(self, tmp_path: Path) -> None:
        agent = Agent(
            "a",
            config=TestConfig(ToolCallEvent("load_skill"), "done"),
            plugins=[SkillPlugin(tmp_path / "empty")],
        )

        with pytest.raises(ToolNotFoundError, match="load_skill"):
            await agent.ask("hi")

    async def test_does_not_expose_list_skills_tool(self, skill_tree: Path) -> None:
        agent = Agent("a", config=TestConfig(ToolCallEvent("list_skills"), "done"), plugins=[SkillPlugin(skill_tree)])

        with pytest.raises(ToolNotFoundError, match="list_skills"):
            await agent.ask("hi")

    async def test_load_skill_tool_runs(self, skill_tree: Path) -> None:
        call = ToolCallEvent("load_skill", arguments='{"name": "react-best-practices"}')
        tracking = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill_tree)])

        await agent.ask("hi")

        batch = tracking.calls[1].messages[-1]
        assert isinstance(batch, ToolResultsEvent)
        [result] = batch.results
        assert result.name == call.name
        assert result.parent_id == call.id
        [body] = result.result.parts
        assert isinstance(body, TextInput)
        assert "React Best Practices" in body.content
        assert "Use functional components and hooks." in body.content

    @pytest.mark.parametrize(
        ("missing", "available", "output"),
        [
            (
                "references/guide.md",
                ToolCallEvent("run_skill_script", arguments='{"name":"react-best-practices", "script":"scaffold.py"}'),
                "scaffold",
            ),
            (
                "scripts/scaffold.py",
                ToolCallEvent(
                    "read_skill_resource", arguments='{"name":"react-best-practices", "resource":"references/guide.md"}'
                ),
                "# Guide\nDetailed React guidance.\n",
            ),
        ],
    )
    async def test_only_exposes_tools_for_available_files(
        self, skill_tree: Path, missing: str, available: ToolCallEvent, output: str
    ) -> None:
        (skill_tree / "react-best-practices" / missing).unlink()
        unavailable = "read_skill_resource" if available.name == "run_skill_script" else "run_skill_script"
        tracking = TrackingConfig(TestConfig(available, ToolCallEvent(unavailable), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill_tree)])

        with pytest.raises(ToolNotFoundError, match=unavailable):
            await agent.ask("hi")

        _, available_result, _ = tracking.calls
        assert available_result.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(available, output)])

    async def test_last_runtime_shadows_earlier_on_name_clash(self, tmp_path: Path) -> None:
        for scope in ("global", "project"):
            skill_dir = tmp_path / scope / "dup"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(f"---\nname: dup\ndescription: from {scope}\n---\n# {scope} body\n")
        tracking = TrackingConfig(TestConfig(ToolCallEvent("load_skill", arguments='{"name": "dup"}'), "done"))
        plugin = SkillPlugin(LocalRuntime(dir=tmp_path / "global"), LocalRuntime(dir=tmp_path / "project"))
        agent = Agent("a", config=tracking, plugins=[plugin])

        await agent.ask("hi")

        first, second = tracking.calls
        [catalog] = first.prompt
        assert "<description>from project</description>" in catalog
        assert "from global" not in catalog
        batch = second.messages[-1]
        assert isinstance(batch, ToolResultsEvent)
        [result] = batch.results
        [body] = result.result.parts
        assert isinstance(body, TextInput)
        assert "project body" in body.content
        assert "global body" not in body.content
