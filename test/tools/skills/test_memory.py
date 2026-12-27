# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated
from xml.etree import ElementTree

import pytest
from dirty_equals import IsPartialDict
from pydantic import ValidationError

from ag2 import Agent, Context, Depends, TextInput, Variable
from ag2.events import ToolCallEvent, ToolResultsEvent
from ag2.exceptions import SkillError, SkillNotFoundError, ToolNotFoundError
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.skills import MemoryRuntime, MemorySkill, SkillPlugin


def _call(tool: str, **arguments: object) -> ToolCallEvent:
    return ToolCallEvent(name=tool, arguments=json.dumps(arguments))


def _tool_result(tracking: TrackingConfig, call: int = 1) -> str:
    """Content of the first tool result fed back to the LLM on the *call*-th turn."""
    batch = tracking.calls[call].messages[-1]
    assert isinstance(batch, ToolResultsEvent)
    [result] = batch.results
    [part] = result.result.parts
    assert isinstance(part, TextInput)
    return part.content


@pytest.mark.asyncio
class TestCatalog:
    async def test_memory_skill_listed_in_catalog(self) -> None:
        skill = MemorySkill(name="greeter", description="Greets people", instructions="Say hi")
        tracking = TrackingConfig(TestConfig("done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        [catalog] = tracking.calls[0].prompt
        assert "<name>greeter</name>" in catalog
        assert "<description>Greets people</description>" in catalog
        assert "Say hi" not in catalog

    async def test_load_skill_returns_instructions(self) -> None:
        skill = MemorySkill(name="greeter", description="d", instructions="Say hello warmly.")
        tracking = TrackingConfig(TestConfig(_call("load_skill", name="greeter"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        assert _tool_result(tracking) == '<skill_content name="greeter">\nSay hello warmly.\n</skill_content>'


@pytest.mark.asyncio
class TestDynamicInstructions:
    async def test_callable_body_renders_against_the_live_run(self) -> None:
        # The whole point of an async, context-aware read: the body is produced
        # per read and resolves dependencies like a resource or a script does.
        async def body(region: Annotated[str, Variable("region")]) -> str:
            return f"Deploy to {region}."

        skill = MemorySkill(name="deploy", description="d", instructions=body)
        tracking = TrackingConfig(TestConfig(_call("load_skill", name="deploy"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi", variables={"region": "eu-west-1"})

        assert "Deploy to eu-west-1." in _tool_result(tracking)

    async def test_decorator_registers_the_body(self) -> None:
        skill = MemorySkill(name="greeter", description="d")

        @skill.instructions
        def body() -> str:
            return "Decorated body."

        tracking = TrackingConfig(TestConfig(_call("load_skill", name="greeter"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        assert "Decorated body." in _tool_result(tracking)

    async def test_decorator_overrides_constructor_instructions(self) -> None:
        skill = MemorySkill(name="s", description="d", instructions="static body")

        @skill.instructions
        def body() -> str:
            return "dynamic body"

        tracking = TrackingConfig(TestConfig(_call("load_skill", name="s"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        content = _tool_result(tracking)
        assert "dynamic body" in content
        assert "static body" not in content

    async def test_body_is_rendered_on_every_read(self) -> None:
        calls = 0

        def body() -> str:
            nonlocal calls
            calls += 1
            return f"read #{calls}"

        skill = MemorySkill(name="s", description="d", instructions=body)
        tracking = TrackingConfig(TestConfig(_call("load_skill", name="s"), _call("load_skill", name="s"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        assert "read #1" in _tool_result(tracking, 1)
        assert "read #2" in _tool_result(tracking, 2)

    async def test_callable_body_keeps_resource_and_script_blocks(self) -> None:
        skill = MemorySkill(name="s", description="d", instructions=lambda: "dynamic body")

        @skill.resource
        def roster() -> str:
            return "Alice"

        @skill.script
        def go(text: str) -> str:
            """Do the thing."""
            return text

        tracking = TrackingConfig(TestConfig(_call("load_skill", name="s"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        content = _tool_result(tracking)
        assert "dynamic body" in content
        assert "<file>roster</file>" in content
        assert '<script name="go" description="Do the thing.">' in content


class TestInstructionsRegistration:
    def test_decorator_returns_the_function_unchanged(self) -> None:
        skill = MemorySkill(name="s", description="d")

        def body() -> str:
            return "text"

        assert skill.instructions(body) is body
        assert body() == "text"

    @pytest.mark.asyncio
    async def test_called_decorator_form_registers(self, context: Context) -> None:
        skill = MemorySkill(name="s", description="d")

        @skill.instructions()
        def body() -> str:
            return "text"

        content = await MemoryRuntime(skill).read("s", context)

        assert content == '<skill_content name="s">\ntext\n</skill_content>'

    @pytest.mark.asyncio
    async def test_unapplied_decorator_does_not_replace_existing_instructions(self, context: Context) -> None:
        skill = MemorySkill(name="s", description="d", instructions="original")
        runtime = MemoryRuntime(skill)

        register = skill.instructions(None)

        assert await runtime.read("s", context) == '<skill_content name="s">\noriginal\n</skill_content>'
        register(lambda: "replacement")
        assert await runtime.read("s", context) == '<skill_content name="s">\nreplacement\n</skill_content>'


@pytest.mark.asyncio
class TestScripts:
    @pytest.fixture
    def converter(self) -> MemorySkill:
        skill = MemorySkill(name="conv", description="Unit conversion", instructions="Use convert.")

        @skill.script
        def convert(value: float, factor: float) -> str:
            """Multiply value by factor."""
            return str(value * factor)

        return skill

    async def test_load_skill_embeds_parameters_schema(self, converter: MemorySkill) -> None:
        tracking = TrackingConfig(TestConfig(_call("load_skill", name="conv"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(converter)])

        await agent.ask("hi")

        content = ElementTree.fromstring(_tool_result(tracking))
        [script] = content.findall("scripts/script")
        assert script.attrib == {"name": "convert", "description": "Multiply value by factor."}
        parameters = script.findtext("parameters_schema")
        assert parameters is not None
        assert json.loads(parameters) == IsPartialDict({
            "type": "object",
            "properties": {
                "value": IsPartialDict({"type": "number"}),
                "factor": IsPartialDict({"type": "number"}),
            },
            "required": ["value", "factor"],
        })

    async def test_run_script_serializes_and_coerces_args(self, converter: MemorySkill) -> None:
        # The integer inputs become floats, so the result is 20.0, not 20.
        tracking = TrackingConfig(
            TestConfig(
                _call("run_skill_script", name="conv", script="convert", args={"value": 10, "factor": 2}), "done"
            )
        )
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(converter)])

        await agent.ask("hi")

        assert _tool_result(tracking) == "20.0"

    async def test_run_async_script(self) -> None:
        skill = MemorySkill(name="conv", description="d")

        @skill.script
        async def echo(text: str) -> str:
            return text.upper()

        tracking = TrackingConfig(
            TestConfig(_call("run_skill_script", name="conv", script="echo", args={"text": "hi"}), "done")
        )
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        assert _tool_result(tracking) == "HI"

    async def test_invalid_args_raise_validation_error(self, converter: MemorySkill) -> None:
        call = _call("run_skill_script", name="conv", script="convert", args={"value": "x", "factor": 2})
        agent = Agent("a", config=TestConfig(call, "done"), plugins=[SkillPlugin(converter)])

        with pytest.raises(ValidationError) as error:
            await agent.ask("hi")
        assert error.value.errors() == [IsPartialDict({"loc": ("value",), "input": "x"})]

    async def test_unknown_script_is_not_a_missing_skill(self, context: Context) -> None:
        runtime = MemoryRuntime(MemorySkill(name="conv", description="Unit conversion"))

        with pytest.raises(FileNotFoundError, match="script 'missing' not found in memory skill 'conv'"):
            await runtime.execute("conv", "missing", context)

    async def test_array_args_rejected_for_in_process_script(self, converter: MemorySkill) -> None:
        call = _call("run_skill_script", name="conv", script="convert", args=["10", "2"])
        agent = Agent("a", config=TestConfig(call, "done"), plugins=[SkillPlugin(converter)])

        with pytest.raises(TypeError, match="requires named arguments"):
            await agent.ask("hi")


@pytest.mark.asyncio
class TestNamingDefaults:
    async def test_name_from_function_and_description_from_docstring(self) -> None:
        skill = MemorySkill(name="s", description="d", instructions="body")

        @skill.resource
        def roster() -> str:
            """The current team roster."""
            return "Alice"

        @skill.script
        def analyze(text: str) -> str:
            """Analyze the given text."""
            return text

        tracking = TrackingConfig(TestConfig(_call("load_skill", name="s"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        content = _tool_result(tracking)
        assert "<file>roster</file>" in content  # resource name defaults to the function name
        assert '<script name="analyze" description="Analyze the given text.">' in content

    async def test_explicit_name_and_description_override(self) -> None:
        skill = MemorySkill(name="s", description="d", instructions="body")

        @skill.script(name="run", description="custom")
        def analyze(text: str) -> str:
            """ignored docstring"""
            return text

        tracking = TrackingConfig(TestConfig(_call("load_skill", name="s"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        content = _tool_result(tracking)
        assert '<script name="run" description="custom">' in content
        assert 'name="analyze"' not in content
        assert "ignored docstring" not in content


@pytest.mark.asyncio
class TestResources:
    async def test_read_resource_runs_callable(self) -> None:
        skill = MemorySkill(name="proj", description="d")

        @skill.resource
        async def roster() -> str:
            return "Alice, Bob"

        tracking = TrackingConfig(TestConfig(_call("read_skill_resource", name="proj", resource="roster"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        assert _tool_result(tracking) == "Alice, Bob"

    async def test_unknown_resource_is_not_a_missing_skill(self, context: Context) -> None:
        runtime = MemoryRuntime(MemorySkill(name="proj", description="Project resources"))

        with pytest.raises(FileNotFoundError, match="resource 'missing' not found in memory skill 'proj'"):
            await runtime.read_resource("proj", "missing", context)

    async def test_resource_listed_in_loaded_content(self) -> None:
        skill = MemorySkill(name="proj", description="d", instructions="body")

        @skill.resource
        def roster() -> str:
            return "x"

        tracking = TrackingConfig(TestConfig(_call("load_skill", name="proj"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi")

        assert "<file>roster</file>" in _tool_result(tracking)


@pytest.mark.asyncio
class TestDependencyInjection:
    async def test_script_resolves_variable(self) -> None:
        skill = MemorySkill(name="s", description="d")

        @skill.script
        def greet(value: int, who: Annotated[str, Variable("who")]) -> str:
            return f"{who}:{value}"

        tracking = TrackingConfig(
            TestConfig(_call("run_skill_script", name="s", script="greet", args={"value": 1}), "done")
        )
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi", variables={"who": "Ada"})

        assert _tool_result(tracking) == "Ada:1"

    async def test_script_receives_context(self) -> None:
        skill = MemorySkill(name="s", description="d")

        @skill.script
        def peek(ctx: Context) -> str:
            value = ctx.variables["k"]
            assert isinstance(value, str)
            return value

        tracking = TrackingConfig(TestConfig(_call("run_skill_script", name="s", script="peek"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi", variables={"k": "v"})

        assert _tool_result(tracking) == "v"

    async def test_resource_resolves_variable(self) -> None:
        skill = MemorySkill(name="s", description="d")

        @skill.resource
        def where(region: Annotated[str, Variable("region")]) -> str:
            return region

        tracking = TrackingConfig(TestConfig(_call("read_skill_resource", name="s", resource="where"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])

        await agent.ask("hi", variables={"region": "eu-west-1"})

        assert _tool_result(tracking) == "eu-west-1"

    async def test_script_resolves_depends_via_agent_provider(self) -> None:
        # The agent's dependency provider flows through context.dependency_provider,
        # so a script's `Depends` resolves (and overrides apply) like a tool's.
        def dep1() -> str:
            raise ValueError("not overridden")

        def dep2() -> str:
            return "from-provider"

        skill = MemorySkill(name="s", description="d")

        @skill.script
        def use(dep: Annotated[str, Depends(dep1)]) -> str:
            return dep

        tracking = TrackingConfig(TestConfig(_call("run_skill_script", name="s", script="use"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(skill)])
        agent.dependency_provider.override(dep1, dep2)

        await agent.ask("hi")

        assert _tool_result(tracking) == "from-provider"


@pytest.mark.asyncio
class TestComposition:
    async def test_loose_memory_skills_compose(self) -> None:
        a = MemorySkill(name="a", description="skill a")
        b = MemorySkill(name="b", description="skill b")
        tracking = TrackingConfig(TestConfig("done"))
        agent = Agent("x", config=tracking, plugins=[SkillPlugin(a, b)])

        await agent.ask("hi")

        [catalog] = tracking.calls[0].prompt
        assert "<name>a</name>" in catalog
        assert "<name>b</name>" in catalog

    async def test_grouping_into_runtimes_is_equivalent(self) -> None:
        # Flat, one-runtime-each, and grouped all yield the same catalog.
        a = MemorySkill(name="a", description="d")
        b = MemorySkill(name="b", description="d2")
        flat = SkillPlugin(a, b)
        wrapped = SkillPlugin(MemoryRuntime(a), MemoryRuntime(b))
        grouped = SkillPlugin(MemoryRuntime(a, b))

        catalogs = []
        for plugin in (flat, wrapped, grouped):
            tracking = TrackingConfig(TestConfig("done"))
            await Agent("x", config=tracking, plugins=[plugin]).ask("hi")
            [catalog] = tracking.calls[0].prompt
            catalogs.append(catalog)

        assert catalogs[0] == catalogs[1] == catalogs[2]
        assert "<name>a</name>" in catalogs[0]
        assert "<name>b</name>" in catalogs[0]

    async def test_memory_skill_shadows_local_when_declared_last(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "dup"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: dup\ndescription: local\n---\n# local body\n")
        mem = MemorySkill(name="dup", description="memory", instructions="memory body")

        tracking = TrackingConfig(TestConfig(_call("load_skill", name="dup"), "done"))
        agent = Agent("a", config=tracking, plugins=[SkillPlugin(tmp_path, mem)])

        await agent.ask("hi")

        [catalog] = tracking.calls[0].prompt
        assert "<description>memory</description>" in catalog
        assert "<description>local</description>" not in catalog
        assert _tool_result(tracking) == '<skill_content name="dup">\nmemory body\n</skill_content>'

    async def test_script_tool_gated_out_when_no_scripts(self) -> None:
        skill = MemorySkill(name="s", description="d", instructions="body")
        agent = Agent(
            "a", config=TestConfig(ToolCallEvent(name="run_skill_script"), "done"), plugins=[SkillPlugin(skill)]
        )

        with pytest.raises(ToolNotFoundError, match="run_skill_script"):
            await agent.ask("hi")

    async def test_resource_tool_gated_out_when_no_resources(self) -> None:
        skill = MemorySkill(name="s", description="d")

        @skill.script
        def go() -> str:
            return "ok"

        agent = Agent(
            "a", config=TestConfig(ToolCallEvent(name="read_skill_resource"), "done"), plugins=[SkillPlugin(skill)]
        )

        with pytest.raises(ToolNotFoundError, match="read_skill_resource"):
            await agent.ask("hi")


@pytest.mark.asyncio
class TestCallableRaisesSkillNotFound:
    # SkillNotFoundError is the toolkit chain's "this runtime does not own the
    # skill" signal, so one raised by a user callable must not look like one.
    @pytest.mark.parametrize(
        ("part", "read"),
        [
            ("the body", lambda rt, ctx: rt.read("s", ctx)),
            ("resource 'res'", lambda rt, ctx: rt.read_resource("s", "res", ctx)),
            ("script 'run'", lambda rt, ctx: rt.execute("s", "run", ctx)),
        ],
    )
    async def test_re_raised_as_skill_error(
        self, context: Context, part: str, read: Callable[[MemoryRuntime, Context], Awaitable[str]]
    ) -> None:
        def raiser() -> str:
            raise SkillNotFoundError("the callable's own lookup failed")

        skill = MemorySkill(name="s", description="d", instructions=raiser)
        skill.resource(name="res")(raiser)
        skill.script(name="run")(raiser)

        with pytest.raises(SkillError) as exc_info:
            await read(MemoryRuntime(skill), context)

        assert not isinstance(exc_info.value, SkillNotFoundError)
        assert isinstance(exc_info.value.__cause__, SkillNotFoundError)
        assert f"{part} of skill 's'" in str(exc_info.value)

    async def test_chain_reports_the_body_not_a_routing_miss(self) -> None:
        # Routing tries the last runtime first, so the failing body is reached
        # only after a genuine miss — the shape that used to swallow it.
        def raiser() -> str:
            raise SkillNotFoundError("the body's own lookup failed")

        broken = MemorySkill(name="broken", description="d", instructions=raiser)
        other = MemorySkill(name="other", description="d", instructions="fine")
        config = TestConfig(_call("load_skill", name="broken"), "done")
        agent = Agent("a", config=config, plugins=[SkillPlugin(MemoryRuntime(broken), MemoryRuntime(other))])

        with pytest.raises(SkillError, match="the body of skill 'broken'") as exc_info:
            await agent.ask("hi")

        assert "not found in any runtime" not in str(exc_info.value)


class TestMemoryRuntimeReadOnly:
    # The read-only contract is not reachable through Agent — it is exercised only
    # by the skill install flow (SkillSearchToolkit), so these stay direct.
    def test_cleanup_is_false(self) -> None:
        assert MemoryRuntime(MemorySkill(name="a", description="d")).cleanup is False

    def test_ensure_storage_is_noop(self) -> None:
        skill = MemorySkill(name="a", description="d")
        runtime = MemoryRuntime(skill)

        runtime.ensure_storage()

        assert runtime.skills == [skill.descriptor]

    def test_install_raises(self, tmp_path: Path) -> None:
        runtime = MemoryRuntime(MemorySkill(name="a", description="d"))
        with pytest.raises(NotImplementedError, match="MemoryRuntime is read-only"):
            runtime.install(tmp_path, "a")

    def test_remove_raises(self) -> None:
        skill = MemorySkill(name="a", description="d")
        runtime = MemoryRuntime(skill)
        with pytest.raises(NotImplementedError, match="MemoryRuntime is read-only"):
            runtime.remove("a")
        assert runtime.skills == [skill.descriptor]

    def test_lock_dir_raises(self) -> None:
        with pytest.raises(NotImplementedError, match="MemoryRuntime is read-only"):
            _ = MemoryRuntime(MemorySkill(name="a", description="d")).lock_dir
