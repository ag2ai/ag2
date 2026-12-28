# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from dirty_equals import IsPartialDict

from ag2 import Context, MemoryStream, TextInput
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent
from ag2.exceptions import SkillNotFoundError
from ag2.tools import SkillsToolkit
from ag2.tools.final import FunctionToolSchema
from ag2.tools.sandbox.local import LocalSandbox
from ag2.tools.skills import LocalRuntime, MemoryRuntime, MemorySkill
from test.tools.sandbox._helpers import RecordingFactory, RecordingSandbox


def _write_script_skill(base: Path, name: str, script_body: str | None = None) -> Path:
    skill_dir = base / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {name}\n---\n# {name}\n")
    if script_body is not None:
        (skill_dir / "scripts").mkdir()
        (skill_dir / "scripts" / "go.sh").write_text(script_body)
    return base


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):  # e.g. Windows without privilege
        pytest.skip("symlinks are not supported on this platform")


@pytest.mark.asyncio
class TestLocalRuntime:
    @pytest.mark.parametrize(
        "shebang",
        [
            "",
            "#!/usr/bin/env python3\n",
            pytest.param(
                "#!/nonexistent/python3\n",
                marks=pytest.mark.skipif(sys.platform != "win32", reason="only Windows ignores the shebang"),
                id="windows-host-interpreter",
            ),
        ],
    )
    async def test_local_python_script_preserves_arguments(
        self, skill_tree: Path, context: Context, shebang: str
    ) -> None:
        script = skill_tree / "react-best-practices" / "scripts" / "hello.py"
        script.write_text(shebang + "import sys\nprint(sys.argv[1])\n", encoding="utf-8")
        runtime = LocalRuntime(dir=skill_tree)

        result = await runtime.execute("react-best-practices", "hello.py", context, args=["hello from Python"])

        assert result == "hello from Python"

    async def test_supplied_sandbox_never_receives_host_interpreter(self, skill_tree: Path, context: Context) -> None:
        sandbox = RecordingSandbox()
        runtime = LocalRuntime(dir=skill_tree, sandbox=RecordingFactory(sandbox))

        await runtime.execute("react-best-practices", "scaffold.py", context)

        assert sandbox.execs == [["sh", "-c", "python3 ./scaffold.py"]]

    async def test_shell_uses_supplied_sandbox_workdir(self, tmp_path: Path) -> None:
        sandbox_dir = tmp_path / "box"
        sandbox_dir.mkdir()
        (sandbox_dir / "marker.txt").write_text("present")
        runtime = LocalRuntime(dir=tmp_path / "skills", sandbox=LocalSandbox(path=sandbox_dir))

        result = await runtime.shell(tmp_path / "unused-scripts-dir").run("cat marker.txt")

        assert result == "present"


async def check_read_responsiveness(root: Path) -> None:
    loop = asyncio.get_running_loop()
    observed: set[str] = set()

    def on_open(event: str, args: tuple[object, ...]) -> None:
        if event != "open" or not isinstance(args[0], str):
            return
        path = Path(args[0])
        if path.name in {"SKILL.md", "guide.md"} and path.is_relative_to(root):
            # Hold the read until the event loop has serviced another callback.
            ready = threading.Event()
            loop.call_soon_threadsafe(ready.set)
            assert ready.wait(5), f"opening {path} blocked the event loop"
            observed.add(path.name)

    sys.addaudithook(on_open)
    context = Context(stream=MemoryStream())
    runtime = LocalRuntime(dir=root)
    assert "React Best Practices" in await runtime.read("react-best-practices", context)
    resource = await runtime.read_resource("react-best-practices", "references/guide.md", context)
    assert "Detailed React guidance." in resource
    assert observed == {"SKILL.md", "guide.md"}


def test_local_reads_keep_the_event_loop_responsive(skill_tree: Path) -> None:
    # Audit hooks cannot be removed, so observe filesystem access in a child process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio, sys; from pathlib import Path; "
            "from test.tools.skills.test_toolkit import check_read_responsiveness; "
            "asyncio.run(check_read_responsiveness(Path(sys.argv[1])))",
            str(skill_tree.resolve()),
        ],
        check=True,
        timeout=30,
    )


@pytest.mark.asyncio
class TestRunSkillScript:
    async def test_routes_to_last_runtime(self, tmp_path: Path, context: Context) -> None:
        glob = _write_script_skill(tmp_path / "global", "dup", "echo GLOBAL\n")
        proj = _write_script_skill(tmp_path / "project", "dup", "echo PROJECT\n")
        run = SkillsToolkit(LocalRuntime(dir=glob), LocalRuntime(dir=proj)).run_skill_script()
        call = ToolCallEvent("run_skill_script", arguments='{"name": "dup", "script": "go.sh"}')

        result = await run(call, context)

        assert result == ToolResultEvent.from_call(call, "PROJECT")

    async def test_falls_through_on_skill_not_found(self, tmp_path: Path, context: Context) -> None:
        glob = _write_script_skill(tmp_path / "global", "only-global", "echo HELLO\n")
        run = SkillsToolkit(glob, tmp_path / "project").run_skill_script()
        call = ToolCallEvent("run_skill_script", arguments='{"name": "only-global", "script": "go.sh"}')

        result = await run(call, context)

        assert result == ToolResultEvent.from_call(call, "HELLO")

    async def test_executes_nested_script(self, tmp_path: Path, context: Context) -> None:
        root = _write_script_skill(tmp_path, "nested-script")
        scripts = root / "nested-script" / "scripts" / "helpers"
        scripts.mkdir(parents=True)
        (scripts / "report.py").write_text('print("NESTED SCRIPT RAN")\n')
        run = SkillsToolkit(root).run_skill_script()
        call = ToolCallEvent("run_skill_script", arguments='{"name": "nested-script", "script": "helpers/report.py"}')

        result = await run(call, context)

        assert result == ToolResultEvent.from_call(call, "NESTED SCRIPT RAN")

    async def test_routes_named_args_to_memory_runtime(self, tmp_path: Path, context: Context) -> None:
        skill = MemorySkill(name="calc", description="Double a number")

        @skill.script
        def double(value: int) -> str:
            return str(2 * value)

        run = SkillsToolkit(MemoryRuntime(skill), LocalRuntime(dir=tmp_path)).run_skill_script()
        call = ToolCallEvent("run_skill_script", arguments='{"name":"calc", "script":"double", "args":{"value":2}}')

        result = await run(call, context)

        assert result == ToolResultEvent.from_call(call, "4")

    @pytest.mark.parametrize("script_args", [None, [], {}, {"value": 2}])
    async def test_unknown_skill(self, tmp_path: Path, context: Context, script_args: object) -> None:
        # Empty catalogs leave the name unconstrained, so the call reaches routing.
        run = SkillsToolkit(MemoryRuntime(), LocalRuntime(dir=tmp_path)).run_skill_script()
        args = json.dumps({"name": "missing", "script": "double", "args": script_args})

        result = await run(ToolCallEvent("run_skill_script", arguments=args), context)

        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, SkillNotFoundError)
        assert "Skill 'missing' not found in any runtime" in str(result.error)

    @pytest.mark.parametrize("script_body", ["echo LOCAL\n", None])
    @pytest.mark.parametrize("script_args", [{}, {"value": 2}])
    async def test_local_script_rejects_named_args_without_falling_through(
        self, tmp_path: Path, context: Context, script_body: str | None, script_args: dict[str, int]
    ) -> None:
        local = _write_script_skill(tmp_path, "dup", script_body)
        skill = MemorySkill(name="dup", description="Fallback must not run")
        calls: list[int] = []

        @skill.script(name="go.sh")
        def fallback(value: int = 0) -> str:
            calls.append(value)
            return "MEMORY"

        run = SkillsToolkit(MemoryRuntime(skill), LocalRuntime(dir=local)).run_skill_script()
        args = json.dumps({"name": "dup", "script": "go.sh", "args": script_args})

        result = await run(ToolCallEvent("run_skill_script", arguments=args), context)

        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, TypeError)
        assert "requires positional string arguments" in str(result.error)
        assert calls == []

    async def test_missing_script_in_owning_runtime_does_not_fall_through(
        self, tmp_path: Path, context: Context
    ) -> None:
        glob = _write_script_skill(tmp_path / "global", "dup", "echo GLOBAL\n")
        proj = _write_script_skill(tmp_path / "project", "dup")
        run = SkillsToolkit(glob, proj).run_skill_script()
        call = ToolCallEvent("run_skill_script", arguments='{"name": "dup", "script": "go.sh"}')

        result = await run(call, context)

        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, FileNotFoundError)
        assert str(result.error) == f"script 'go.sh' not found in {proj / 'dup' / 'scripts'}"

    async def test_rejects_symlinked_script_escape(self, tmp_path: Path, context: Context) -> None:
        root = _write_script_skill(tmp_path / "skills", "evil-skill", "echo SAFE\n")
        outside = tmp_path / "outside.sh"
        outside.write_text("echo OUTSIDE\n")
        _symlink_or_skip(root / "evil-skill" / "scripts" / "evil.sh", outside)
        run = SkillsToolkit(root).run_skill_script()
        call = ToolCallEvent("run_skill_script", arguments='{"name": "evil-skill", "script": "evil.sh"}')

        result = await run(call, context)

        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, FileNotFoundError)
        assert "script 'evil.sh' not found" in str(result.error)

    async def test_executes_in_scripts_dir(self, skill_tree: Path, context: Context) -> None:
        run = SkillsToolkit(skill_tree).run_skill_script()
        call = ToolCallEvent("run_skill_script", arguments='{"name": "react-best-practices", "script": "scaffold.py"}')

        result = await run(call, context)

        assert result == ToolResultEvent.from_call(call, "scaffold")

    async def test_remote_backend_runs_in_active_event_loop(self, skill_tree: Path, context: Context) -> None:
        sandbox = RecordingSandbox()
        runtime = LocalRuntime(dir=skill_tree, sandbox=RecordingFactory(sandbox))
        run = SkillsToolkit(runtime).run_skill_script()
        call = ToolCallEvent("run_skill_script", arguments='{"name": "react-best-practices", "script": "scaffold.py"}')

        result = await run(call, context)

        assert result == ToolResultEvent.from_call(call, "ok")
        assert sandbox.loops == [asyncio.get_running_loop()]


@pytest.mark.asyncio
class TestSkillSchemas:
    async def test_exposes_all_functions(self, skill_tree: Path, context: Context) -> None:
        schemas = await SkillsToolkit(skill_tree).schemas(context)

        names = []
        for schema in schemas:
            assert isinstance(schema, FunctionToolSchema)
            names.append(schema.function.name)
        assert sorted(names) == ["list_skills", "load_skill", "read_skill_resource", "run_skill_script"]

    async def test_run_skill_script_schema(self, skill_tree: Path, context: Context) -> None:
        run = SkillsToolkit(skill_tree).run_skill_script()

        [schema] = await run.schemas(context)

        assert schema.type == "function"
        assert not schema.defer_loading
        assert schema.function.name == "run_skill_script"
        assert schema.function.parameters == IsPartialDict({
            "properties": IsPartialDict({
                "name": IsPartialDict({"type": "string"}),
                "script": IsPartialDict({"type": "string"}),
            }),
            "required": ["name", "script"],
        })

    async def test_name_constrained_to_discovered_skills(self, skill_tree: Path, context: Context) -> None:
        toolkit = SkillsToolkit(skill_tree)

        for tool in (toolkit.load_skill(), toolkit.read_skill_resource(), toolkit.run_skill_script()):
            [schema] = await tool.schemas(context)
            assert schema.function.parameters == IsPartialDict({
                "properties": IsPartialDict({
                    "name": IsPartialDict({"type": "string", "enum": ["markdown-guide", "react-best-practices"]}),
                }),
            })

    async def test_name_falls_back_to_string_when_empty(self, tmp_path: Path, context: Context) -> None:
        toolkit = SkillsToolkit(tmp_path / "empty")

        [schema] = await toolkit.load_skill().schemas(context)

        name = schema.function.parameters["properties"]["name"]
        assert name["type"] == "string"
        assert "enum" not in name
        assert "const" not in name


@pytest.mark.asyncio
async def test_load_skill_wraps_content_with_resources(skill_tree: Path, context: Context) -> None:
    load = SkillsToolkit(skill_tree).load_skill()
    call = ToolCallEvent("load_skill", arguments='{"name": "react-best-practices"}')

    result = await load(call, context)

    assert not isinstance(result, ToolErrorEvent)
    [output] = result.result.parts
    assert isinstance(output, TextInput)
    content = output.content
    assert '<skill_content name="react-best-practices">' in content
    assert "React Best Practices" in content
    assert f"Skill directory: {skill_tree / 'react-best-practices'}" in content
    assert "<file>references/guide.md</file>" in content
    assert "Detailed React guidance." not in content
    assert "<file>scripts/scaffold.py</file>" not in content
    assert "description: Best practices for React development" not in content
    assert "version: 1.2.0" not in content


@pytest.mark.asyncio
class TestReadSkillResource:
    @pytest.mark.parametrize("resource", ["references/guide.md", "alias.md"])
    async def test_reads_resource_inside_skill(self, skill_tree: Path, context: Context, resource: str) -> None:
        if resource == "alias.md":
            skill_dir = skill_tree / "react-best-practices"
            _symlink_or_skip(skill_dir / resource, skill_dir / "references" / "guide.md")
        read = SkillsToolkit(skill_tree).read_skill_resource()
        args = json.dumps({"name": "react-best-practices", "resource": resource})
        call = ToolCallEvent("read_skill_resource", arguments=args)

        result = await read(call, context)

        assert result == ToolResultEvent.from_call(call, "# Guide\nDetailed React guidance.\n")

    @pytest.mark.parametrize("resource", ["../markdown-guide/SKILL.md", "leak.txt", "scripts/scaffold.py"])
    async def test_rejects_non_resources_and_escapes(self, skill_tree: Path, context: Context, resource: str) -> None:
        if resource == "leak.txt":
            secret = skill_tree / "secret.txt"
            secret.write_text("TOP SECRET\n")
            _symlink_or_skip(skill_tree / "react-best-practices" / resource, secret)
        read = SkillsToolkit(skill_tree).read_skill_resource()
        args = json.dumps({"name": "react-best-practices", "resource": resource})

        result = await read(ToolCallEvent("read_skill_resource", arguments=args), context)

        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, FileNotFoundError)
        assert f"resource {resource!r} not found" in str(result.error)
