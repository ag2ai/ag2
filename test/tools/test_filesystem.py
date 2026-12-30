# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ag2 import Agent, Context, TextInput
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent, ToolResultsEvent
from ag2.exceptions import ToolNotFoundError
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import FilesystemToolkit
from ag2.tools.types import FunctionToolSchema


@pytest.mark.parametrize("exists", [True, False], ids=["file", "missing"])
def test_only_directories_can_be_workspaces(tmp_path: Path, exists: bool) -> None:
    path = tmp_path / "file.txt"
    if exists:
        path.touch()
    with pytest.raises(ValueError, match="is not a directory"):
        FilesystemToolkit(path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("read_only", "expected"),
    [
        (False, ["delete_file", "find_files", "read_file", "update_file", "write_file"]),
        (True, ["find_files", "read_file"]),
    ],
)
async def test_schemas(context: Context, read_only: bool, expected: list[str]) -> None:
    toolkit = FilesystemToolkit(read_only=read_only)
    names = []
    for schema in await toolkit.schemas(context):
        assert isinstance(schema, FunctionToolSchema)
        names.append(schema.function.name)
    assert sorted(names) == expected


@pytest.mark.asyncio
async def test_read_only_does_not_register_write_file(tmp_path: Path) -> None:
    target = tmp_path / "data.txt"
    target.write_text("original")
    call = ToolCallEvent(name="write_file", arguments='{"path":"data.txt","content":"changed"}')
    agent = Agent("reader", config=TestConfig(call, "done"), tools=[FilesystemToolkit(tmp_path, read_only=True)])

    with pytest.raises(ToolNotFoundError, match="write_file"):
        await agent.ask("overwrite it")

    assert target.read_text() == "original"


@pytest.mark.asyncio
@pytest.mark.parametrize("absolute", [False, True], ids=["parent-traversal", "absolute"])
async def test_write_outside_base_dir_blocked(tmp_path: Path, absolute: bool) -> None:
    base = tmp_path / "base"
    base.mkdir()
    target = tmp_path / "outside.txt"
    target.write_text("keep me")
    path = str(target) if absolute else "../outside.txt"
    call = ToolCallEvent(name="write_file", arguments=json.dumps({"path": path, "content": "changed"}))
    agent = Agent("writer", config=TestConfig(call, "done"), tools=[FilesystemToolkit(base)])

    with pytest.raises(PermissionError, match="escapes base directory"):
        await agent.ask("write it")

    assert target.read_text() == "keep me"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["../secret.txt", "../../outside/secret.txt", None], ids=["parent", "ancestor", "absolute"]
)
async def test_escape_error_does_not_reveal_base_dir(tmp_path: Path, path: str | None) -> None:
    base = tmp_path / "workspace" / "base"
    base.mkdir(parents=True)
    (base.parent / "secret.txt").write_text("private")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("private")
    if path is None:
        path = str(outside / "secret.txt")
    call = ToolCallEvent(name="read_file", arguments=json.dumps({"path": path}))
    agent = Agent("reader", config=TestConfig(call, "done"), tools=[FilesystemToolkit(base)])

    with pytest.raises(PermissionError) as exc_info:
        await agent.ask("read it")

    assert str(exc_info.value) == f"Path '{path}' escapes base directory"


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["hello world", "Café — Beberenice ☕ — 例 — émoji 🚀"], ids=["ascii", "utf8"])
async def test_read_file(tmp_path: Path, payload: str) -> None:
    # Use bytes to exercise UTF-8 independently of the host's default encoding.
    (tmp_path / "hello.txt").write_bytes(payload.encode("utf-8"))
    call = ToolCallEvent(name="read_file", arguments='{"path":"./hello.txt"}')
    tracking = TrackingConfig(TestConfig(call, "done"))
    agent = Agent("reader", config=tracking, tools=[FilesystemToolkit(tmp_path)])

    await agent.ask("read it")

    _, follow_up = tracking.calls
    assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, payload)])


@pytest.mark.asyncio
async def test_read_file_raw(tmp_path: Path) -> None:
    binary_content = bytes(range(256))
    (tmp_path / "binary.bin").write_bytes(binary_content)
    call = ToolCallEvent(name="read_file", arguments='{"path":"binary.bin","raw":true}')
    tracking = TrackingConfig(TestConfig(call, "done"))
    agent = Agent("reader", config=tracking, tools=[FilesystemToolkit(tmp_path)])

    await agent.ask("read binary")

    _, follow_up = tracking.calls
    encoded = base64.b64encode(binary_content).decode("ascii")
    assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, encoded)])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("out.txt", "new content"),
        ("sub/dir/file.txt", "nested"),
        ("non_ascii.txt", "Café — Beberenice ☕ — 例 — émoji 🚀"),
    ],
    ids=["new-file", "create-parent-directories", "utf8"],
)
async def test_write_file(tmp_path: Path, path: str, payload: str) -> None:
    call = ToolCallEvent(name="write_file", arguments=json.dumps({"path": path, "content": payload}))
    agent = Agent("writer", config=TestConfig(call, "done"), tools=[FilesystemToolkit(tmp_path)])

    await agent.ask("write it")

    assert (tmp_path / path).read_bytes() == payload.encode("utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("original", "old", "new", "expected"),
    [
        ("foo bar baz", "bar", "qux", "foo qux baz"),
        ("bar bar", "bar", "qux", "qux bar"),
        ("Café old Beberenice", "old", "新", "Café 新 Beberenice"),
        ("", "", "filled", "filled"),
    ],
    ids=["replace", "first-match-only", "utf8", "fill-empty-file"],
)
async def test_update_file(tmp_path: Path, original: str, old: str, new: str, expected: str) -> None:
    target = tmp_path / "data.txt"
    target.write_bytes(original.encode("utf-8"))
    call = ToolCallEvent(
        name="update_file", arguments=json.dumps({"path": "data.txt", "old_content": old, "new_content": new})
    )
    agent = Agent("editor", config=TestConfig(call, "done"), tools=[FilesystemToolkit(tmp_path)])

    await agent.ask("update it")

    assert target.read_bytes() == expected.encode("utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old", "error"), [("", "old_content must not be empty"), ("missing", "old_content not found")]
)
async def test_invalid_update_leaves_file_intact(tmp_path: Path, old: str, error: str) -> None:
    target = tmp_path / "data.txt"
    target.write_text("original", encoding="utf-8")
    call = ToolCallEvent(
        name="update_file", arguments=json.dumps({"path": "data.txt", "old_content": old, "new_content": "unexpected"})
    )
    agent = Agent("editor", config=TestConfig(call, "done"), tools=[FilesystemToolkit(tmp_path)])

    with pytest.raises(ValueError, match=error):
        await agent.ask("update it")

    assert target.read_text(encoding="utf-8") == "original"


def _symlink(link: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError:
        pytest.skip("symlinks are not available")


@pytest.mark.asyncio
class TestDeleteFile:
    @pytest.mark.parametrize("path", ["sub/to_delete.txt", "sub/"])
    async def test_delete_file_or_directory(self, tmp_path: Path, path: str) -> None:
        sub = tmp_path / "sub"
        sub.mkdir()
        target = sub / "to_delete.txt"
        target.write_text("bye")
        call = ToolCallEvent(name="delete_file", arguments=json.dumps({"path": path}))
        agent = Agent("editor", config=TestConfig(call, "done"), tools=[FilesystemToolkit(tmp_path)])

        await agent.ask("delete it")

        assert not target.exists()
        assert sub.exists() == (path != "sub/")

    @pytest.mark.parametrize("outside", [False, True], ids=["inside", "outside"])
    async def test_delete_symlink_to_file_keeps_target(self, tmp_path: Path, outside: bool) -> None:
        base = tmp_path / "base"
        base.mkdir()
        target = (tmp_path if outside else base) / "guide.md"
        target.write_text("keep me")
        link = base / "legacy.md"
        _symlink(link, target)
        call = ToolCallEvent(name="delete_file", arguments='{"path":"legacy.md"}')
        agent = Agent("editor", config=TestConfig(call, "done"), tools=[FilesystemToolkit(base)])

        await agent.ask("delete it")

        assert not link.is_symlink()
        assert target.read_text() == "keep me"

    @pytest.mark.parametrize("path", ["alias", "alias/"])
    async def test_delete_symlink_to_directory_keeps_target(self, tmp_path: Path, path: str) -> None:
        target = tmp_path / "real"
        target.mkdir()
        (target / "data.txt").write_text("keep me")
        link = tmp_path / "alias"
        _symlink(link, target, target_is_directory=True)
        call = ToolCallEvent(name="delete_file", arguments=json.dumps({"path": path}))
        agent = Agent("editor", config=TestConfig(call, "done"), tools=[FilesystemToolkit(tmp_path)])

        await agent.ask("delete it")

        assert not link.is_symlink()
        assert (target / "data.txt").read_text() == "keep me"

    @pytest.mark.parametrize("target_name", ["missing", "../missing"])
    async def test_delete_dangling_symlink(self, tmp_path: Path, target_name: str) -> None:
        base = tmp_path / "base"
        base.mkdir()
        link = base / "link"
        _symlink(link, Path(target_name))
        call = ToolCallEvent(name="delete_file", arguments='{"path":"link"}')
        agent = Agent("editor", config=TestConfig(call, "done"), tools=[FilesystemToolkit(base)])

        await agent.ask("delete it")

        assert not link.is_symlink()

    async def test_delete_symlink_through_escaping_parent_blocked(self, tmp_path: Path) -> None:
        base = tmp_path / "base"
        base.mkdir()
        target = base / "target.txt"
        target.write_text("keep me")
        outside = tmp_path / "outside"
        outside.mkdir()
        link = outside / "link"
        _symlink(link, target)
        _symlink(base / "escape", outside, target_is_directory=True)
        call = ToolCallEvent(name="delete_file", arguments='{"path":"escape/link"}')
        agent = Agent("editor", config=TestConfig(call, "done"), tools=[FilesystemToolkit(base)])

        with pytest.raises(PermissionError, match="escapes base directory"):
            await agent.ask("delete it")

        assert link.is_symlink()
        assert target.read_text() == "keep me"

    @pytest.mark.skipif(sys.platform != "win32", reason="directory junctions are Windows-only")
    async def test_delete_junction_keeps_target(self, tmp_path: Path) -> None:
        target = tmp_path / "real"
        target.mkdir()
        (target / "data.txt").write_text("keep me")
        junction = tmp_path / "alias"
        await asyncio.to_thread(
            subprocess.run, ["cmd", "/c", "mklink", "/J", str(junction), str(target)], check=True, capture_output=True
        )
        call = ToolCallEvent(name="delete_file", arguments='{"path":"alias"}')
        agent = Agent("editor", config=TestConfig(call, "done"), tools=[FilesystemToolkit(tmp_path)])

        await agent.ask("delete it")

        assert not junction.exists()
        assert (target / "data.txt").read_text() == "keep me"

    @pytest.mark.parametrize("path", [".", "", "sub/.."])
    async def test_delete_base_dir_blocked(self, tmp_path: Path, path: str) -> None:
        (tmp_path / "sub").mkdir()
        kept = tmp_path / "kept.txt"
        kept.write_text("keep me")
        call = ToolCallEvent(name="delete_file", arguments=json.dumps({"path": path}))
        agent = Agent("editor", config=TestConfig(call, "done"), tools=[FilesystemToolkit(tmp_path)])

        with pytest.raises(PermissionError, match="base directory itself"):
            await agent.ask("delete it")

        assert kept.read_text() == "keep me"


@pytest.mark.asyncio
class TestFindFiles:
    async def test_search_from_overridden_base_dir(self, tmp_path: Path) -> None:
        (tmp_path / "sub/sub2").mkdir(parents=True)
        for name in ["a.py", "b.txt", "sub/c.py", "sub/d.txt", "sub/sub2/e.py"]:
            (tmp_path / name).touch()
        recursive = ToolCallEvent(name="find_files", arguments='{"pattern":"**/*.py"}')
        direct = ToolCallEvent(name="find_files", arguments='{"pattern":"sub/*"}')
        subtree = ToolCallEvent(name="find_files", arguments='{"pattern":"sub/**"}')
        tracking = TrackingConfig(TestConfig(recursive, direct, subtree, "done"))
        agent = Agent("reader", config=tracking, tools=[FilesystemToolkit().find_files(tmp_path)])

        await agent.ask("find files")

        _, py_files, children, descendants = tracking.calls
        c, d, e = str(Path("sub/c.py")), str(Path("sub/d.txt")), str(Path("sub/sub2/e.py"))
        assert py_files.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(recursive, ["a.py", c, e])])
        assert children.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(direct, [c, d])])
        assert descendants.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(subtree, [c, d, e])])

    @pytest.mark.parametrize(
        ("pattern", "expected"),
        [
            (
                "packages/*/src/**",
                ["packages/api/src/main.py", "packages/api/src/util/helper.py", "packages/web/src/app.py"],
            ),
            ("packages/a?i/src/**", ["packages/api/src/main.py", "packages/api/src/util/helper.py"]),
            (
                "packages/[aw]*/src/**",
                ["packages/api/src/main.py", "packages/api/src/util/helper.py", "packages/web/src/app.py"],
            ),
            (
                "packages/**/src/**",
                [
                    "packages/api/src/main.py",
                    "packages/api/src/util/helper.py",
                    "packages/nested/worker/src/job.py",
                    "packages/web/src/app.py",
                ],
            ),
            (
                "**/src/**",
                [
                    "packages/api/src/main.py",
                    "packages/api/src/util/helper.py",
                    "packages/nested/worker/src/job.py",
                    "packages/web/src/app.py",
                    "src/root.py",
                ],
            ),
        ],
    )
    async def test_recursive_wildcard_prefix(self, tmp_path: Path, pattern: str, expected: list[str]) -> None:
        for name in [
            "packages/api/src/main.py",
            "packages/api/src/util/helper.py",
            "packages/web/src/app.py",
            "packages/nested/worker/src/job.py",
            "packages/api/tests/test_main.py",
            "src/root.py",
        ]:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (tmp_path / "packages/api/src/empty").mkdir()
        call = ToolCallEvent(name="find_files", arguments=json.dumps({"pattern": pattern}))
        tracking = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("reader", config=tracking, tools=[FilesystemToolkit(tmp_path).find_files()])

        await agent.ask("find source files")

        _, follow_up = tracking.calls
        paths = [str(Path(name)) for name in expected]
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, paths)])

    @pytest.mark.parametrize("pattern", ["../**/*", "sub/../../*", None], ids=["parent", "nested", "absolute"])
    async def test_pattern_cannot_escape_base_dir(self, tmp_path: Path, pattern: str | None) -> None:
        base = tmp_path / "base"
        base.mkdir()
        (base / "a.txt").touch()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret")
        if pattern is None:
            pattern = str(outside / "*")
        call = ToolCallEvent(name="find_files", arguments=json.dumps({"pattern": pattern}))
        tracking = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("reader", config=tracking, tools=[FilesystemToolkit(base).find_files()])

        with pytest.raises(PermissionError, match="escapes base directory"):
            await agent.ask("find files")

        _, follow_up = tracking.calls
        results = follow_up.messages[-1]
        assert isinstance(results, ToolResultsEvent)
        [error] = results.results
        assert isinstance(error, ToolErrorEvent)
        [part] = error.result.parts
        assert isinstance(part, TextInput)
        assert "escapes base directory" in part.content
        assert "secret.txt" not in part.content

    @pytest.mark.parametrize(("pattern", "expected"), [("*/*", []), ("*/**", ["link"]), ("link/**", ["link"])])
    @pytest.mark.parametrize("link_back", [False, True], ids=["outside-file", "link-back-into-base"])
    async def test_lists_link_but_not_contents_outside_base_dir(
        self, tmp_path: Path, pattern: str, expected: list[str], link_back: bool
    ) -> None:
        base = tmp_path / "base"
        base.mkdir()
        (base / "a.txt").touch()
        outside = tmp_path / "outside"
        outside.mkdir()
        if link_back:
            _symlink(outside / "link", base / "a.txt")
        else:
            (outside / "secret.txt").write_text("secret")
        _symlink(base / "link", outside, target_is_directory=True)
        call = ToolCallEvent(name="find_files", arguments=json.dumps({"pattern": pattern}))
        tracking = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("reader", config=tracking, tools=[FilesystemToolkit(base).find_files()])

        await agent.ask("find files")

        _, follow_up = tracking.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])

    @pytest.mark.parametrize(
        ("pattern", "expected"),
        [
            ("alias/**", ["alias", "alias/.hidden.txt", "alias/nested/data.txt"]),
            (
                "*/**",
                ["alias", "alias/.hidden.txt", "alias/nested/data.txt", "real/.hidden.txt", "real/nested/data.txt"],
            ),
        ],
    )
    async def test_recursive_pattern_preserves_symlink(self, tmp_path: Path, pattern: str, expected: list[str]) -> None:
        target = tmp_path / "real"
        (target / "nested").mkdir(parents=True)
        (target / ".hidden.txt").touch()
        (target / "nested/data.txt").touch()
        _symlink(tmp_path / "alias", target, target_is_directory=True)
        call = ToolCallEvent(name="find_files", arguments=json.dumps({"pattern": pattern}))
        tracking = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("reader", config=tracking, tools=[FilesystemToolkit(tmp_path).find_files()])

        await agent.ask("find files")

        _, follow_up = tracking.calls
        paths = [str(Path(name)) for name in expected]
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, paths)])

    async def test_lists_symlinks(self, tmp_path: Path) -> None:
        base = tmp_path / "base"
        base.mkdir()
        (base / "a.txt").touch()
        (base / "real").mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        _symlink(base / "file_link", base / "a.txt")
        _symlink(base / "dir_link", base / "real", target_is_directory=True)
        _symlink(base / "dangling", base / "missing")
        _symlink(base / "outside_link", outside, target_is_directory=True)
        call = ToolCallEvent(name="find_files", arguments='{"pattern":"*"}')
        tracking = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("reader", config=tracking, tools=[FilesystemToolkit(base).find_files()])

        await agent.ask("find files")

        _, follow_up = tracking.calls
        expected = ["a.txt", "dangling", "dir_link", "file_link", "outside_link"]
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])
