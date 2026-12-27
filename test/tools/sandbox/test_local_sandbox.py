# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import locale
import sys
from inspect import signature
from pathlib import Path, PurePosixPath

import pytest

from ag2.tools.sandbox import ExecResult, Sandbox
from ag2.tools.sandbox.local import LocalSandbox


@pytest.mark.asyncio
class TestLocalSandboxExec:
    @pytest.mark.parametrize("fd", [1, 2])
    @pytest.mark.parametrize("exit_code", [0, 7])
    async def test_undecodable_output_keeps_text_and_exit_code(self, tmp_path: Path, fd: int, exit_code: int) -> None:
        payload = b"before\x81after\n"
        async with LocalSandbox(tmp_path) as sandbox:
            result = await sandbox.exec([
                sys.executable,
                "-c",
                f"import os; os.write({fd}, {payload!r}); raise SystemExit({exit_code})",
            ])

        assert result == ExecResult(
            output=payload.decode(locale.getpreferredencoding(False), errors="replace").strip(), exit_code=exit_code
        )

    async def test_argv_form_runs_command(self, tmp_path: Path) -> None:
        result = await LocalSandbox(tmp_path).exec([sys.executable, "-c", "print('hi')"])
        assert result == ExecResult(output="hi", exit_code=0)

    async def test_shell_pipeline_via_sh_dash_c(self, tmp_path: Path) -> None:
        result = await LocalSandbox(tmp_path).exec(["sh", "-c", "echo hello && echo world"])
        assert result == ExecResult(output="hello\nworld", exit_code=0)

    async def test_argv_has_no_implicit_shell(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        assert "shell" not in signature(sandbox.exec).parameters
        literal = "hello; echo unexpected > marker.txt"

        result = await sandbox.exec([sys.executable, "-c", "import sys; print(sys.argv[1])", literal])

        assert result == ExecResult(literal, 0)
        assert not (tmp_path / "marker.txt").exists()

    async def test_workdir_is_used_as_cwd(self, tmp_path: Path) -> None:
        (tmp_path / "marker.txt").write_text("hello")
        result = await LocalSandbox(tmp_path).exec(["cat", "marker.txt"])
        assert result == ExecResult(output="hello", exit_code=0)

    async def test_extra_env_vars_are_merged_for_one_call(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path, env_vars={"FOO": "default", "OTHER": "kept"})
        command = ["sh", "-c", "echo $FOO $OTHER"]

        assert await sandbox.exec(command, env={"FOO": "bar"}) == ExecResult("bar kept", 0)
        assert await sandbox.exec(command) == ExecResult("default kept", 0)

    async def test_nonzero_exit_code_preserved(self, tmp_path: Path) -> None:
        result = await LocalSandbox(tmp_path).exec(["sh", "-c", "exit 7"])
        assert result == ExecResult("", 7)

    @pytest.mark.parametrize(("default", "override"), [(0.1, None), (10, 0.1)], ids=["default", "per-call"])
    async def test_timeout_returns_124(self, tmp_path: Path, default: float, override: float | None) -> None:
        sandbox = LocalSandbox(tmp_path, timeout=default)
        result = await sandbox.exec([sys.executable, "-c", "import time; time.sleep(5)"], timeout=override)
        assert result == ExecResult("Command timed out after 0.1s", 124)

    async def test_output_is_truncated_when_too_long(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path, max_output=10)
        result = await sandbox.exec([sys.executable, "-c", "print('x' * 200)"])
        assert result == ExecResult("xxxxxxxxxx\n[truncated: showing first 10 of 200 chars]", 0)

    async def test_command_not_found_returns_127(self, tmp_path: Path) -> None:
        result = await LocalSandbox(tmp_path).exec(["this-command-does-not-exist-xyz"])
        assert result.exit_code == 127
        assert "Command not found" in result.output

    async def test_empty_argv_returns_failure(self, tmp_path: Path) -> None:
        result = await LocalSandbox(tmp_path).exec([])
        assert result == ExecResult(output="", exit_code=2)


class TestLocalSandboxProperties:
    def test_workdir_returns_user_path(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        assert sandbox.workdir == PurePosixPath(tmp_path.resolve().as_posix())
        assert sandbox.host_workdir == tmp_path.resolve()

    def test_workdir_is_created_on_first_use(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "nested" / "dir"
        sandbox = LocalSandbox(nested)
        assert not nested.exists()
        assert sandbox.host_workdir == nested.resolve()
        assert nested.is_dir()

    def test_supported_languages_includes_python_by_default(self) -> None:
        assert "python" in LocalSandbox().supported_languages

    def test_supported_languages_can_be_overridden(self) -> None:
        assert LocalSandbox(languages=("python",)).supported_languages == ("python",)

    def test_satisfies_sandbox_protocol(self, tmp_path: Path) -> None:
        sandbox: Sandbox = LocalSandbox(tmp_path)
        assert isinstance(sandbox, Sandbox)

    @pytest.mark.parametrize("timeout", [0, -1])
    def test_nonpositive_default_timeout_rejected(self, timeout: float) -> None:
        with pytest.raises(ValueError, match="timeout.*must be > 0"):
            LocalSandbox(timeout=timeout)


@pytest.mark.asyncio
class TestLocalSandboxLifecycle:
    async def test_context_manager_owns_automatic_workdir(self) -> None:
        sandbox = LocalSandbox()
        async with sandbox as active:
            assert active is sandbox
            workdir = active.host_workdir
            assert workdir.is_dir()
            assert workdir.name.startswith("ag2_sandbox_")
            assert active.workdir == PurePosixPath(workdir.as_posix())

        assert not workdir.exists()
        with pytest.raises(RuntimeError, match="closed"):
            await sandbox.exec(["echo", "hi"])

    async def test_aclose_is_idempotent_and_blocks_further_operations(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        path = PurePosixPath("note.txt")
        await sandbox.put_file(path, b"original")

        await sandbox.aclose()
        await sandbox.aclose()

        with pytest.raises(RuntimeError, match="closed"):
            await sandbox.exec(["echo", "hi"])
        with pytest.raises(RuntimeError, match="closed"):
            await sandbox.put_file(path, b"replacement")
        with pytest.raises(RuntimeError, match="closed"):
            await sandbox.remove_file(path)
        assert (tmp_path / "note.txt").read_bytes() == b"original"


@pytest.mark.asyncio
class TestLocalSandboxFileIO:
    @pytest.mark.parametrize("path", ["note.txt", "sub/dir/x.txt"])
    async def test_put_file_creates_parents_relative_to_workdir(self, tmp_path: Path, path: str) -> None:
        sandbox = LocalSandbox(tmp_path)
        await sandbox.put_file(PurePosixPath(path), b"hello")
        assert (tmp_path / path).read_bytes() == b"hello"

    @pytest.mark.parametrize("absolute", [True, False], ids=["absolute", "parent-traversal"])
    async def test_file_operations_reject_paths_outside_workdir(self, tmp_path: Path, absolute: bool) -> None:
        target = tmp_path / "outside.txt"
        target.write_bytes(b"keep me")
        sandbox = LocalSandbox(tmp_path / "workspace")
        path = PurePosixPath("/") / target.as_posix() if absolute else PurePosixPath("../outside.txt")
        error = "Absolute" if absolute else "escapes"

        with pytest.raises(ValueError, match=error):
            await sandbox.put_file(path, b"replacement")
        with pytest.raises(ValueError, match=error):
            await sandbox.remove_file(path)

        assert target.read_bytes() == b"keep me"

    async def test_remove_file_deletes(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        await sandbox.put_file(PurePosixPath("temp.txt"), b"x")
        assert (tmp_path / "temp.txt").exists()
        await sandbox.remove_file(PurePosixPath("temp.txt"))
        assert not (tmp_path / "temp.txt").exists()

    async def test_remove_file_missing_is_noop(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        await sandbox.remove_file(PurePosixPath("never_existed.txt"))
        assert not list(tmp_path.iterdir())
