# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import locale
import shutil
import sys
from pathlib import Path

import pytest

from ag2.tools.code import CodeRunResult
from ag2.tools.sandbox import CodeAdapter, LanguageRunner
from ag2.tools.sandbox.local import LocalSandbox


@pytest.mark.asyncio
class TestCodeAdapterInline:
    async def test_undecodable_stderr_preserves_code_result(self, tmp_path: Path) -> None:
        async with LocalSandbox(tmp_path) as sandbox:
            adapter = CodeAdapter(
                sandbox, languages=("python",), runners={"python": LanguageRunner(inline_argv=(sys.executable, "-c"))}
            )
            result = await adapter.run("import os; os.write(2, b'error: \\x81'); raise SystemExit(7)", "python")

        assert result == CodeRunResult(
            output=b"error: \x81".decode(locale.getpreferredencoding(False), errors="replace"), exit_code=7
        )

    async def test_python_runs_inline(self, tmp_path: Path) -> None:
        # The default runner invokes `python`, even when pytest was launched without activating its venv.
        sandbox = LocalSandbox(tmp_path, env_vars={"PATH": str(Path(sys.executable).parent)})
        adapter = CodeAdapter(sandbox, languages=("python",))
        result = await adapter.run("print(40+2)", "python")
        assert result == CodeRunResult("42", 0)

    @pytest.mark.skipif(sys.platform == "win32", reason="bash is POSIX-only")
    async def test_bash_runs_inline(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        adapter = CodeAdapter(sandbox, languages=("bash",))
        result = await adapter.run("echo hello", "bash")
        assert result == CodeRunResult("hello", 0)


@pytest.mark.asyncio
class TestCodeAdapterFileMode:
    async def test_javascript_via_put_file_when_node_available(self, tmp_path: Path) -> None:
        if shutil.which("node") is None:
            pytest.skip("node not installed")
        sandbox = LocalSandbox(tmp_path)
        adapter = CodeAdapter(sandbox, languages=("python", "javascript"))
        result = await adapter.run("console.log(1+1)", "javascript")
        assert result == CodeRunResult("2", 0)
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("exit_code", [0, 7])
    async def test_file_mode_cleans_up_temp_script(self, tmp_path: Path, exit_code: int) -> None:
        existing = tmp_path / "existing.py"
        existing.write_text("keep me")
        runner = LanguageRunner(file_extension="py", file_runner_argv=(sys.executable,))
        adapter = CodeAdapter(LocalSandbox(tmp_path), languages=("python",), runners={"python": runner})

        result = await adapter.run(f"print('ran'); raise SystemExit({exit_code})", "python")

        assert result == CodeRunResult("ran", exit_code)
        assert list(tmp_path.iterdir()) == [existing]
        assert existing.read_text() == "keep me"


@pytest.mark.asyncio
class TestCodeAdapterLanguages:
    async def test_disabled_language_returns_error(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        adapter = CodeAdapter(sandbox, languages=("python",))
        result = await adapter.run("touch unexpected", "bash")
        assert result == CodeRunResult("Language 'bash' is not enabled. Available: ['python']", 2)
        assert not (tmp_path / "unexpected").exists()

    async def test_custom_runner_overrides_default(self, tmp_path: Path) -> None:
        sandbox = LocalSandbox(tmp_path)
        adapter = CodeAdapter(
            sandbox,
            languages=("python",),
            runners={"python": LanguageRunner(inline_argv=(sys.executable, "-I", "-c"))},
        )
        result = await adapter.run("import sys; print(sys.flags.isolated)", "python")
        assert result == CodeRunResult("1", 0)


def test_supported_languages_property(tmp_path: Path) -> None:
    sandbox = LocalSandbox(tmp_path)
    adapter = CodeAdapter(sandbox, languages=("python", "bash"))
    assert adapter.supported_languages == ("python", "bash")


class TestLanguageRunnerValidation:
    def test_inline_only_is_valid(self) -> None:
        runner = LanguageRunner(inline_argv=("python", "-c"))
        assert runner.inline_argv == ("python", "-c")
        assert runner.file_runner_argv is None

    def test_file_only_is_valid(self) -> None:
        runner = LanguageRunner(file_extension="js", file_runner_argv=("node",))
        assert runner.file_extension == "js"
        assert runner.file_runner_argv == ("node",)
        assert runner.inline_argv is None

    def test_mixed_mode_rejected(self) -> None:
        with pytest.raises(ValueError, match="either inline .* or file-based"):
            LanguageRunner(inline_argv=("python", "-c"), file_extension="py")

    def test_empty_runner_rejected(self) -> None:
        with pytest.raises(ValueError, match="either inline .* or file-based"):
            LanguageRunner()

    def test_partial_file_runner_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires both file_extension and file_runner_argv"):
            LanguageRunner(file_extension="js")
        with pytest.raises(ValueError, match="requires both file_extension and file_runner_argv"):
            LanguageRunner(file_runner_argv=("node",))
