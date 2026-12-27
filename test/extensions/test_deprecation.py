# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from test.extensions._helpers import run_module


def test_only_migrated_extensions_warn_at_the_callers_import() -> None:
    stderr = run_module("test.extensions._imports", env={"PYTHONWARNINGS": "always::DeprecationWarning"})
    warnings = [line for line in stderr.splitlines() if "DeprecationWarning: ag2.extensions" in line]
    packages = {
        "boxd": "ag2-extensions[boxd]",
        "compaction_verifier": "ag2-extensions",
        "e2b": "ag2-extensions[e2b]",
        "mi4afa": "ag2-extensions[mi4afa]",
        "monty": "ag2-extensions[monty]",
        "tealtiger": "ag2-extensions",
        "tenki": "ag2-extensions[tenki]",
    }
    caller = Path(__file__).with_name("_imports.py")
    imports = caller.read_text(encoding="utf-8").splitlines()
    assert len(warnings) == len(packages)
    assert warnings == [
        f"{caller}:{number}: DeprecationWarning: ag2.extensions.{name} is deprecated and will be removed in 1.6.0. "
        f'The replacement is ag2_extensions.{name} in "{package}". '
        "See https://github.com/ag2ai/ag2-extensions for availability and installation."
        for name, package in packages.items()
        for number, line in enumerate(imports, 1)
        if line.startswith(f"from ag2.extensions.{name} import ")
    ]
