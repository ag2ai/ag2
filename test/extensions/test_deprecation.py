# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest.mock import Mock

import pytest

from ag2.extensions.tools import search
from test.extensions._helpers import run_module


def test_bundled_extensions_warn_once_at_the_first_import() -> None:
    stderr = run_module("test.extensions._imports", env={"PYTHONWARNINGS": "always::DeprecationWarning"})
    warnings = [line for line in stderr.splitlines() if "DeprecationWarning: ag2.extensions" in line]
    caller = Path(__file__).with_name("_imports.py")
    imports = caller.read_text(encoding="utf-8").splitlines()
    first = next(number for number, line in enumerate(imports, 1) if line.startswith("from ag2.extensions"))
    assert warnings == [
        f"{caller}:{first}: DeprecationWarning: ag2.extensions and all its submodules are deprecated "
        "and will be removed in AG2 1.6.0. Extensions are moving to ag2_extensions in the ag2-extensions package. "
        "See https://docs.ag2.ai/latest/docs/user-guide/extensions/extensions/#migrate-existing-imports "
        "for availability and installation instructions."
    ]


@pytest.mark.parametrize("name", [name for name in search.__all__ if name.endswith("Toolkit")])
def test_search_toolkit_deprecation_points_to_standalone_import(name: str) -> None:
    toolkit = getattr(search, name)
    if isinstance(toolkit, Mock):
        pytest.skip(f"Optional SDK for {name} is not installed")

    assert "1.6.0" in toolkit.__deprecated__
    assert f"ag2_extensions.tools.search.{name}" in toolkit.__deprecated__
