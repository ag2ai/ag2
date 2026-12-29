# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from inspect import isclass, isfunction
from pathlib import Path
from types import ModuleType

import pytest

from ag2.extensions import boxd, compaction_verifier, daytona, docker, e2b, mi4afa, monty, nlip, tealtiger, tenki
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


@pytest.mark.parametrize(
    "extension", [boxd, compaction_verifier, daytona, docker, e2b, mi4afa, monty, nlip, search, tealtiger, tenki]
)
def test_public_classes_and_functions_point_to_standalone_imports(extension: ModuleType) -> None:
    replacement = extension.__name__.replace("ag2.extensions.", "ag2_extensions.")
    for name in extension.__all__:
        obj = getattr(extension, name)
        # PEP 702 doesn't cover constants, type aliases or missing-SDK placeholders.
        if isclass(obj) or isfunction(obj):
            message = getattr(obj, "__deprecated__", "")
            assert f"{replacement}.{name}" in message
            assert "1.6.0" in message
