# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys


def test_only_migrated_extensions_warn_on_import() -> None:
    # Other tests may already have imported these packages during collection.
    result = subprocess.run(
        [
            sys.executable,
            "-Walways::DeprecationWarning",
            "-c",
            """
from ag2.extensions import daytona, docker, nlip, tools
from ag2.extensions.boxd import BoxdEnvironment
from ag2.extensions.compaction_verifier import CompactionVerifier
from ag2.extensions.e2b import E2BEnvironment
from ag2.extensions.mi4afa import Conversation
from ag2.extensions.monty import MontyEnvironment
from ag2.extensions.tealtiger import TealTigerMiddleware
from ag2.extensions.tenki import TenkiEnvironment
""",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    warnings = [line for line in result.stderr.splitlines() if "DeprecationWarning: ag2.extensions" in line]
    packages = {
        "boxd": "ag2-extensions[boxd]",
        "compaction_verifier": "ag2-extensions",
        "e2b": "ag2-extensions[e2b]",
        "mi4afa": "ag2-extensions[mi4afa]",
        "monty": "ag2-extensions[monty]",
        "tealtiger": "ag2-extensions",
        "tenki": "ag2-extensions[tenki]",
    }
    assert len(warnings) == len(packages)
    for name, package in packages.items():
        [warning] = [line for line in warnings if f"ag2.extensions.{name} " in line]
        assert warning.startswith("<string>:")
        assert "removed in 1.6.0" in warning
        assert f'"{package}"' in warning
        assert f"ag2_extensions.{name}" in warning
