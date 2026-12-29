# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from test.extensions._helpers import run_sdk_cases


def test_tenki_without_proxy(tmp_path: Path) -> None:
    run_sdk_cases(tmp_path, Path(__file__).parent, env={})
