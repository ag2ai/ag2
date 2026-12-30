# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from test.extensions._helpers import run_module


@pytest.mark.parametrize("dependency", ["torch", "safetensors", "transformers"])
def test_probing_dependency_unavailable(dependency: str) -> None:
    run_module("test.extensions.mi4afa._without_dependency", dependency)
