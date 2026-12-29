# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from test.extensions._helpers import run_module


def test_loom_without_client() -> None:
    run_module("test.extensions.loom._without_loom")
