# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys


def test_lightweight_api_imports_without_torch_and_model_api_has_install_hint() -> None:
    code = """
import sys
sys.modules["torch"] = None
from ag2.extensions.safari import Conversation, Event, SAFARIAttributor, localize, safari_failure_attribution
c = Conversation.sequential("task", [Event("A", "x")])
assert localize(c, [1], [0]).agent == "A"
try:
    SAFARIAttributor()
except ImportError as error:
    assert 'pip install "torch>=2.5,<3" "transformers>=4.57,<6"' in str(error)
else:
    raise AssertionError("the model API must report its optional dependency")
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stderr
