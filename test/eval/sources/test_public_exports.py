# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Check that only SDK-dependent trace operations require OpenTelemetry."""

import subprocess
import sys
import textwrap


def test_importing_ag2_eval_without_the_otel_sdk_still_works() -> None:
    # Subprocess so blocking ``opentelemetry`` cannot leak into the rest of the suite.
    script = textwrap.dedent("""
        import sys

        class Blocker:
            def find_spec(self, name, path=None, target=None):
                if name == "opentelemetry" or name.startswith("opentelemetry."):
                    raise ImportError(f"blocked: {name}")
                return None

        for mod in [m for m in sys.modules if m == "opentelemetry" or m.startswith("opentelemetry.")]:
            del sys.modules[mod]
        sys.meta_path.insert(0, Blocker())

        import ag2.eval

        assert not any(m.startswith("opentelemetry") for m in sys.modules), "SDK leaked onto the import path"
        assert ag2.eval.spans_to_trace([]).events == ()

        try:
            ag2.eval.readable_spans_to_trace([])
        except ImportError as e:
            print(str(e).replace("\\n", " "))
        else:
            print("NO ERROR RAISED")
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)

    assert "opentelemetry.sdk' is not installed" in result.stdout
    assert "pip install ag2[tracing]" in result.stdout
