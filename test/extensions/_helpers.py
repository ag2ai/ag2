# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from xml.etree import ElementTree

import pytest
from coverage import Coverage

from ag2.events import ModelResponse, ToolCallEvent, ToolCallsEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import ModelCall


def lazy_modules() -> list[str]:
    # Freezegun inspects module attributes on entry. Loading lazy SDK models
    # under FakeDatetime can fail schema generation and leave time frozen.
    # Ignoring asyncio (lazy since 3.14) would bypass the clock in its callbacks.
    return [
        name
        for name, module in list(sys.modules.items())
        if module is not None
        and not name.startswith("asyncio")
        and ("__getattr__" in vars(module) or hasattr(type(module), "__getattr__"))
    ]


def requires_tracing() -> pytest.MarkDecorator:
    return pytest.mark.skipif(
        find_spec("opentelemetry") is None or find_spec("opentelemetry.sdk") is None,
        reason="run_agent requires opentelemetry.sdk",
    )


def grpc_needs_isolation() -> bool:
    # gRPC can proxy even a literal loopback address, including on sync cleanup.
    bypass = next((os.environ[key] for key in ("no_grpc_proxy", "no_proxy") if key in os.environ), "")
    return "127.0.0.1" not in bypass.split(",") and any(
        os.getenv(key) for key in ("grpc_proxy", "https_proxy", "http_proxy")
    )


def require_direct_grpc() -> None:
    # Explicit file selections bypass pytest's directory collection hooks.
    if grpc_needs_isolation():
        raise RuntimeError("Run the SDK directory rather than an individual file to isolate gRPC from the proxy")


def assert_tool_round(before: ModelCall, after: ModelCall, call: ToolCallEvent, output: str) -> None:
    calls = ToolCallsEvent([call])
    result = ToolResultEvent.from_call(call, output)
    assert after.messages == (
        *before.messages,
        ModelResponse(tool_calls=calls),
        calls,
        call,
        result,
        ToolResultsEvent([result]),
    )
    actual, batch = after.messages[-2:]
    assert type(actual) is ToolResultEvent and not actual.result.final
    assert isinstance(batch, ToolResultsEvent)
    [batched] = batch.results
    assert type(batched) is ToolResultEvent and not batched.result.final


def run_module(module: str, *args: str, env: Mapping[str, str] | None = None) -> str:
    """Run an import or SDK scenario without inheriting user credentials or proxies."""
    child_env = {"PYTHONUTF8": "1", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1", "GRPC_VERBOSITY": "ERROR"}
    if "SYSTEMROOT" in os.environ:
        child_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    if env:
        child_env.update(env)
    if Coverage.current() is not None:
        # Start before imports and stop after SDK atexit handlers. pytest-cov combines child data.
        child_env["COVERAGE_PROCESS_START"] = str(Path("pyproject.toml").resolve())
        child_env["COVERAGE_FILE"] = f"{os.environ.get('COVERAGE_FILE', '.coverage')}.{uuid4().hex}"
    # SDK imports call Path.home(). Windows needs USERPROFILE even when the
    # interpreter is launched by absolute path. Never expose the user's config.
    with TemporaryDirectory() as home:
        child_env.setdefault("USERPROFILE", home)
        child_env.setdefault("HOME", home)
        result = subprocess.run(
            [sys.executable, "-m", module, *args], env=child_env, capture_output=True, encoding="utf-8", timeout=40
        )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Exception ignored" not in result.stderr, result.stderr
    return result.stderr


def run_sdk_cases(tmp_path: Path, *cases: Path, env: Mapping[str, str]) -> None:
    report = tmp_path / "results.xml"
    run_module("pytest", "-q", "-rs", "-p", "no:cacheprovider", f"--junitxml={report}", *map(str, cases), env=env)
    # A child pytest run that skips some cases still exits successfully.
    skipped = ElementTree.parse(report).findall(".//skipped")
    assert not skipped, [case.get("message") for case in skipped]
