# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from importlib.util import find_spec
from pathlib import Path

import pytest

if find_spec("daytona") is None:
    pytest.skip("Daytona SDK is not installed", allow_module_level=True)

from dirty_equals import IsPartialDict

from test.extensions._helpers import run_module, run_sdk_cases
from test.extensions.daytona import sdk_env
from test.extensions.daytona._helpers import DaytonaApi
from test.extensions.daytona._helpers import api as api


@pytest.mark.asyncio
async def test_sdk_uses_environment_endpoint_when_url_is_omitted(api: DaytonaApi) -> None:
    # Start the SDK directly so its import and the environment suite don't share one subprocess timeout.
    await asyncio.to_thread(
        run_module, "test.extensions.daytona.daytona_environment", env={**sdk_env(), "DAYTONA_API_URL": api.url}
    )
    assert api.credentials == ["Bearer dummy"]
    assert api.commands == [IsPartialDict({"command": "ls", "timeout": 60})]
    assert api.deletes == ["sb-1"]


@pytest.mark.parametrize("suite", ["environment", "sandbox"])
def test_daytona_sdk(suite: str, tmp_path: Path) -> None:
    run_sdk_cases(tmp_path, Path(__file__).with_name(f"daytona_{suite}.py"), env=sdk_env())
