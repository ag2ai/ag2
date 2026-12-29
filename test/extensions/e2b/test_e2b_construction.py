# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from pathlib import PurePosixPath

import pytest

from ag2.extensions.e2b import E2BEnvironment
from ag2.extensions.e2b.sandbox import E2BSandbox
from ag2.tools import SandboxShellTool
from ag2.tools.sandbox import Sandbox, SandboxFactory, WorkdirAware


class TestEnvironmentConstruction:
    def test_factory_exposes_workdir_and_is_shared_on_copy(self) -> None:
        factory = E2BEnvironment(api_key="dummy")
        assert isinstance(factory, SandboxFactory)
        assert isinstance(factory, WorkdirAware)
        assert deepcopy(factory) is factory
        tool = deepcopy(SandboxShellTool(factory))
        assert isinstance(tool, SandboxShellTool)
        assert tool.workdir == factory.workdir == PurePosixPath("/home/user")

    def test_invalid_arguments_rejected(self) -> None:
        with pytest.raises(ValueError, match="`timeout`"):
            E2BEnvironment(timeout=0)
        with pytest.raises(ValueError, match="`sandbox_timeout`"):
            E2BEnvironment(sandbox_timeout=0)
        with pytest.raises(ValueError, match="api_key"):
            E2BEnvironment(create_options={"api_key": "dummy"})


class TestSandboxConstruction:
    def test_sandbox_contract_and_remote_workdir(self) -> None:
        instance = E2BSandbox()
        assert isinstance(instance, Sandbox)
        assert instance.workdir == PurePosixPath("/home/user")
        assert instance.host_workdir is None
        assert E2BSandbox(workdir="/srv").workdir == PurePosixPath("/srv")
        assert deepcopy(instance) is instance

    def test_invalid_timeouts_rejected(self) -> None:
        with pytest.raises(ValueError, match="`timeout`"):
            E2BSandbox(timeout=0)
        with pytest.raises(ValueError, match="`sandbox_timeout`"):
            E2BSandbox(sandbox_timeout=0)
