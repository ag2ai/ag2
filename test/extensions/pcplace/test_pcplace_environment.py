# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for PCPlaceEnvironment; the PC Place client is fully mocked."""

from copy import deepcopy
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ag2 import Context, Variable
from ag2.extensions.pcplace import PCPlaceEnvironment, PCPlaceError
from ag2.extensions.pcplace.sandbox import PCPlaceSandbox
from ag2.tools import SandboxCodeTool, SandboxShellTool
from ag2.tools.sandbox import ExecResult, SandboxFactory, WorkdirAware


def _fake_client(name: str = "ag2-test") -> Any:
    return SimpleNamespace(
        base_url="https://api.pc.place",
        create_pc=AsyncMock(return_value={"name": name, "state": "running"}),
        wait_running=AsyncMock(return_value=None),
        set_internet=AsyncMock(return_value=None),
        exec=AsyncMock(return_value={"stdout": "ok\n", "stderr": "", "exit_code": 0, "timed_out": False}),
        upload_tar=AsyncMock(return_value=None),
        delete_pc=AsyncMock(return_value=None),
        close=AsyncMock(return_value=None),
    )


def _patch_client(*clients: Any) -> Any:
    return patch("ag2.extensions.pcplace.environment.AsyncPCPlace", side_effect=clients)


def test_satisfies_factory_protocol() -> None:
    factory: SandboxFactory = PCPlaceEnvironment(api_key="pcp_test")
    assert isinstance(factory, SandboxFactory)


def test_invalid_arguments_rejected() -> None:
    with pytest.raises(ValueError, match="timeout"):
        PCPlaceEnvironment(timeout=0)
    with pytest.raises(ValueError, match="create_timeout"):
        PCPlaceEnvironment(create_timeout=-1)
    with pytest.raises(ValueError, match="PC name"):
        PCPlaceEnvironment(name="Bad_Name")


def test_declares_its_workdir_to_the_shell_tool() -> None:
    env = PCPlaceEnvironment(api_key="pcp_test", workdir="/home/pc/project")
    assert isinstance(env, WorkdirAware)
    assert env.workdir == PurePosixPath("/home/pc/project")
    assert SandboxShellTool(env).workdir == PurePosixPath("/home/pc/project")


def test_default_workdir_is_the_pc_home() -> None:
    assert SandboxShellTool(PCPlaceEnvironment(api_key="pcp_test")).workdir == PurePosixPath("/home/pc")


def test_code_tool_accepts_the_environment() -> None:
    SandboxCodeTool(PCPlaceEnvironment(api_key="pcp_test"))


def test_deepcopy_returns_self() -> None:
    env = PCPlaceEnvironment(api_key="pcp_test")
    assert deepcopy(env) is env


@pytest.mark.asyncio
class TestOpen:
    async def test_open_yields_a_sandbox_built_from_the_parameters(self) -> None:
        client = _fake_client()
        with _patch_client(client) as client_cls:
            env = PCPlaceEnvironment(
                api_key="pcp_test",
                base_url="https://api.example/",
                size="4gb",
                name="my-box",
                image="my-image",
                env_vars={"A": "1"},
                internet="off",
                timeout=20,
            )
            async with env.open() as sandbox:
                assert isinstance(sandbox, PCPlaceSandbox)
                assert await sandbox.exec(["ls"]) == ExecResult(output="ok", exit_code=0)
            client_cls.assert_called_once_with(api_key="pcp_test", base_url="https://api.example")
            assert client.create_pc.await_args.kwargs == {"name": "my-box", "size": "4gb", "image": "my-image"}
            client.set_internet.assert_awaited_once_with("ag2-test", "off")
            assert client.exec.await_args_list[-1].args[1] == "export A=1; ls; exit $?"
            assert client.exec.await_args_list[-1].kwargs == {"cwd": "/home/pc", "timeout": 20}
            # Leaving the scope keeps the PC; only `aclose` deletes it.
            client.delete_pc.assert_not_awaited()
            await env.aclose()
            client.delete_pc.assert_awaited_once_with("ag2-test")

    async def test_reads_the_key_from_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PCPLACE_API_KEY", "pcp_env")
        monkeypatch.delenv("PCPLACE_BASE_URL", raising=False)
        with _patch_client(_fake_client()) as client_cls:
            async with PCPlaceEnvironment() as env, env.open():
                pass
        client_cls.assert_called_once_with(api_key="pcp_env", base_url="https://api.pc.place")

    async def test_missing_key_raises_before_any_request(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("PCPLACE_API_KEY", raising=False)
        with _patch_client() as client_cls, pytest.raises(PCPlaceError, match="PCPLACE_API_KEY"):
            async with PCPlaceEnvironment().open():
                pass
        client_cls.assert_not_called()

    async def test_same_parameters_reuse_one_pc(self) -> None:
        client = _fake_client()
        with _patch_client(client):
            async with PCPlaceEnvironment(api_key="pcp_test") as env:
                async with env.open() as first:
                    pass
                async with env.open() as second:
                    pass
                assert first is second
        client.create_pc.assert_awaited_once()
        client.delete_pc.assert_awaited_once()

    async def test_variables_resolve_per_context(self) -> None:
        clients = [_fake_client("ag2-a"), _fake_client("ag2-b")]
        with _patch_client(*clients) as client_cls:
            env = PCPlaceEnvironment(api_key=Variable("key"), size=Variable("size"), env_vars=Variable("env"))
            async with env:
                ctx_a = Context(stream=MagicMock(), variables={"key": "pcp_a", "size": "1gb", "env": {"T": "a"}})
                ctx_b = Context(stream=MagicMock(), variables={"key": "pcp_b", "size": "2gb", "env": {"T": "b"}})
                async with env.open(ctx_a) as a:
                    await a.exec(["true"])
                async with env.open(ctx_b) as b:
                    await b.exec(["true"])
                assert a is not b
        assert [c.kwargs["api_key"] for c in client_cls.call_args_list] == ["pcp_a", "pcp_b"]
        assert clients[0].create_pc.await_args.kwargs["size"] == "1gb"
        assert clients[1].create_pc.await_args.kwargs["size"] == "2gb"
        assert clients[1].exec.await_args_list[-1].args[1] == "export T=b; true; exit $?"
        for client in clients:
            client.delete_pc.assert_awaited_once()

    async def test_variable_without_context_raises(self) -> None:
        with _patch_client() as client_cls, pytest.raises(RuntimeError, match="no Context"):
            async with PCPlaceEnvironment(api_key=Variable("key")).open():
                pass
        client_cls.assert_not_called()

    async def test_missing_variable_raises_key_error(self) -> None:
        with _patch_client(), pytest.raises(KeyError):
            async with PCPlaceEnvironment(api_key=Variable("key")).open(Context(stream=MagicMock(), variables={})):
                pass

    async def test_bad_resolved_values_are_refused_before_a_client_exists(self) -> None:
        env = PCPlaceEnvironment(api_key="pcp_test", name=Variable("name"), env_vars=Variable("env"))
        with _patch_client() as client_cls:
            with pytest.raises(ValueError, match="PC name"):
                async with env.open(Context(stream=MagicMock(), variables={"name": "Bad", "env": {}})):
                    pass
            with pytest.raises(ValueError, match="environment variable name"):
                async with env.open(
                    Context(stream=MagicMock(), variables={"name": "ok-name", "env": {"BAD NAME": "x"}})
                ):
                    pass
        client_cls.assert_not_called()

    async def test_failed_delete_is_retried_by_the_next_aclose(self) -> None:
        client = _fake_client()
        client.delete_pc.side_effect = [PCPlaceError("down", status=503), None]
        with _patch_client(client):
            env = PCPlaceEnvironment(api_key="pcp_test")
            async with env.open():
                pass
            await env.aclose()
            assert client.delete_pc.await_count == 1
            await env.aclose()
            assert client.delete_pc.await_count == 2
            await env.aclose()
            assert client.delete_pc.await_count == 2
