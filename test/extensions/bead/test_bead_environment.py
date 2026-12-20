# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for BeadEnvironment; the bead SDK is fully mocked."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from ag2.extensions.bead import BeadEnvironment


def _fake_remote() -> SimpleNamespace:
    return SimpleNamespace(
        sandbox_id="sbx-bead",
        commands=SimpleNamespace(run=AsyncMock()),
        files=SimpleNamespace(write=AsyncMock(), remove=AsyncMock(), make_dir=AsyncMock()),
        set_timeout=AsyncMock(),
        is_running=AsyncMock(return_value=True),
        kill=AsyncMock(return_value=True),
    )


@pytest.mark.asyncio
async def test_binds_bead_endpoint_and_explicit_key() -> None:
    remote = _fake_remote()
    with patch("ag2.extensions.bead.sandbox.AsyncSandbox.create", new_callable=AsyncMock) as create:
        create.return_value = remote
        environment = BeadEnvironment(api_key="bead-test-key", template="base")  # pragma: allowlist secret

        async with environment.open():
            pass
        await environment.aclose()

    assert create.await_args.kwargs["api_key"] == "bead-test-key"  # pragma: allowlist secret
    assert create.await_args.kwargs["domain"] == "bead.run"
    assert create.await_args.kwargs["api_url"] == "https://api.bead.run"
    assert create.await_args.kwargs["debug"] is False
    assert create.await_args.args == ("base",)


@pytest.mark.asyncio
async def test_requires_a_bead_key_even_with_an_e2b_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BEAD_API_KEY", raising=False)
    monkeypatch.setenv("E2B_API_KEY", "test-e2b-key")
    environment = BeadEnvironment()
    with (
        patch("ag2.extensions.bead.sandbox.AsyncSandbox.create", new_callable=AsyncMock) as create,
        pytest.raises(ValueError, match="Set BEAD_API_KEY"),
    ):
        async with environment.open():
            pass
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_an_e2b_guest_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEAD_API_KEY", "test-bead-key")
    monkeypatch.setenv("E2B_SANDBOX_URL", "https://example.com")
    with pytest.raises(ValueError, match="Unset E2B_SANDBOX_URL"):
        async with BeadEnvironment().open():
            pass
