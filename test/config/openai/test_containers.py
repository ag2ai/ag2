# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx2
import pytest

from ag2.config.openai import ContainerInfo, ContainerManager, ExpiresAfter

from ._helpers import MockAPI


@pytest.mark.asyncio
@pytest.mark.parametrize("custom", [False, True])
async def test_create_and_delete_container(custom: bool) -> None:
    api = MockAPI(
        httpx2.Response(
            200,
            json={
                "id": "cntr_xyz",
                "created_at": 1700000000,
                "name": "workspace",
                "object": "container",
                "status": "active",
            },
        ),
        httpx2.Response(204),
    )
    async with api.client() as http:
        manager = ContainerManager(api_key="test", http_client=http)
        container = await manager.create(
            name="workspace",
            memory_limit="4g" if custom else None,
            expires_after=ExpiresAfter(minutes=20) if custom else None,
        )
        assert container == ContainerInfo(id="cntr_xyz", name="workspace", status="active")
        await manager.delete(container.id)
    create, delete = api.requests
    assert (create.method, create.url.path) == ("POST", "/v1/containers")
    options = {"memory_limit": "4g", "expires_after": {"anchor": "last_active_at", "minutes": 20}} if custom else {}
    assert json.loads(create.content) == {"name": "workspace", **options}
    assert (delete.method, delete.url.path) == ("DELETE", "/v1/containers/cntr_xyz")
