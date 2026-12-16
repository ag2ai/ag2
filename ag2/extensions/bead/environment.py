# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Configure AG2 sandbox tools to run on bead."""

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from ag2.annotations import Variable
from ag2.extensions.e2b.environment import E2BEnvironment
from ag2.extensions.e2b.sandbox import E2BSandbox
from ag2.tools.builtin._resolve import resolve_variable

if TYPE_CHECKING:
    from ag2.context import ConversationContext


class BeadEnvironment(E2BEnvironment):
    """Sandbox factory backed by bead's E2B-compatible API.

    Bead uses the same sandbox protocol as E2B. This class keeps AG2's E2B
    environment implementation and binds it to bead's public API endpoint.
    BEAD_API_KEY is used when api_key is omitted.
    """

    def __init__(
        self,
        *,
        api_key: "str | Variable | None" = None,  # pragma: allowlist secret
        template: "str | Variable | None" = "base",
        env_vars: "dict[str, str] | Variable | None" = None,
        timeout: float = 60,
        sandbox_timeout: int | None = None,
        workdir: str = "/home/user",
        create_options: dict[str, Any] | None = None,
    ) -> None:
        if api_key is None:
            api_key = os.getenv("BEAD_API_KEY")
        options = dict(create_options or {})
        options.update(domain="bead.run", api_url="https://api.bead.run", debug=False)
        super().__init__(
            api_key=api_key,
            template=template,
            env_vars=env_vars,
            timeout=timeout,
            sandbox_timeout=sandbox_timeout,
            workdir=workdir,
            create_options=options,
        )

    @asynccontextmanager
    async def open(
        self,
        context: "ConversationContext | None" = None,
    ) -> AsyncGenerator[E2BSandbox]:
        """Open the shared E2B-compatible sandbox using only bead credentials."""
        api_key = self._api_key
        if context is not None and isinstance(api_key, Variable):
            api_key = resolve_variable(api_key, context, param_name="api_key")
        if api_key is None or (isinstance(api_key, str) and not api_key.strip()):
            raise ValueError("Set BEAD_API_KEY or pass api_key to BeadEnvironment.")
        if os.getenv("E2B_SANDBOX_URL") and not self._create_options.get("sandbox_url"):
            raise ValueError("Unset E2B_SANDBOX_URL before connecting to bead.")
        async with super().open(context) as sandbox:
            yield sandbox
