# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from ag2.testing import Gate


async def create_machine_after_release(gate: Gate, **kwargs: object) -> SimpleNamespace:
    """Simulate a machine creation that is still in flight until the test releases it."""
    await gate.pause()
    return SimpleNamespace(id="m-1", name="ag2-test")
