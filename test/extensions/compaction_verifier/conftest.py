# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import pytest_asyncio

from ag2.extensions.compaction_verifier import Boundary, ReplayEnvironment, make_boundary, resumable_cuts

from ._helpers import Sessions, record_trajectory


@pytest.fixture
def sessions() -> Sessions:
    return Sessions()


@pytest.fixture
def environment(sessions: Sessions) -> ReplayEnvironment:
    return ReplayEnvironment(sessions)


@pytest_asyncio.fixture
async def boundary() -> Boundary:
    """Resume after login and the first fetch, with more recorded calls after the cut."""
    events = await record_trajectory(fetches=3)
    return make_boundary(events, resumable_cuts(events)[1])
