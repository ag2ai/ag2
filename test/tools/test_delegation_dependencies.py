# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Which database a delegated writer uses when several agents configure one."""

from typing import Annotated

import pytest

from ag2 import Agent, Inject, tool
from ag2.events import ToolCallEvent
from ag2.testing import TestConfig


class Database:
    def __init__(self) -> None:
        self.rows: list[str] = []


@tool
def save_report(db: Annotated[Database, Inject("database")]) -> str:
    """Save the report to the database."""
    db.rows.append("report")
    return "saved"


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "via-editor"])
@pytest.mark.parametrize(
    ("worker_has_db", "request_has_db", "destination"),
    [
        (False, False, "coordinator"),
        (True, False, "writer"),
        (False, True, "request"),
        (True, True, "request"),
    ],
)
async def test_delegated_database_precedence(
    nested: bool, worker_has_db: bool, request_has_db: bool, destination: str
) -> None:
    coordinator_db, writer_db, request_db = Database(), Database(), Database()
    writer = Agent(
        "writer",
        config=TestConfig(ToolCallEvent("save_report"), "Saved."),
        tools=[save_report],
        dependencies={"database": writer_db} if worker_has_db else {},
    )
    delegate = writer.as_tool(description="Writes reports")
    call = ToolCallEvent("task_writer", arguments='{"objective":"Write the report"}')
    if nested:
        editor = Agent("editor", config=TestConfig(call, "Edited."), tools=[delegate])
        delegate = editor.as_tool(description="Edits reports")
        call = ToolCallEvent("task_editor", arguments='{"objective":"Get the report written"}')
    coordinator = Agent(
        "coordinator",
        config=TestConfig(call, "Done."),
        tools=[delegate],
        dependencies={"database": coordinator_db},
    )

    await coordinator.ask("Write the report", dependencies={"database": request_db} if request_has_db else {})

    databases = {"coordinator": coordinator_db, "writer": writer_db, "request": request_db}
    assert {name: db.rows for name, db in databases.items() if db.rows} == {destination: ["report"]}
