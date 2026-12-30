# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from ag2 import Agent
from ag2.a2ui import A2UIAction, A2UIServer
from ag2.a2ui._types import JsonObject, JsonSchema
from ag2.a2ui.transports import RestTransport

from .._helpers import post_jsonl


def function_server(agent: Agent, *actions: A2UIAction, catalog: JsonSchema | None = None) -> A2UIServer:
    """Serve the v1.0 function protocol over REST/JSONL."""
    return A2UIServer(
        agent,
        actions=actions,
        protocol_version="v1.0",
        custom_catalog=catalog,
        transport=RestTransport(encoding="jsonl"),
    )


async def call_agent_function(app: A2UIServer, call: JsonObject, *, call_id: str = "fc-1") -> list[JsonObject]:
    return await post_jsonl(
        app,
        {
            "a2ui": [
                {
                    "version": "1.0",
                    "callAgentFunction": {"surfaceId": "s", "functionCallId": call_id, "callFunction": call},
                }
            ]
        },
    )
