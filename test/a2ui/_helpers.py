# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx

from ag2.a2ui import A2UIServer
from ag2.a2ui._types import A2UIVersion, A2UIWireVersion, JsonObject, JsonSchema
from ag2.a2ui.parser import A2UIResponseParser, A2UIValidationResult
from ag2.a2ui.schema_manager import A2UISchemaManager

# The ``version`` each protocol version's messages carry; v1.0 drops the ``v`` (a2ui-project/a2ui#3726).
WIRE_VERSION: dict[A2UIVersion, A2UIWireVersion] = {"v0.9": "v0.9", "v0.9.1": "v0.9.1", "v1.0": "1.0"}


PAYLOAD_KEYS = (
    "createSurface",
    "updateComponents",
    "updateDataModel",
    "deleteSurface",
    "callRendererFunction",
    "agentFunctionResponse",
)
CATALOG = "https://a2ui.org/specification/v0_9/catalogs/basic/catalog.json"
A2UI_RESPONSE = (
    "Here is your UI.\n<a2ui-json>\n"
    f'[{{"version": "v0.9", "createSurface": {{"surfaceId": "s1", "catalogId": "{CATALOG}"}}}}]\n'
    "</a2ui-json>"
)


def click(name: str, context: JsonObject, *, version: A2UIWireVersion = "v0.9") -> JsonObject:
    return {
        "version": version,
        "action": {
            "name": name,
            "surfaceId": "s1",
            "sourceComponentId": "btn",
            "timestamp": "2026-06-15T00:00:00Z",
            "context": context,
        },
    }


def rest_client(app: A2UIServer) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def post_jsonl(app: A2UIServer, body: JsonObject) -> list[JsonObject]:
    async with rest_client(app) as client:
        response = await client.post("/a2ui", json=body)
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines() if line]


def validating_parser(protocol_version: A2UIVersion, custom_catalog: JsonSchema | None = None) -> A2UIResponseParser:
    """A parser that validates against the protocol version's schemas and the given custom catalog."""
    manager = A2UISchemaManager(protocol_version=protocol_version, custom_catalog=custom_catalog)
    return A2UIResponseParser(
        version_string=manager.version_string,
        server_to_client_schema=manager.server_to_client_schema,
        schema_registry=manager.build_schema_registry(),
    )


def validate_wire_message(parser: A2UIResponseParser, message: JsonObject) -> A2UIValidationResult:
    """Parse the envelope before validating its payload, just as for model output."""
    parsed = parser.parse(f"<a2ui-json>{json.dumps(message)}</a2ui-json>")
    assert parsed.parse_error is None
    assert parsed.operations == [message]
    return parser.validate(parsed.operations)


def update_components(protocol_version: A2UIVersion, *components: JsonObject) -> JsonObject:
    """An ``updateComponents`` message for surface ``s``."""
    return {
        "version": WIRE_VERSION[protocol_version],
        "updateComponents": {"surfaceId": "s", "components": [*components]},
    }
