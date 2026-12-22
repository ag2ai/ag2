# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

from ag2.a2ui._types import JsonObject
from ag2.a2ui.parser import A2UIResponseParser

from ._helpers import PAYLOAD_KEYS


def test_parser_recognizes_exactly_the_server_to_client_payload_keys() -> None:
    parser = A2UIResponseParser(version_string="1.0")
    for key in PAYLOAD_KEYS:
        message: JsonObject = {key: {}}
        parsed = parser.parse(f"<a2ui-json>{json.dumps(message)}</a2ui-json>")
        assert parsed.parse_error is None
        assert parsed.operations == [message]

    rejected = parser.parse("<a2ui-json>{}</a2ui-json>")
    assert rejected.parse_error is not None
    assert rejected.parse_error.endswith(str(sorted(PAYLOAD_KEYS)))
