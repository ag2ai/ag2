# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise TinyFish's process-wide integration setting in an isolated interpreter."""

import asyncio
import json
import os

import pytest

pytest.importorskip("tinyfish")
pytest.importorskip("respx")

import respx

from ag2.extensions.tools.search import TinyFishSearchToolkit
from ag2.extensions.tools.search.tinyfish import TinyFishFetchResponse
from ag2.tools import ToolResult

from ._helpers import invoke


async def main() -> None:
    previous = os.environ.get("TF_API_INTEGRATION")
    toolkit = TinyFishSearchToolkit()
    urls = ["https://ag2.ai"]
    with respx.mock as router:
        route = router.post("https://api.fetch.tinyfish.ai/").respond(json={"results": [], "errors": []})
        result = await invoke(toolkit, "tinyfish_fetch", {"urls": urls})
        assert result == ToolResult(TinyFishFetchResponse())
        assert os.environ.get("TF_API_INTEGRATION") == previous

        route.respond(text="invalid JSON")
        with pytest.raises(json.JSONDecodeError):
            await invoke(toolkit, "tinyfish_fetch", {"urls": urls})
        assert os.environ.get("TF_API_INTEGRATION") == previous

        assert route.call_count == 2
        for call in route.calls:
            assert call.request.headers["x-api-key"] == "dummy-env-key"
            body = json.loads(call.request.content)
            # Older SDKs forward the caller's integration setting to Fetch as well as automation runs.
            if "api_integration" in body:
                assert previous is not None and body.pop("api_integration") == previous
            assert body == {"urls": urls}


if __name__ == "__main__":
    asyncio.run(main())
