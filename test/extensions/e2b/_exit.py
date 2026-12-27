# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Leave two sandbox handles for the real synchronous interpreter-exit fallback."""

import asyncio
import sys

from e2b import InvalidArgumentException

from ag2.extensions.e2b import E2BEnvironment
from ag2.extensions.e2b.sandbox import E2BSandbox

from ._helpers import connection_options


async def main(url: str) -> None:
    options = {**connection_options(url), "metadata": {"app": "ag2"}, "secure": True}
    try:
        async with E2BSandbox(create_options={**options, "api_key": "failed-setup"}):
            raise AssertionError("Expected the server to reject the first workdir")
    except InvalidArgumentException:
        pass

    # The parent supplies a dummy E2B_API_KEY in this process only.
    async with E2BEnvironment(create_options=options) as factory, factory.open():
        pass

    async with E2BSandbox(create_options={**options, "api_key": "retry"}):
        pass  # The server rejects the first DELETE.

    unclosed = E2BEnvironment(api_key="unclosed", create_options=options)
    async with unclosed.open():
        pass


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
