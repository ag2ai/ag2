# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the synchronous Tenki fallback at real interpreter shutdown."""

import asyncio
import sys

from ag2.extensions.tenki import TenkiEnvironment


async def main(port: int) -> None:
    url = f"http://127.0.0.1:{port}"
    # The loopback server rejects the first termination, then accepts the next.
    for key in ("tk_retry", "tk_closed"):
        async with TenkiEnvironment(api_key=key, api_url=url) as factory, factory.open():
            pass

    outstanding = TenkiEnvironment(api_key="tk_unclosed", api_url=url)
    async with outstanding.open():
        pass


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1])))
