# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from contextlib import nullcontext
from sys import argv

from fast_depends.pydantic import PydanticSerializer
from google.genai import Client
from google.genai.types import HttpOptionsDict

from ag2 import MemoryStream
from ag2.context import ConversationContext
from ag2.live.gemini import RealTimeConfig


async def connect(client_version: str | None, http_options: HttpOptionsDict) -> None:
    client_context = Client(http_options={"api_version": client_version}) if client_version else nullcontext()
    with client_context as client:
        config = RealTimeConfig("gemini-3.8-live", client=client, config={"http_options": http_options})
        context = ConversationContext(stream=MemoryStream())
        async with config.session(context, serializer=PydanticSerializer()):
            pass


if __name__ == "__main__":
    asyncio.run(connect(argv[1] or None, json.loads(argv[2])))
