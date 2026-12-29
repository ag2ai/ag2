# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A renderer talking to an A2UI agent over in-process A2A HTTP."""

from collections.abc import Sequence

from a2a.client import ClientCallInterceptor
from a2a.client.interceptors import AfterArgs, BeforeArgs
from a2a.types import Part, SendMessageRequest, TaskState

from ag2 import Agent
from ag2.a2a import A2AConfig, A2AServer
from ag2.a2a.events import A2ATaskStatusUpdate
from ag2.a2a.mappers import data_part
from ag2.a2a.testing import make_test_client_factory
from ag2.a2ui import A2UIAction
from ag2.a2ui._types import A2UIVersion, JsonObject
from ag2.a2ui.a2a import A2UIAgentExecutor, get_a2ui_data, is_a2ui_part
from ag2.a2ui.constants import A2UI_MIME_TYPE
from ag2.events import BaseEvent
from ag2.hitl import HumanHook
from ag2.stream import MemoryStream


def renderer_part(payload: JsonObject | list[JsonObject]) -> Part:
    """Client data, not the server operations accepted by create_a2ui_parts."""
    part = data_part(payload, media_type=A2UI_MIME_TYPE)
    part.metadata.update({"mimeType": A2UI_MIME_TYPE})
    return part


class MetadataInterceptor(ClientCallInterceptor):
    """Advertise renderer capabilities or data on the outgoing message."""

    def __init__(self, metadata: JsonObject) -> None:
        self.metadata = metadata

    async def before(self, args: BeforeArgs) -> None:
        if isinstance(args.input, SendMessageRequest):
            args.input.message.metadata.update(self.metadata)

    async def after(self, args: AfterArgs) -> None:
        pass


class RendererTurns(ClientCallInterceptor):
    """Send only a renderer envelope on each turn, without the client's empty text part."""

    def __init__(self, *envelopes: JsonObject) -> None:
        self.envelopes = iter(envelopes)

    async def before(self, args: BeforeArgs) -> None:
        if isinstance(args.input, SendMessageRequest):
            parts = args.input.message.parts
            del parts[:]
            parts.append(renderer_part([next(self.envelopes)]))

    async def after(self, args: AfterArgs) -> None:
        pass


def client_for(
    agent: Agent,
    *,
    streaming: bool = False,
    interceptors: Sequence[ClientCallInterceptor] = (),
    hitl_hook: HumanHook | None = None,
    protocol_version: A2UIVersion = "v0.9",
    validate_responses: bool = True,
    actions: Sequence[A2UIAction] = (),
) -> Agent:
    executor = A2UIAgentExecutor(
        agent,
        actions=actions,
        protocol_version=protocol_version,
        validate_responses=validate_responses,
    )
    return Agent(
        "client",
        config=A2AConfig(
            card_url="http://test",
            httpx_client_factory=make_test_client_factory(A2AServer(agent, executor=executor)),
            streaming=streaming,
            interceptors=interceptors,
        ),
        hitl_hook=hitl_hook,
    )


def subscribe_task_stream(stream: MemoryStream) -> tuple[list[list[JsonObject]], list[TaskState]]:
    """The client exposes canonical A2UI DataParts on status updates, not reply.body."""
    payloads: list[list[JsonObject]] = []
    states: list[TaskState] = []

    @stream.subscribe
    async def collect(event: BaseEvent) -> None:
        if not isinstance(event, A2ATaskStatusUpdate):
            return
        states.append(event.state)
        message = event.update.status.message
        if message is not None:
            for part in message.parts:
                if is_a2ui_part(part):
                    payload = get_a2ui_data(part)
                    assert isinstance(payload, list)
                    payloads.append(payload)

    return payloads, states
