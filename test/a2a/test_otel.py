# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Generator

import grpc.aio
import httpx
import pytest
from a2a import plugins
from a2a.client import ClientCallContext
from a2a.client.transports import ClientTransport, GrpcTransport
from a2a.types import Message, Part, Role, SendMessageRequest, TaskState
from a2a.utils import telemetry as legacy_telemetry
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT, VERSION_HEADER
from dirty_equals import IsPartialDict

pytest.importorskip("opentelemetry.sdk")

from a2a.plugins.otel import OpenTelemetryPlugin
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

from ag2 import Agent
from ag2.a2a import A2AServer
from ag2.a2a.testing import pick_free_port
from ag2.a2a.transports import TransportName
from ag2.middleware import TelemetryMiddleware
from ag2.testing import TestConfig

from ._helpers import HttpTransport


@pytest.fixture()
def telemetry() -> Generator[tuple[TracerProvider, InMemorySpanExporter]]:
    legacy_enabled = legacy_telemetry.otel_enabled
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        yield provider, exporter
    finally:
        # Undo the SDK plugin's process-wide legacy-tracing switch for other tests.
        legacy_telemetry.otel_enabled = legacy_enabled
        provider.shutdown()


async def _send_http(server: A2AServer, transport: HttpTransport, message_id: str) -> None:
    url = "http://test"
    payload: dict[str, object] = {
        "message": {"messageId": message_id, "role": "ROLE_USER", "parts": [{"text": "ping"}]}
    }
    if transport == "jsonrpc":
        app = server.build_jsonrpc(url=url)
        path = "/"
        body = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": payload}
    else:
        app = server.build_rest(url=url)
        path = "/message:send"
        body = payload
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=url) as client:
        response = await client.post(path, json=body, headers={VERSION_HEADER: PROTOCOL_VERSION_CURRENT})
        response.raise_for_status()
    result = response.json()
    if transport == "jsonrpc":
        assert "error" not in result, result
        result = result["result"]
    status = IsPartialDict({"state": "TASK_STATE_COMPLETED"})
    assert result == IsPartialDict({"task": IsPartialDict({"status": status})})


async def _send_grpc(server: A2AServer, message_id: str) -> None:
    bind = f"127.0.0.1:{pick_free_port()}"
    grpc_server = server.build_grpc(bind=bind, grpc_url=f"grpc://{bind}")
    await grpc_server.start()
    try:
        async with grpc.aio.insecure_channel(bind) as channel:
            request = SendMessageRequest(
                message=Message(message_id=message_id, role=Role.ROLE_USER, parts=[Part(text="ping")]),
            )
            transport: ClientTransport = GrpcTransport(channel, agent_card=None)
            response = await transport.send_message(request, context=ClientCallContext(timeout=5.0))
        status = response.task.status
        assert status.state == TaskState.TASK_STATE_COMPLETED
    finally:
        await grpc_server.stop(grace=None)


async def _send(server: A2AServer, transport: TransportName, message_id: str) -> None:
    if transport == "grpc":
        await _send_grpc(server, message_id)
    else:
        await _send_http(server, transport, message_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["jsonrpc", "rest", "grpc"])
async def test_only_opted_in_server_emits_a2a_spans(
    telemetry: tuple[TracerProvider, InMemorySpanExporter], transport: TransportName
) -> None:
    provider, exporter = telemetry
    global_manager = plugins.get_global()
    traced = A2AServer(
        Agent("traced", config=TestConfig("pong")), plugins=[OpenTelemetryPlugin(tracer_provider=provider)]
    )
    plain = A2AServer(Agent("plain", config=TestConfig("pong")))

    await _send(traced, transport, "traced-message")
    [span] = exporter.get_finished_spans()
    assert span.kind is SpanKind.SERVER
    assert span.attributes is not None
    assert span.attributes["a2a.message.id"] == "traced-message"

    await _send(plain, transport, "plain-message")
    assert exporter.get_finished_spans() == (span,)
    assert plugins.get_global() is global_manager


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["jsonrpc", "rest", "grpc"])
async def test_a2a_request_span_parents_agent_turn(
    telemetry: tuple[TracerProvider, InMemorySpanExporter], transport: TransportName
) -> None:
    provider, exporter = telemetry
    agent = Agent("traced", config=TestConfig("pong"), middleware=[TelemetryMiddleware(tracer_provider=provider)])
    server = A2AServer(agent, plugins=[OpenTelemetryPlugin(tracer_provider=provider)])

    await _send(server, transport, "traced-message")

    spans = exporter.get_finished_spans()
    [request_span] = [span for span in spans if span.kind is SpanKind.SERVER]
    [turn_span] = [span for span in spans if (span.attributes or {}).get("ag2.span.type") == "agent"]
    assert turn_span.parent is not None
    assert request_span.context is not None
    assert turn_span.parent.trace_id == request_span.context.trace_id
    assert turn_span.parent.span_id == request_span.context.span_id
