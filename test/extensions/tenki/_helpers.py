# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Loopback Tenki control and data planes. No commands or files touch the host."""

from base64 import b64decode, b64encode
from collections.abc import AsyncGenerator, AsyncIterator

import grpc
import grpc.aio
import pytest_asyncio
from google.protobuf import symbol_database
from google.protobuf.json_format import MessageToDict, ParseDict

from ag2.testing import Gate
from test.extensions._helpers import require_direct_grpc


def decode(kind: str, data: bytes) -> dict[str, object]:
    # The SDK registers its wire types on import but doesn't export server bindings.
    message = symbol_database.Default().GetSymbol(f"tenki.sandbox.v1.{kind}").FromString(data)
    return MessageToDict(message, preserving_proto_field_name=True)


def encode(kind: str, **fields: object) -> bytes:
    message = symbol_database.Default().GetSymbol(f"tenki.sandbox.v1.{kind}")()
    return ParseDict(fields, message).SerializeToString()


def run_frame(**fields: object) -> bytes:
    return encode("SandboxSessionDataPlaneServiceRunResponse", frame=fields)


class TenkiApi:
    def __init__(self, port: int) -> None:
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.workspaces: tuple[str, ...] = ("workspace-1",)
        self.identities: list[dict[str, object]] = []
        self.creates: list[dict[str, object]] = []
        self.credentials: list[str] = []
        self.waits: list[tuple[str, float | None]] = []
        self.lookups: list[tuple[str, str]] = []
        self.terminations: list[str] = []
        self.commands: list[dict[str, object]] = []
        self.writes: list[dict[str, object]] = []
        self.removes: list[dict[str, object]] = []
        self.creating = False
        self.ready_gate: Gate | None = None
        self.fail_ready = False
        self.fail_close_once = False
        self.stdout = b""
        self.stderr = b""
        self.exit: dict[str, object] = {"exit_code": 0, "reason": "exit"}
        self.run_error: tuple[grpc.StatusCode, str] | None = None
        self.write_error: tuple[grpc.StatusCode, str] | None = None
        self.remove_error: tuple[grpc.StatusCode, str] | None = None

    async def who_am_i(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        self.identities.append(decode("WhoAmIRequest", request))
        return encode("WhoAmIResponse", workspaces=[{"workspace_id": ws} for ws in self.workspaces])

    async def create(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        self.creates.append(decode("CreateSessionRequest", request))
        metadata = dict(context.invocation_metadata() or ())
        self.credentials.append(str(metadata["authorization"]))
        if metadata["authorization"] == "Bearer tk_denied":
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, "workspace access denied")
        state = "SESSION_STATE_CREATING" if self.creating else "SESSION_STATE_RUNNING"
        return encode(
            "CreateSessionResponse",
            session={"id": f"sb-{len(self.creates)}", "state": state},
            data_plane_endpoint=self.url,
            credential={"credential": "dummy-session"},
            route_status="DATA_PLANE_ROUTE_STATUS_VERIFIED",
        )

    async def wait(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> AsyncGenerator[bytes]:
        session_id = str(decode("WaitSessionRequest", request)["session_id"])
        self.waits.append((session_id, context.time_remaining()))
        if self.ready_gate:
            await self.ready_gate.pause()
        if self.fail_ready:
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, "readiness failed")
        yield encode("WaitSessionResponse", session={"id": session_id, "state": "SESSION_STATE_RUNNING"})

    async def get(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        session_id = str(decode("GetSessionRequest", request)["session_id"])
        metadata = dict(context.invocation_metadata() or ())
        self.lookups.append((session_id, str(metadata["authorization"])))
        return encode("GetSessionResponse", session={"id": session_id, "state": "SESSION_STATE_RUNNING"})

    async def terminate(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        session_id = str(decode("TerminateSessionRequest", request)["session_id"])
        self.terminations.append(session_id)
        if self.fail_close_once:
            self.fail_close_once = False
            await context.abort(grpc.StatusCode.UNAVAILABLE, "server unreachable")
        return encode("TerminateSessionResponse", session={"id": session_id, "state": "SESSION_STATE_TERMINATED"})

    async def run(
        self, requests: AsyncIterator[bytes], context: grpc.aio.ServicerContext[bytes, bytes]
    ) -> AsyncGenerator[bytes]:
        message = decode("SandboxSessionDataPlaneServiceRunRequest", await anext(requests))
        frame = message["frame"]
        assert isinstance(frame, dict) and isinstance(frame["start"], dict)
        self.commands.append(frame["start"])
        yield run_frame(started={"pid": 1})
        # The SDK closes stdin after the start acknowledgement. Ending the RPC during
        # that write can replace the intended status with a gRPC Core write error.
        end = decode("SandboxSessionDataPlaneServiceRunRequest", await anext(requests))
        assert end["frame"] == {"stdin_close": True}
        if self.run_error:
            await context.abort(*self.run_error)
        if self.stdout:
            yield run_frame(stdout=b64encode(self.stdout))
        if self.stderr:
            yield run_frame(stderr=b64encode(self.stderr))
        yield run_frame(exit=self.exit)

    async def write(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        body = decode("SandboxSessionDataPlaneServiceWriteFileRequest", request)["request"]
        assert isinstance(body, dict)
        self.writes.append(body)
        if self.write_error:
            await context.abort(*self.write_error)
        size = len(b64decode(body.get("content", "")))
        return encode("SandboxSessionDataPlaneServiceWriteFileResponse", response={"size_bytes": size})

    async def remove(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        body = decode("SandboxSessionDataPlaneServiceRemoveRequest", request)["request"]
        assert isinstance(body, dict)
        self.removes.append(body)
        if self.remove_error:
            await context.abort(*self.remove_error)
        return encode("SandboxSessionDataPlaneServiceRemoveResponse", response={})


@pytest_asyncio.fixture
async def api() -> AsyncGenerator[TenkiApi]:
    require_direct_grpc()
    server = grpc.aio.server()
    api = TenkiApi(server.add_insecure_port("127.0.0.1:0"))
    control = grpc.method_handlers_generic_handler(
        "tenki.sandbox.v1.SandboxService",
        {
            "WhoAmI": grpc.unary_unary_rpc_method_handler(api.who_am_i),
            "CreateSession": grpc.unary_unary_rpc_method_handler(api.create),
            "WaitSession": grpc.unary_stream_rpc_method_handler(api.wait),
            "GetSession": grpc.unary_unary_rpc_method_handler(api.get),
            "TerminateSession": grpc.unary_unary_rpc_method_handler(api.terminate),
        },
    )
    data = grpc.method_handlers_generic_handler(
        "tenki.sandbox.v1.SandboxSessionDataPlaneService",
        {
            "Run": grpc.stream_stream_rpc_method_handler(api.run),
            "WriteFile": grpc.unary_unary_rpc_method_handler(api.write),
            "Remove": grpc.unary_unary_rpc_method_handler(api.remove),
        },
    )
    server.add_generic_rpc_handlers((control, data))
    await server.start()
    try:
        yield api
    finally:
        await server.stop(None)
