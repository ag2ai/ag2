# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Loopback endpoint for the real boxd gRPC client. No commands are executed."""

from base64 import b64encode
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass

import grpc
import grpc.aio
import pytest_asyncio
from dirty_equals import IsOneOf
from google.protobuf import symbol_database
from google.protobuf.json_format import MessageToDict, ParseDict

from ag2.testing import Gate
from test.extensions._helpers import require_direct_grpc


def in_workdir(path: str, command: str, *, env: str = "") -> IsOneOf:
    # boxd 0.3.1 prefixes the command with assignments; later releases export them first.
    assignment = f"{env} " if env else ""
    export = f"export {env}; " if env else ""
    return IsOneOf(f"cd {path} && {assignment}{command}", f"cd {path} || exit; {export}{command}")


def decode(kind: str, data: bytes) -> dict[str, object]:
    # The SDK registers its wire types with protobuf on import, but doesn't
    # export typed server bindings. Use the public protobuf registry instead.
    message = symbol_database.Default().GetSymbol(f"boxd.api.v1.{kind}").FromString(data)
    return MessageToDict(message, preserving_proto_field_name=True)


def encode(kind: str, **fields: object) -> bytes:
    message = symbol_database.Default().GetSymbol(f"boxd.api.v1.{kind}")()
    return ParseDict(fields, message).SerializeToString()


@dataclass(frozen=True)
class Output:
    stdout: bytes = b""
    stderr: bytes = b""
    exit_code: int = 0


class BoxdApi:
    def __init__(self, url: str) -> None:
        self.url = url
        self.region_requests: list[dict[str, object]] = []
        self.creates: list[dict[str, object]] = []
        self.credentials: list[str] = []
        self.reads: list[str] = []
        self.commands: list[dict[str, object]] = []
        self.deadlines: list[float | None] = []
        self.writes: list[dict[str, object]] = []
        self.deletes: list[str] = []
        self.status = "running"
        self.create_gate: Gate | None = None
        self.ready_gate: Gate | None = None
        self.results: list[Output | grpc.StatusCode] = []
        self.delete_errors: list[grpc.StatusCode] = []

    async def regions(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        self.region_requests.append(decode("ListRegionsRequest", request))
        return encode("ListRegionsResponse", this_region="fra", regions=[{"id": "fra", "org_state": "enabled"}])

    async def create(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        options = decode("CreateVmRequest", request)
        self.creates.append(options)
        metadata = dict(context.invocation_metadata() or ())
        self.credentials.append(str(metadata["authorization"]))
        if metadata["authorization"] == "Bearer wrong":
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "API key not recognized")
        vm_id = f"m-{len(self.creates)}"
        if self.create_gate:
            await self.create_gate.pause()
        machine = {"vm_id": vm_id, "name": options.get("name", "ag2-test"), "status": "starting"}
        if "delete_after_secs" in options:
            machine["delete_at_ms"] = 2_000_000_000_000
        return encode("CreateVmResponse", vm_id=vm_id, machine=machine)

    async def get(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        vm_id = str(decode("GetVmRequest", request)["vm_id"])
        self.reads.append(vm_id)
        if self.ready_gate:
            await self.ready_gate.pause()
        return encode("GetVmResponse", vm_id=vm_id, name="ag2-test", status=self.status)

    async def execute(
        self, requests: AsyncIterator[bytes], context: grpc.aio.ServicerContext[bytes, bytes]
    ) -> AsyncGenerator[bytes]:
        [command] = [decode("ExecChunk", chunk) async for chunk in requests]
        self.commands.append(command)
        self.deadlines.append(context.time_remaining())
        # wait_until_ready probes the agent with `true` before the workdir setup.
        if command["command"] == "true" or not self.results:
            yield encode("ExecChunk", exit_code=0)
            return
        result = self.results.pop(0)
        if isinstance(result, grpc.StatusCode):
            await context.abort(result, "agent gone")
        if result.stdout:
            yield encode("ExecChunk", data=b64encode(result.stdout), exit_code=-1)
        if result.stderr:
            yield encode("ExecChunk", data=b64encode(result.stderr), is_stderr=True, exit_code=-1)
        if result.exit_code >= 0:
            yield encode("ExecChunk", exit_code=result.exit_code)

    async def write(self, requests: AsyncIterator[bytes], context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        async for chunk in requests:
            self.writes.append(decode("FsWriteChunk", chunk))
        return encode("FsWriteResponse")

    async def delete(self, request: bytes, context: grpc.aio.ServicerContext[bytes, bytes]) -> bytes:
        self.deletes.append(str(decode("DestroyVmRequest", request)["vm_id"]))
        if self.delete_errors:
            await context.abort(self.delete_errors.pop(0), "delete failed")
        return encode("DestroyVmResponse")


@pytest_asyncio.fixture(name="api")
async def boxd_api() -> AsyncGenerator[BoxdApi]:
    require_direct_grpc()
    server = grpc.aio.server()
    port = server.add_insecure_port("127.0.0.1:0")
    api = BoxdApi(f"http://127.0.0.1:{port}")
    service = grpc.method_handlers_generic_handler(
        "boxd.api.v1.BoxdApi",
        {
            "ListRegions": grpc.unary_unary_rpc_method_handler(api.regions),
            "CreateVm": grpc.unary_unary_rpc_method_handler(api.create),
            "GetVm": grpc.unary_unary_rpc_method_handler(api.get),
            "Exec": grpc.stream_stream_rpc_method_handler(api.execute),
            "FsWrite": grpc.stream_unary_rpc_method_handler(api.write),
            "DestroyVm": grpc.unary_unary_rpc_method_handler(api.delete),
        },
    )
    server.add_generic_rpc_handlers((service,))
    await server.start()
    try:
        yield api
    finally:
        await server.stop(None)
