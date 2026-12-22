# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import ssl
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from ipaddress import ip_address
from pathlib import Path

import pytest
import websockets.asyncio.server
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from google.genai import Client
from google.genai import types as gtypes

HOST = "127.0.0.1"


@dataclass(frozen=True, slots=True)
class Certificate:
    cert_file: Path
    key_file: Path


@pytest.fixture(scope="module")
def certificate(tmp_path_factory: pytest.TempPathFactory) -> Certificate:
    """Generate a self-signed certificate for the SDK's local WSS connection."""
    directory = tmp_path_factory.mktemp("tls")
    cert_file = directory / "cert.pem"
    key_file = directory / "key.pem"
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, HOST)])
    now = datetime.now(UTC)
    cert = (
        x509
        .CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip_address(HOST))]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )
    return Certificate(cert_file, key_file)


class LiveServer:
    """A local Gemini Live endpoint that sends a scripted turn after setup."""

    def __init__(self, certificate: Certificate, *turn: gtypes.LiveServerContent | gtypes.LiveServerMessage) -> None:
        self._certificate = certificate
        self._turn = turn
        self._server: websockets.asyncio.server.Server | None = None
        self._connection: websockets.asyncio.server.ServerConnection | None = None

    async def _handle(self, connection: websockets.asyncio.server.ServerConnection) -> None:
        await connection.recv()  # the session setup
        self._connection = connection
        await self.send(gtypes.LiveServerMessage(setup_complete=gtypes.LiveServerSetupComplete()))
        for message in self._turn:
            await self.send(message)
        await connection.wait_closed()

    async def send(self, message: gtypes.LiveServerContent | gtypes.LiveServerMessage) -> None:
        assert self._connection is not None
        if isinstance(message, gtypes.LiveServerContent):
            message = gtypes.LiveServerMessage(server_content=message)
        await self._connection.send(message.model_dump_json(by_alias=True, exclude_none=True))

    async def receive(self) -> gtypes.LiveClientMessage:
        assert self._connection is not None
        return gtypes.LiveClientMessage.model_validate_json(await self._connection.recv())

    async def disconnect(self, code: int, reason: str) -> None:
        assert self._connection is not None
        await self._connection.close(code, reason)

    async def __aenter__(self) -> "LiveServer":
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(self._certificate.cert_file, self._certificate.key_file)
        self._server = await websockets.asyncio.server.serve(self._handle, HOST, 0, ssl=context)
        return self

    async def __aexit__(self, *exc: object) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    def client(self) -> Client:
        assert self._server is not None
        port = self._server.sockets[0].getsockname()[1]
        return Client(
            api_key="test-key-not-used",
            http_options=gtypes.HttpOptions(
                base_url=f"https://{HOST}:{port}",
                async_client_args={"ssl": ssl.create_default_context(cafile=self._certificate.cert_file)},
            ),
        )
