# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx
import pytest
from dirty_equals import IsPartialDict
from mcp.server.transport_security import TransportSecuritySettings

from ag2.mcp import MCPServer, TransportConfig
from ag2.mcp.security import AccessToken, Requirement, oauth2_scheme, require
from ag2.mcp.testing import serve

from ._helpers import JSON_HEADERS, greeter, initialize_request

_INIT = initialize_request()
_BEARER = {"Authorization": "Bearer good-token"}


class _StaticVerifier:
    """Bring-your-own TokenVerifier accepting one token with fixed scopes."""

    def __init__(self, resource: str | None = None) -> None:
        self._resource = resource

    async def verify_token(self, token: str) -> AccessToken | None:
        if token != "good-token":
            return None
        return AccessToken(token=token, client_id="demo-client", scopes=["mcp.read"], resource=self._resource)


def _security(*, required_scopes: list[str] | None = None, token_resource: str | None = None) -> Requirement:
    return require(
        oauth2_scheme(url="https://auth.example.com"),
        resource_url="http://test/mcp",
        verifier=_StaticVerifier(token_resource),
        required_scopes=required_scopes or [],
        resource_name="AG2 demo",
    )


def _app(*, required_scopes: list[str] | None = None, json_response: bool = False) -> MCPServer:
    return MCPServer(greeter(), security=_security(required_scopes=required_scopes), json_response=json_response)


def _client(app: MCPServer) -> httpx.AsyncClient:
    """An HTTP client bound to ``app`` without driving its lifespan.

    The auth layer answers before the session manager is reached, so unlike
    :func:`~ag2.mcp.testing.serve` the app need not be started.
    """
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


class TestSecurityBuilders:
    def test_to_metadata(self) -> None:
        metadata = _security(required_scopes=["mcp.read"]).to_metadata()

        assert str(metadata.resource).rstrip("/") == "http://test/mcp"
        assert [str(u) for u in metadata.authorization_servers] == ["https://auth.example.com/"]
        assert metadata.scopes_supported == ["mcp.read"]
        assert metadata.bearer_methods_supported == ["header"]
        assert metadata.resource_name == "AG2 demo"

    def test_no_scopes_omits_scopes_supported(self) -> None:
        metadata = _security().to_metadata()

        assert metadata.scopes_supported is None

    def test_multiple_authorization_servers(self) -> None:
        sec = require(
            oauth2_scheme(url="https://auth1.example.com"),
            oauth2_scheme(url="https://auth2.example.com"),
            resource_url="http://test/mcp",
            verifier=_StaticVerifier(),
        )

        assert [str(u) for u in sec.to_metadata().authorization_servers] == [
            "https://auth1.example.com/",
            "https://auth2.example.com/",
        ]

    def test_path_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="must match the MCP endpoint path"):
            MCPServer(greeter(), path="/other", security=_security())

    def test_the_resource_indicator_check_is_off_unless_asked_for(self) -> None:
        direct = Requirement(schemes=(), verifier=_StaticVerifier(), resource_url="http://test/mcp")

        assert direct.validate_token_resource is False
        assert _security().validate_token_resource is False

    def test_oauth2_scheme_rejects_schemeless_url(self) -> None:
        # An OIDC issuer string (e.g. Stytch's) is not a usable AS URL — fail
        # early with a clear message, not a cryptic AnyHttpUrl error later.
        with pytest.raises(ValueError, match="absolute http"):
            oauth2_scheme(url="stytch.com/project-test")


@pytest.mark.asyncio
async def test_the_protected_resource_metadata_endpoint_describes_this_server() -> None:
    async with _client(_app(required_scopes=["mcp.read"])) as client:
        resp = await client.get("/.well-known/oauth-protected-resource/mcp")

    assert resp.status_code == 200
    body = resp.json()
    assert body["resource"].rstrip("/") == "http://test/mcp"
    assert body["authorization_servers"] == ["https://auth.example.com/"]
    assert body["scopes_supported"] == ["mcp.read"]


@pytest.mark.asyncio
class TestEnforcement:
    async def test_missing_token_is_401_with_metadata_hint(self) -> None:
        async with _client(_app()) as client:
            resp = await client.post("/mcp", json=_INIT)

        assert resp.status_code == 401
        assert "resource_metadata=" in resp.headers.get("www-authenticate", "")

    async def test_bad_token_is_401(self) -> None:
        async with _client(_app()) as client:
            resp = await client.post("/mcp", headers={"Authorization": "Bearer nope"}, json=_INIT)

        assert resp.status_code == 401

    async def test_insufficient_scope_is_403(self) -> None:
        async with _client(_app(required_scopes=["mcp.admin"])) as client:  # verifier only grants mcp.read
            resp = await client.post("/mcp", headers=_BEARER, json=_INIT)

        assert resp.status_code == 403

    async def test_valid_token_reaches_mcp(self) -> None:
        app = _app(required_scopes=["mcp.read"], json_response=True)

        async with serve(app) as client:
            resp = await client.post("/mcp", headers={**JSON_HEADERS, **_BEARER}, json=_INIT)

        # Auth passed (not 401/403) and the MCP layer handled the initialize handshake.
        assert resp.status_code == 200
        assert resp.json()["result"] == IsPartialDict({"serverInfo": IsPartialDict({"name": "greeter"})})


@pytest.mark.asyncio
class TestResourceIndicator:
    """RFC 8707: a token minted for another service must not be replayable here."""

    @pytest.mark.parametrize(
        ("token_resource", "expected"),
        [
            pytest.param("http://test/mcp", 200, id="issued-for-this-server"),
            pytest.param("https://other.example.com/mcp", 401, id="issued-for-another-service"),
            pytest.param(None, 401, id="carrying-no-resource-indicator"),
        ],
    )
    async def test_with_the_check_on_only_a_token_naming_this_server_is_admitted(
        self, token_resource: str | None, expected: int
    ) -> None:
        security = require(
            oauth2_scheme(url="https://auth.example.com"),
            resource_url="http://test/mcp",
            verifier=_StaticVerifier(token_resource),
            required_scopes=["mcp.read"],
            validate_token_resource=True,
        )

        async with serve(MCPServer(greeter(), security=security, json_response=True)) as client:
            resp = await client.post("/mcp", headers={**JSON_HEADERS, **_BEARER}, json=_INIT)

        assert resp.status_code == expected

    @pytest.mark.parametrize("token_resource", ["https://other.example.com/mcp", None])
    async def test_by_default_the_resource_indicator_is_not_checked(self, token_resource: str | None) -> None:
        security = _security(required_scopes=["mcp.read"], token_resource=token_resource)

        async with serve(MCPServer(greeter(), security=security, json_response=True)) as client:
            resp = await client.post("/mcp", headers={**JSON_HEADERS, **_BEARER}, json=_INIT)

        assert resp.status_code == 200


@pytest.mark.asyncio
class TestDerivedTransportSecurity:
    """DNS rebinding protection AG2 puts up on its own, from the URL already named.

    ``security.resource_url`` is the endpoint the operator declared this server
    answers on, so it is not a guess about the topology — it is the one host AG2
    can take at face value. Every case here presents a valid token: the auth
    layer answers before the transport does, so an unauthenticated request never
    reaches the ``Host`` check.
    """

    async def test_a_foreign_host_is_refused_though_no_settings_were_given(self) -> None:
        async with serve(_app(), base_url="http://test") as client:
            rebound = await client.post(
                "/mcp",
                headers={**JSON_HEADERS, **_BEARER, "Host": "evil.example.com"},
                json=_INIT,
            )

        assert rebound.status_code == 421

    async def test_any_port_is_allowed_when_the_resource_url_names_none(self) -> None:
        """A proxy forwarding ``Host`` with a port must still reach the server."""
        async with serve(_app(json_response=True), base_url="http://test") as client:
            ported = await client.post(
                "/mcp",
                headers={**JSON_HEADERS, **_BEARER, "Host": "test:8443"},
                json=_INIT,
            )

        assert ported.status_code == 200

    async def test_an_explicit_refusal_serves_any_host(self) -> None:
        """The way to opt out is to say so, not to leave the field alone."""
        app = MCPServer(
            greeter(),
            security=_security(),
            json_response=True,
            transport=TransportConfig(
                security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False)
            ),
        )

        async with serve(app, base_url="http://test") as client:
            rebound = await client.post(
                "/mcp",
                headers={**JSON_HEADERS, **_BEARER, "Host": "evil.example.com"},
                json=_INIT,
            )

        assert rebound.status_code == 200

    async def test_explicit_settings_win_over_the_derived_ones(self) -> None:
        app = MCPServer(
            greeter(),
            security=_security(),
            json_response=True,
            transport=TransportConfig(
                security_settings=TransportSecuritySettings(
                    allowed_hosts=["proxy.example.com"], allowed_origins=["https://proxy.example.com"]
                )
            ),
        )

        async with serve(app, base_url="http://test") as client:
            declared = await client.post(
                "/mcp", headers={**JSON_HEADERS, **_BEARER, "Host": "proxy.example.com"}, json=_INIT
            )
            derived = await client.post("/mcp", headers={**JSON_HEADERS, **_BEARER, "Host": "test"}, json=_INIT)

        assert declared.status_code == 200
        assert derived.status_code == 421

    async def test_without_an_authorization_requirement_protection_stays_off(self) -> None:
        """No requirement, no declared URL, nothing to derive from — unchanged."""
        async with serve(MCPServer(greeter(), json_response=True), base_url="http://test") as client:
            rebound = await client.post("/mcp", headers={**JSON_HEADERS, "Host": "evil.example.com"}, json=_INIT)

        assert rebound.status_code == 200
