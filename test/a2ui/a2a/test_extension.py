# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from google.protobuf.json_format import MessageToDict

from ag2.a2ui._types import A2UIVersion
from ag2.a2ui.a2a import get_a2ui_agent_extension, get_activated_extensions
from ag2.a2ui.a2a.extension import ACTIVATED_EXTENSIONS_KEY, try_activate_a2ui_extension
from ag2.a2ui.constants import A2UI_DEFAULT_CATALOG_ID_BY_VERSION, A2UI_EXTENSION_URI_BY_VERSION

DEFAULT_CATALOG = A2UI_DEFAULT_CATALOG_ID_BY_VERSION["v0.9"]
DEFAULT_URI = A2UI_EXTENSION_URI_BY_VERSION["v0.9"]
OTHER_URI = "https://example.com/other"


class TestAgentExtension:
    def test_default_includes_basic_catalog(self) -> None:
        ext = get_a2ui_agent_extension()
        assert ext.uri == DEFAULT_URI
        assert "A2UI" in ext.description
        assert MessageToDict(ext.params) == {"supportedCatalogIds": [DEFAULT_CATALOG]}

    @pytest.mark.parametrize(
        "catalogs", [["https://mycompany.com/cat.json"], [DEFAULT_CATALOG, "https://mycompany.com/cat.json"]]
    )
    def test_custom_supported_catalog_ids(self, catalogs: list[str]) -> None:
        ext = get_a2ui_agent_extension(supported_catalog_ids=catalogs)
        assert MessageToDict(ext.params) == {"supportedCatalogIds": catalogs}

    @pytest.mark.parametrize("accepts_inline", [True, False])
    def test_inline_catalogs_flag_is_only_advertised_when_enabled(self, accepts_inline: bool) -> None:
        ext = get_a2ui_agent_extension(accepts_inline_catalogs=accepts_inline)
        expected: dict[str, object] = {"supportedCatalogIds": [DEFAULT_CATALOG]}
        if accepts_inline:
            expected["acceptsInlineCatalogs"] = True
        assert MessageToDict(ext.params) == expected

    @pytest.mark.parametrize("version", ["v0.9", "v0.9.1", "v1.0"])
    def test_per_version_uri_and_default_catalog(self, version: A2UIVersion) -> None:
        ext = get_a2ui_agent_extension(version=version)
        assert ext.uri == A2UI_EXTENSION_URI_BY_VERSION[version]
        assert version in ext.description
        assert MessageToDict(ext.params) == {"supportedCatalogIds": [A2UI_DEFAULT_CATALOG_ID_BY_VERSION[version]]}

    def test_v1_0_uses_v1_namespace(self) -> None:
        ext = get_a2ui_agent_extension(version="v1.0")
        assert ext.uri == "https://a2ui.org/a2a-extension/a2ui/v1.0"
        assert MessageToDict(ext.params) == {
            "supportedCatalogIds": ["https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json"]
        }


class TestExtensionActivation:
    def test_default_activation_is_idempotent(self) -> None:
        ctx = RequestContext(ServerCallContext(requested_extensions={DEFAULT_URI}))
        assert get_activated_extensions(ctx) == []
        assert try_activate_a2ui_extension(ctx) is True
        assert try_activate_a2ui_extension(ctx) is True
        assert get_activated_extensions(ctx) == [DEFAULT_URI]

    @pytest.mark.parametrize("requested", [set(), {OTHER_URI}])
    def test_does_not_record_an_unrequested_extension(self, requested: set[str]) -> None:
        call = ServerCallContext(requested_extensions=requested)
        ctx = RequestContext(call)
        assert try_activate_a2ui_extension(ctx) is False
        assert ACTIVATED_EXTENSIONS_KEY not in call.state
        assert get_activated_extensions(ctx) == []

    def test_preserves_other_extensions_and_returns_a_copy(self) -> None:
        call = ServerCallContext(requested_extensions={DEFAULT_URI}, state={ACTIVATED_EXTENSIONS_KEY: [OTHER_URI]})
        ctx = RequestContext(call)
        assert try_activate_a2ui_extension(ctx) is True
        get_activated_extensions(ctx).append("https://example.com/injected")
        assert get_activated_extensions(ctx) == [OTHER_URI, DEFAULT_URI]

    @pytest.mark.parametrize("version", ["v0.9", "v0.9.1", "v1.0"])
    def test_activates_matching_version_uri(self, version: A2UIVersion) -> None:
        uri = A2UI_EXTENSION_URI_BY_VERSION[version]
        ctx = RequestContext(ServerCallContext(requested_extensions={uri}))
        assert try_activate_a2ui_extension(ctx, version=version) is True
        assert get_activated_extensions(ctx) == [uri]

    def test_does_not_activate_on_version_mismatch(self) -> None:
        call = ServerCallContext(requested_extensions={DEFAULT_URI})
        assert try_activate_a2ui_extension(RequestContext(call), version="v1.0") is False
        assert ACTIVATED_EXTENSIONS_KEY not in call.state
