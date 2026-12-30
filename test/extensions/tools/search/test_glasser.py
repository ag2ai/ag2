# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from dirty_equals import IsPartialDict, IsStr

pytest.importorskip("respx")

from respx import MockRouter, Route

from ag2 import Agent, Context, Variable
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent
from ag2.extensions.tools.search import GlasserResult, GlasserToolkit
from ag2.testing import TestConfig
from ag2.tools import ToolResult
from ag2.tools.final import FunctionTool

from ._helpers import functions, invoke


def _assert_post(route: Route, capability: str, body: dict[str, object]) -> None:
    assert route.call_count == 1
    request = route.calls.last.request
    assert request.method == "POST"
    assert request.url == httpx.URL(f"https://api.glasser.ai/v1/solutions/gtm/{capability}")
    assert dict(request.headers) == IsPartialDict({
        "authorization": "Bearer test-key",
        "user-agent": "ag2-glasser-extension",
        "content-type": "application/json",
        "idempotency-key": IsStr(min_length=1),
    })
    assert json.loads(request.content) == body


@pytest.mark.asyncio
class TestSchema:
    async def test_six_default_tools(self, context: Context) -> None:
        definitions = await functions(GlasserToolkit("test-key"), context)

        assert [definition.name for definition in definitions] == [
            "glasser_web_search",
            "glasser_company_profile",
            "glasser_find_people",
            "glasser_keyword_overview",
            "glasser_social_search",
            "glasser_stock_quote",
        ]
        string = IsPartialDict({"type": "string"})
        strings = {"type": "array", "items": {"type": "string"}}
        optional_string = IsPartialDict({"anyOf": [{"type": "string"}, {"type": "null"}], "default": None})
        optional_strings = IsPartialDict({"anyOf": [strings, {"type": "null"}], "default": None})
        platform = IsPartialDict({
            "type": "string",
            "enum": ["reddit", "x", "youtube", "tiktok", "instagram", "linkedin"],
        })
        assert [definition.parameters for definition in definitions] == [
            {"type": "object", "required": ["query"], "properties": {"query": string}},
            {"type": "object", "required": ["domain"], "properties": {"domain": string}},
            {
                "type": "object",
                "properties": {
                    "job_titles": optional_strings,
                    "locations": optional_strings,
                    "company_domain": optional_string,
                    "keywords": optional_string,
                },
            },
            {"type": "object", "required": ["keywords"], "properties": {"keywords": IsPartialDict(strings)}},
            {
                "type": "object",
                "required": ["platform", "query"],
                "properties": {"platform": platform, "query": string},
            },
            {"type": "object", "required": ["symbol"], "properties": {"symbol": string}},
        ]
        assert sum(len(json.dumps(d.parameters)) + len(d.description) for d in definitions) < 3000

    async def test_selected_tool_can_be_renamed_without_inheriting_defaults(
        self, context: Context, respx_mock: MockRouter
    ) -> None:
        toolkit = GlasserToolkit("test-key", provider="serper", limit=2)
        selected = toolkit.web_search(name="research", description="Find evidence.")
        assert isinstance(selected, FunctionTool)
        [definition] = await functions(selected, context)
        assert (definition.name, definition.description) == ("research", "Find evidence.")
        post = respx_mock.post().respond(json={})

        result = await invoke(selected, "research", {"query": "AG2"})

        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})
        assert result == ToolResult(GlasserResult())


class TestConnectionSettings:
    @pytest.mark.parametrize("api_key", ["", "   "])
    def test_requires_key(self, api_key: str) -> None:
        with pytest.raises(ValueError, match="api_key is required"):
            GlasserToolkit(api_key)

    @pytest.mark.parametrize(
        "base_url",
        [
            "file:///tmp/api",
            "https://secret@example.com",
            "https://example.com?token=secret",
            "https://example.com/#fragment",
        ],
    )
    def test_requires_http_root_without_credentials_query_or_fragment(self, base_url: str) -> None:
        with pytest.raises(ValueError, match="base_url must be"):
            GlasserToolkit("test-key", base_url=base_url)

    @pytest.mark.parametrize(
        ("timeout", "wait_timeout", "poll_interval", "invalid"),
        [
            (0, 1, 1, "timeout"),
            (float("nan"), 1, 1, "timeout"),
            (1, -1, 1, "wait_timeout"),
            (1, float("inf"), 1, "wait_timeout"),
            (1, 1, 0, "poll_interval"),
            (1, 1, float("nan"), "poll_interval"),
        ],
    )
    def test_invalid_time_limits(self, timeout: float, wait_timeout: float, poll_interval: float, invalid: str) -> None:
        with pytest.raises(ValueError, match=f"^{invalid} must be finite"):
            GlasserToolkit("test-key", timeout=timeout, wait_timeout=wait_timeout, poll_interval=poll_interval)


@pytest.mark.asyncio
class TestExecution:
    @pytest.mark.parametrize(
        ("name", "arguments", "capability", "operation"),
        [
            ("glasser_web_search", {"query": "AG2"}, "web_research", {"action": "search"}),
            ("glasser_company_profile", {"domain": "example.com"}, "company_intelligence", {"action": "enrich"}),
            (
                "glasser_find_people",
                {"job_titles": ["CTO"], "locations": ["London"]},
                "people_search",
                {"action": "search"},
            ),
            (
                "glasser_keyword_overview",
                {"keywords": ["agent framework"]},
                "seo_research",
                {"action": "keyword_overview"},
            ),
            ("glasser_social_search", {"platform": "x", "query": "AG2"}, "social_research", {"mode": "search"}),
            ("glasser_stock_quote", {"symbol": "MSFT"}, "market_data", {"action": "stock_quote"}),
        ],
    )
    async def test_all_six_tools_preserve_payloads_and_results(
        self,
        respx_mock: MockRouter,
        name: str,
        arguments: dict[str, object],
        capability: str,
        operation: dict[str, str],
    ) -> None:
        post = respx_mock.post().respond(
            json={
                "id": "run-1",
                "status": "COMPLETED",
                "result_status": "success",
                "output": {"items": [{"name": "Example", "missing": None}]},
                "charge_usd": "0.001234",
                "provider": "example",
                "runs": [{"id": "run-1", "charge_usd": "0.001234"}],
                "run_url": "https://glasser.ai/runs/run-1",
            }
        )

        result = await invoke(GlasserToolkit("test-key"), name, arguments)

        _assert_post(post, capability, arguments | operation)
        assert result == ToolResult(
            GlasserResult(
                id="run-1",
                status="COMPLETED",
                result_status="success",
                provider="example",
                charge_usd="0.001234",
                output={"items": [{"name": "Example", "missing": None}]},
                runs=[{"id": "run-1", "charge_usd": "0.001234"}],
                run_url="https://glasser.ai/runs/run-1",
            )
        )

    async def test_factory_uses_only_its_own_settings(self, respx_mock: MockRouter) -> None:
        post = respx_mock.post().respond(json={"status": "COMPLETED"})
        toolkit = GlasserToolkit("test-key", limit=2, country="us", metadata={"user_id": "opaque-42"})
        search = toolkit.web_search(provider=Variable("provider"), limit=Variable("cap"), task_id=Variable("task"))

        result = await invoke(
            search,
            "glasser_web_search",
            {"query": "AG2"},
            variables={"provider": "serper", "cap": 5, "task": "research-1"},
        )

        _assert_post(
            post,
            "web_research",
            {
                "action": "search",
                "query": "AG2",
                "provider": "serper",
                "limit": 5,
                "task_id": "research-1",
            },
        )
        assert result == ToolResult(GlasserResult(status="COMPLETED"))

    async def test_every_factory_setting_resolves_a_variable(self, respx_mock: MockRouter) -> None:
        post = respx_mock.post().respond(json={"status": "COMPLETED", "output": "abcdef"})
        search = GlasserToolkit("test-key").web_search(
            provider=Variable(),
            limit=Variable(),
            country=Variable(),
            task_id=Variable(),
            metadata=Variable(),
            max_characters=Variable(),
        )
        settings = {
            "provider": "serper",
            "limit": 5,
            "country": "us",
            "task_id": "task-1",
            "metadata": {"user_id": "u1"},
        }

        result = await invoke(
            search, "glasser_web_search", {"query": "AG2"}, variables=settings | {"max_characters": 3}
        )

        _assert_post(post, "web_research", {"action": "search", "query": "AG2", **settings})
        assert result == ToolResult(GlasserResult(status="COMPLETED", output="abc", truncated=True))

    @pytest.mark.parametrize(
        ("name", "arguments", "capability", "expected"),
        [
            (
                "glasser_web_search",
                {"query": "AG2"},
                "web_research",
                {"action": "search", "limit": 2, "country": "gb", "task_id": "task-1"},
            ),
            (
                "glasser_company_profile",
                {"domain": "example.com"},
                "company_intelligence",
                {"action": "enrich", "limit": 2, "country": "gb", "task_id": "task-1"},
            ),
            (
                "glasser_find_people",
                {"company_domain": "example.com"},
                "people_search",
                {"action": "search", "limit": 2, "task_id": "task-1"},
            ),
            (
                "glasser_keyword_overview",
                {"keywords": ["AG2"]},
                "seo_research",
                {"action": "keyword_overview", "limit": 2, "country": "gb", "task_id": "task-1"},
            ),
            ("glasser_social_search", {"platform": "reddit", "query": "AG2"}, "social_research", {"mode": "search"}),
            ("glasser_stock_quote", {"symbol": "MSFT"}, "market_data", {"action": "stock_quote", "task_id": "task-1"}),
        ],
    )
    async def test_only_supported_constructor_settings_reach_each_tool(
        self,
        respx_mock: MockRouter,
        name: str,
        arguments: dict[str, object],
        capability: str,
        expected: dict[str, object],
    ) -> None:
        post = respx_mock.post().respond(json={"status": "COMPLETED"})
        toolkit = GlasserToolkit(
            "test-key", provider="serper", limit=2, country="gb", task_id="task-1", metadata={"user_id": "u1"}
        )

        result = await invoke(toolkit, name, arguments)

        _assert_post(post, capability, {**arguments, **expected, "provider": "serper", "metadata": {"user_id": "u1"}})
        assert result == ToolResult(GlasserResult(status="COMPLETED"))

    async def test_custom_gateway_path_and_timeout(self, respx_mock: MockRouter) -> None:
        path = "https://proxy.example.com/glasser/v1/solutions/gtm/web_research"
        pending = {"status": "RUNNING", "result_url": "v1/solutions/gtm/web_research/result?token=opaque"}
        post = respx_mock.post(path).respond(202, json=pending)
        get = respx_mock.get(f"{path}/result?token=opaque").respond(json={"status": "COMPLETED"})
        toolkit = GlasserToolkit(
            "test-key", base_url="https://proxy.example.com/glasser//", timeout=7.5, poll_interval=0.001
        )

        result = await invoke(toolkit, "glasser_web_search", {"query": "AG2"})

        for route in (post, get):
            assert route.call_count == 1
            request = route.calls.last.request
            assert request.headers["authorization"] == "Bearer test-key"
            assert request.extensions["timeout"] == httpx.Timeout(7.5).as_dict()
        assert result == ToolResult(GlasserResult(status="COMPLETED"))


@pytest.mark.asyncio
class TestValidation:
    @pytest.mark.parametrize(
        ("name", "arguments", "error"),
        [
            ("glasser_web_search", {"query": "  "}, "query must not be empty"),
            ("glasser_company_profile", {"domain": ""}, "domain must not be empty"),
            ("glasser_find_people", {}, "supply job_titles, locations, company_domain or keywords"),
            ("glasser_find_people", {"job_titles": ["  "]}, "supply job_titles, locations, company_domain or keywords"),
            ("glasser_keyword_overview", {"keywords": []}, "keywords must contain a non-empty value"),
            ("glasser_keyword_overview", {"keywords": [" "]}, "keywords must contain a non-empty value"),
            ("glasser_social_search", {"platform": "x", "query": ""}, "query must not be empty"),
            ("glasser_stock_quote", {"symbol": "  "}, "symbol must not be empty"),
        ],
    )
    async def test_invalid_input_returns_error_without_paid_call(
        self, respx_mock: MockRouter, name: str, arguments: dict[str, object], error: str
    ) -> None:
        result = await invoke(GlasserToolkit("test-key"), name, arguments)

        assert not respx_mock.calls.called
        assert result == ToolResult({"error": error})

    async def test_negative_content_limit_fails_before_paid_call(self, respx_mock: MockRouter) -> None:
        toolkit = GlasserToolkit("test-key", max_characters=-1)
        with pytest.raises(ValueError, match="max_characters must be non-negative"):
            await invoke(toolkit, "glasser_web_search", {"query": "AG2"})
        assert not respx_mock.calls.called

    async def test_missing_variable_fails_before_http(self, respx_mock: MockRouter) -> None:
        search = GlasserToolkit("test-key").web_search(limit=Variable("missing"))
        with pytest.raises(KeyError, match="missing"):
            await invoke(search, "glasser_web_search", {"query": "AG2"})
        assert not respx_mock.calls.called


class TestContentLimit:
    def test_result_rejects_negative_limit(self) -> None:
        with pytest.raises(ValueError, match="max_characters must be non-negative"):
            GlasserResult.from_api({"status": "COMPLETED"}, -1)

    @pytest.mark.parametrize("limit", [None, 12])
    def test_unlimited_or_exact_fit_preserves_structured_content(self, limit: int | None) -> None:
        content = {"output": ["é"], "error": "err", "failure": "bad", "provider_response": 1}
        assert GlasserResult.from_api(content, limit) == GlasserResult(
            output=["é"], error="err", failure="bad", provider_response=1
        )

    def test_content_fields_share_one_budget(self) -> None:
        content = {"output": ["é"], "error": "err", "failure": "bad", "provider_response": {"code": 500}}
        assert GlasserResult.from_api(content, 9) == GlasserResult(
            output=["é"], error="err", failure="b", provider_response="", truncated=True
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("limit", "excerpt"), [(0, ""), (3, "abc")])
    async def test_truncation_never_cuts_status_ids_urls_or_charge(
        self, respx_mock: MockRouter, limit: int, excerpt: str
    ) -> None:
        url = "https://api.glasser.ai/v1/solutions/gtm/web_research/result?token=opaque"
        respx_mock.post("https://api.glasser.ai/v1/solutions/gtm/web_research").respond(
            json={
                "id": "run-123",
                "status": "COMPLETED",
                "result_status": "success",
                "provider": "serper",
                "charge_usd": "0.001100",
                "output": "abcdef",
                "error": "failed",
                "result_url": url,
                "runs": [{"id": "run-123"}],
            }
        )

        result = await invoke(GlasserToolkit("test-key", max_characters=limit), "glasser_web_search", {"query": "AG2"})

        assert result == ToolResult(
            GlasserResult(
                id="run-123",
                status="COMPLETED",
                result_status="success",
                provider="serper",
                charge_usd="0.001100",
                output=excerpt,
                error="",
                result_url=url,
                runs=[{"id": "run-123"}],
                truncated=True,
            )
        )


@pytest.mark.asyncio
class TestOutcomes:
    @pytest.mark.parametrize("status", [307, 400, 401, 402, 403, 409, 429, 503])
    async def test_http_errors_are_not_retried_or_redirected(self, respx_mock: MockRouter, status: int) -> None:
        headers = {"location": "https://evil.example"} if status == 307 else {}
        post = respx_mock.post().respond(status, headers=headers, json={"error": "refused"})
        call = ToolCallEvent(name="glasser_web_search", arguments='{"query":"AG2"}')
        # HTTPStatusError cannot be deep-copied into a TrackingConfig snapshot.
        agent = Agent("search", config=TestConfig(call, "done"), tools=[GlasserToolkit("test-key")])

        with pytest.raises(httpx.HTTPStatusError) as exc:
            await agent.ask("search")

        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})
        assert respx_mock.calls.call_count == 1
        assert exc.value.response.status_code == status
        assert exc.value.response.json() == {"error": "refused"}

    @pytest.mark.parametrize("payload", ["null", "[]", '"invalid"'])
    async def test_non_object_response_is_an_error(self, respx_mock: MockRouter, payload: str) -> None:
        post = respx_mock.post().respond(content=payload, content_type="application/json")
        with pytest.raises(ValueError, match="non-object"):
            await invoke(GlasserToolkit("test-key"), "glasser_web_search", {"query": "AG2"})
        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})

    @pytest.mark.parametrize("payload", ["", '{"output":'])
    async def test_malformed_json_is_not_retried(self, respx_mock: MockRouter, payload: str) -> None:
        post = respx_mock.post().respond(content=payload, content_type="application/json")
        with pytest.raises(json.JSONDecodeError):
            await invoke(GlasserToolkit("test-key"), "glasser_web_search", {"query": "AG2"})
        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})

    @pytest.mark.parametrize("result_status", ["error", "no_result", "partial"])
    async def test_business_outcome_is_preserved(self, respx_mock: MockRouter, result_status: str) -> None:
        post = respx_mock.post().respond(
            json={"status": "COMPLETED", "result_status": result_status, "output": None, "charge_usd": "0.01"}
        )

        result = await invoke(GlasserToolkit("test-key"), "glasser_web_search", {"query": "AG2"})

        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})
        assert result == ToolResult(GlasserResult(status="COMPLETED", result_status=result_status, charge_usd="0.01"))


@pytest.mark.asyncio
class TestIdempotency:
    async def test_key_is_scoped_to_call_stream_and_capability(self, context: Context, respx_mock: MockRouter) -> None:
        post = respx_mock.post().respond(json={"status": "COMPLETED"})
        toolkit = GlasserToolkit("test-key")
        search = toolkit.web_search()
        call = ToolCallEvent(id="same-call", name="glasser_web_search", arguments='{"query":"AG2"}')
        other = ToolCallEvent(id="another-call", name=call.name, arguments=call.arguments)
        quote = ToolCallEvent(id=call.id, name="glasser_stock_quote", arguments='{"symbol":"MSFT"}')
        expected = ToolResult(GlasserResult(status="COMPLETED"))
        keys: list[str] = []

        for selected, request in [(search, call), (search, call), (search, other), (toolkit.stock_quote(), quote)]:
            event = await selected(request, context)
            assert type(event) is ToolResultEvent
            assert event == ToolResultEvent.from_call(request, result=expected)
            assert not event.result.final
            keys.append(post.calls.last.request.headers["idempotency-key"])

        # A new agent starts its own stream, even if the model reuses the call ID.
        assert await invoke(search, call.name, {"query": "AG2"}, call_id=call.id) == expected
        new_stream_key = post.calls.last.request.headers["idempotency-key"]
        assert post.call_count == 5
        first, replay, other_call, other_capability = keys
        assert first == replay
        assert len({first, other_call, other_capability, new_stream_key}) == 4

    async def test_transport_timeout_can_be_replayed_with_the_same_key(
        self, context: Context, respx_mock: MockRouter
    ) -> None:
        post = respx_mock.post().mock(
            side_effect=[httpx.ReadTimeout("response lost"), httpx.Response(200, json={"status": "COMPLETED"})]
        )
        search = GlasserToolkit("test-key").web_search()
        call = ToolCallEvent(id="retry", name="glasser_web_search", arguments='{"query":"AG2"}')

        error = await search(call, context)

        assert type(error) is ToolErrorEvent
        assert error == ToolErrorEvent.from_call(call, httpx.ReadTimeout("response lost"))
        assert not error.result.final
        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})
        key = post.calls.last.request.headers["idempotency-key"]

        success = await search(call, context)

        assert type(success) is ToolResultEvent
        assert success == ToolResultEvent.from_call(call, result=GlasserResult(status="COMPLETED"))
        assert not success.result.final
        assert post.call_count == 2
        retry = post.calls.last.request
        assert retry.headers["idempotency-key"] == key


@pytest.mark.asyncio
class TestPolling:
    @pytest.mark.parametrize("run_id", [None, "", "bad/id", 42])
    async def test_people_search_requires_a_valid_pending_run_id(
        self, respx_mock: MockRouter, run_id: str | int | None
    ) -> None:
        post = respx_mock.post().respond(202, json={"id": run_id, "status": "RUNNING"})
        with pytest.raises(ValueError, match="invalid pending Run id"):
            await invoke(GlasserToolkit("test-key"), "glasser_find_people", {"keywords": "engineer"})
        _assert_post(post, "people_search", {"action": "search", "keywords": "engineer"})

    async def test_pending_web_result_requires_a_result_url(self, respx_mock: MockRouter) -> None:
        post = respx_mock.post().respond(202, json={"status": "RUNNING"})
        with pytest.raises(ValueError, match="no result_url"):
            await invoke(GlasserToolkit("test-key"), "glasser_web_search", {"query": "AG2"})
        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})

    @pytest.mark.parametrize(
        ("name", "arguments", "capability"),
        [
            ("glasser_web_search", {"query": "AG2"}, "web_research"),
            ("glasser_company_profile", {"domain": "example.com"}, "company_intelligence"),
            ("glasser_keyword_overview", {"keywords": ["agent framework"]}, "seo_research"),
            ("glasser_social_search", {"platform": "x", "query": "AG2"}, "social_research"),
            ("glasser_stock_quote", {"symbol": "MSFT"}, "market_data"),
        ],
    )
    async def test_result_url_polled_until_business_result_is_terminal(
        self, respx_mock: MockRouter, name: str, arguments: dict[str, object], capability: str
    ) -> None:
        path = f"https://api.glasser.ai/v1/solutions/gtm/{capability}"
        url = f"{path}/result?token=opaque"
        pending = {"id": "run-1", "status": "RUNNING", "result_status": "pending", "result_url": url}
        final = {
            "id": "run-1",
            "status": "COMPLETED",
            "result_status": "success",
            "output": {"items": []},
            "charge_usd": "0.02",
        }
        post = respx_mock.post(path).respond(202, json=pending)
        get = respx_mock.get(url, headers__contains={"authorization": "Bearer test-key"}).mock(
            side_effect=[
                httpx.Response(200, json=pending | {"status": "COMPLETED"}),
                httpx.Response(200, json=final),
            ]
        )

        result = await invoke(GlasserToolkit("test-key", poll_interval=0.001), name, arguments)

        assert post.call_count == 1
        assert get.call_count == 2
        request = get.calls.last.request
        assert request.url == httpx.URL(url)
        assert request.content == b""
        assert "idempotency-key" not in request.headers
        assert result == ToolResult(
            GlasserResult(
                id="run-1", status="COMPLETED", result_status="success", charge_usd="0.02", output={"items": []}
            )
        )

    async def test_people_search_polls_native_run(self, respx_mock: MockRouter) -> None:
        run_id = "de1875ac-af29-4d6c-b9c4-568ae4d9604f"
        post = respx_mock.post().respond(202, json={"id": run_id, "status": "QUEUED", "charge_usd": None})
        get = respx_mock.get(f"https://api.glasser.ai/v1/runs/{run_id}").respond(
            json={
                "id": run_id,
                "status": "COMPLETED",
                "provider": "pdl",
                "output": {"data": []},
                "provider_response": {"http_status": 200},
                "charge_usd": "0.02",
            }
        )

        result = await invoke(
            GlasserToolkit("test-key", poll_interval=0.001), "glasser_find_people", {"keywords": "engineer"}
        )

        _assert_post(post, "people_search", {"action": "search", "keywords": "engineer"})
        assert get.call_count == 1
        request = get.calls.last.request
        assert request.headers["authorization"] == "Bearer test-key"
        assert result == ToolResult(
            GlasserResult(
                id=run_id,
                status="COMPLETED",
                provider="pdl",
                charge_usd="0.02",
                output={"data": []},
                provider_response={"http_status": 200},
            )
        )

    @pytest.mark.parametrize(
        "failure",
        [
            httpx.ReadTimeout("poll response lost"),
            httpx.Response(503, json={"error": "try later"}),
            httpx.Response(200, json=["unexpected"]),
            httpx.Response(200, content="{"),
        ],
    )
    async def test_failed_poll_preserves_admitted_result(
        self, respx_mock: MockRouter, failure: httpx.ReadTimeout | httpx.Response
    ) -> None:
        url = "https://api.glasser.ai/v1/solutions/gtm/web_research/result?token=opaque"
        pending = {
            "id": "run-1",
            "status": "RUNNING",
            "result_status": "pending",
            "result_url": url,
            "charge_usd": None,
        }
        post = respx_mock.post().respond(202, json=pending)
        get = respx_mock.get(url).mock(side_effect=[failure])

        result = await invoke(GlasserToolkit("test-key", poll_interval=0.001), "glasser_web_search", {"query": "AG2"})

        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})
        assert get.call_count == 1
        assert result == ToolResult(
            GlasserResult(id="run-1", status="RUNNING", result_status="pending", result_url=url)
        )

    async def test_failure_after_progress_returns_latest_pending_result(self, respx_mock: MockRouter) -> None:
        url = "https://api.glasser.ai/v1/solutions/gtm/web_research/result?token=opaque"
        post = respx_mock.post().respond(202, json={"status": "QUEUED", "result_url": url})
        progress = {"status": "RUNNING", "id": "run-1", "result_url": url, "charge_usd": "0.01"}
        get = respx_mock.get(url).mock(side_effect=[httpx.Response(200, json=progress), httpx.ReadTimeout("lost")])

        result = await invoke(GlasserToolkit("test-key", poll_interval=0.001), "glasser_web_search", {"query": "AG2"})

        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})
        assert get.call_count == 2
        assert result == ToolResult(GlasserResult(status="RUNNING", id="run-1", result_url=url, charge_usd="0.01"))

    @pytest.mark.parametrize("wait_timeout", [0.0, 0.001])
    async def test_poll_budget_returns_pending_without_resubmitting(
        self, respx_mock: MockRouter, wait_timeout: float
    ) -> None:
        url = "https://api.glasser.ai/v1/solutions/gtm/web_research/result?token=opaque"
        pending = {"status": "RUNNING", "result_status": "pending", "result_url": url, "charge_usd": None}
        post = respx_mock.post().respond(202, json=pending)
        toolkit = GlasserToolkit("test-key", wait_timeout=wait_timeout, poll_interval=1)

        result = await invoke(toolkit, "glasser_web_search", {"query": "AG2"})

        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})
        assert respx_mock.calls.call_count == 1
        assert result == ToolResult(GlasserResult(status="RUNNING", result_status="pending", result_url=url))

    @pytest.mark.parametrize(
        "result_url",
        [
            "https://evil.example/v1/solutions/gtm/web_research/result?token=x",
            "http://api.glasser.ai/v1/solutions/gtm/web_research/result?token=x",
            "https://api.glasser.ai:8443/v1/solutions/gtm/web_research/result?token=x",
            "https://api.glasser.ai/v1/solutions/gtm/seo_research/result?token=x",
            "https://secret@api.glasser.ai/v1/solutions/gtm/web_research/result?token=x",
            "https://api.glasser.ai/v1/solutions/gtm/web_research/result?token=x#fragment",
        ],
    )
    async def test_rejects_untrusted_result_urls_before_sending_credentials(
        self, respx_mock: MockRouter, result_url: str
    ) -> None:
        post = respx_mock.post().respond(202, json={"status": "RUNNING", "result_url": result_url})
        with pytest.raises(ValueError, match="configured API origin"):
            await invoke(GlasserToolkit("test-key"), "glasser_web_search", {"query": "AG2"})
        _assert_post(post, "web_research", {"action": "search", "query": "AG2"})
        assert respx_mock.calls.call_count == 1
