# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent
from ag2.a2ui import A2UIServer, a2ui_action
from ag2.a2ui._types import JsonObject
from ag2.a2ui.transports import RestTransport
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import post_jsonl


@pytest.fixture
def agent() -> Agent:
    return Agent("ui", config=TrackingConfig(TestConfig("No A2UI here.")))


async def _prompt(app: A2UIServer) -> str:
    frames = await post_jsonl(app, {"messages": [{"role": "user", "content": "Hi"}]})
    assert frames == [{"text": "No A2UI here."}]
    config = app.agent.config
    assert isinstance(config, TrackingConfig)
    [call] = config.calls
    return "\n".join(call.prompt)


class TestRuntimeConstruction:
    def test_unsupported_version_raises(self, agent: Agent) -> None:
        with pytest.raises(ValueError, match="Unsupported A2UI protocol version"):
            A2UIServer(
                agent,
                transport=RestTransport(),
                protocol_version="v0.7",  # type: ignore[arg-type]  # Deliberately unsupported version.
            )

    def test_custom_catalog_without_id_raises(self, agent: Agent) -> None:
        with pytest.raises(ValueError, match="Custom catalog must include"):
            A2UIServer(agent, transport=RestTransport(), custom_catalog={"components": {}})


@pytest.mark.asyncio
class TestRuntimePrompt:
    async def test_defaults_use_v0_9_catalog_and_official_tags(self, agent: Agent) -> None:
        app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"))

        prompt = await _prompt(app)

        assert "A2UI Response Format (v0.9)" in prompt
        assert "https://a2ui.org/specification/v0_9/catalogs/basic/catalog.json" in prompt
        assert "<a2ui-json>" in prompt
        assert "</a2ui-json>" in prompt
        assert "---a2ui_JSON---" not in prompt
        assert "createSurface" in prompt
        assert "A2UI Message Schema (v0.9)" in prompt
        assert "Component Rules" in prompt

    async def test_custom_system_message_prepended(self, agent: Agent) -> None:
        app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"), system_message="You are a restaurant agent.")

        prompt = await _prompt(app)

        assert prompt.startswith("You are a restaurant agent.")
        assert "A2UI Response Format" in prompt

    async def test_custom_catalog_id_from_catalog(self, agent: Agent) -> None:
        app = A2UIServer(
            agent,
            transport=RestTransport(encoding="jsonl"),
            custom_catalog={"$id": "https://mycompany.com/custom.json", "components": {}},
        )

        prompt = await _prompt(app)

        assert "https://mycompany.com/custom.json" in prompt

    async def test_exclude_schema_from_prompt(self, agent: Agent) -> None:
        app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"), include_schema_in_prompt=False)

        prompt = await _prompt(app)

        assert "A2UI Message Schema" not in prompt
        assert "Component Rules" in prompt

    async def test_exclude_rules_from_prompt(self, agent: Agent) -> None:
        app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"), include_rules_in_prompt=False)

        prompt = await _prompt(app)

        assert "Component Rules" not in prompt
        assert "A2UI Message Schema" in prompt


@pytest.mark.asyncio
class TestRuntimeResponses:
    async def test_parser_extracts_a2ui(self) -> None:
        response = (
            "Here is your UI.\n<a2ui-json>\n"
            '[{"version": "v0.9", "createSurface": {"surfaceId": "s1", "catalogId": "test"}}]\n'
            "</a2ui-json>"
        )
        app = A2UIServer(Agent("ui", config=TestConfig(response)), transport=RestTransport(encoding="jsonl"))

        frames = await post_jsonl(app, {"messages": [{"role": "user", "content": "Show UI"}]})

        assert frames == [
            {"text": "Here is your UI."},
            {"version": "v0.9", "createSurface": {"surfaceId": "s1", "catalogId": "test"}},
        ]

    @pytest.mark.parametrize(
        ("validate", "attempts", "expected"),
        [
            pytest.param(True, 4, [{"text": "Here."}], id="validation"),
            pytest.param(
                False,
                1,
                [{"text": "Here."}, {"version": "v0.9", "createSurface": {"surfaceId": "s1"}}],
                id="extraction",
            ),
        ],
    )
    async def test_validation_controls_retries_but_not_extraction(
        self, validate: bool, attempts: int, expected: list[JsonObject]
    ) -> None:
        invalid = 'Here.\n<a2ui-json>\n[{"version": "v0.9", "createSurface": {"surfaceId": "s1"}}]\n</a2ui-json>'
        config = TrackingConfig(TestConfig(invalid, invalid, invalid, invalid))
        app = A2UIServer(
            Agent("ui", config=config),
            transport=RestTransport(encoding="jsonl"),
            validate_responses=validate,
            validation_retries=3,
        )

        frames = await post_jsonl(app, {"messages": [{"role": "user", "content": "Show UI"}]})

        assert len(config.calls) == attempts
        assert frames == expected


@pytest.mark.asyncio
class TestRuntimeActions:
    async def test_event_action_in_prompt(self, agent: Agent) -> None:
        @a2ui_action(
            name="book_table",
            description="Book a table",
            example_context={"restaurant_id": "abc123"},
        )
        def book_table(restaurant_id: str) -> str:
            return restaurant_id

        app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"), actions=[book_table])

        prompt = await _prompt(app)

        action = book_table.action
        assert action.action_type == "event"
        assert "Server Events" in prompt
        assert "`book_table`: Book a table" in prompt
        assert '"event"' in prompt
        assert "Client Functions" not in prompt

    async def test_actions_declared_on_server(self, agent: Agent) -> None:
        @a2ui_action(description="Schedule posts", example_context={"time": "2:00 PM"})
        def schedule(time: str) -> str:
            return time

        app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"), actions=[schedule])

        prompt = await _prompt(app)

        _, heading, events = prompt.partition("### Server Events")
        assert heading
        declarations = [line for line in events.splitlines() if line.startswith("- `")]
        assert declarations == ["- `schedule`: Schedule posts"]
        assert 'Context: {"time": "2:00 PM"}' in events

    async def test_only_registered_clicks_resolve_to_server_actions(self) -> None:
        saved: list[str] = []

        @a2ui_action(description="Save data")
        def save(value: str) -> str:
            saved.append(value)
            return value

        config = TrackingConfig(TestConfig("ok"))
        app = A2UIServer(Agent("ui", config=config), transport=RestTransport(encoding="jsonl"), actions=[save])
        body: JsonObject = {
            "a2ui": [
                {"version": "v0.9", "action": {"name": "save", "context": {"value": "abc"}}},
                {"version": "v0.9", "action": {"name": "nonexistent", "context": {}}},
            ]
        }

        frames = await post_jsonl(app, body)

        assert frames == [{"text": "ok"}]
        action = save.action
        assert action.action_type == "event"
        assert action.name == "save"
        assert saved == ["abc"]
        [call] = config.calls
        assert call.input_texts == ("The user clicked the 'nonexistent' button. Context: {}",)
