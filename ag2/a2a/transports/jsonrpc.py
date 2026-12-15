# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Awaitable, Callable

from a2a.plugins import PluginManager
from a2a.server.agent_execution import AgentExecutor
from a2a.server.cluster import TaskEventStream, VersionedTaskStore
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.tasks import (
    PushNotificationConfigStore,
    PushNotificationSender,
    TaskStore,
)
from a2a.types import AgentCard
from starlette.applications import Starlette
from starlette.routing import BaseRoute

from ._common import (
    DEFAULT_AGENT_CARD_PATH,
    LEGACY_AGENT_CARD_PATH,
    CardModifier,
    CardSigner,
    ExtendedCardModifier,
    build_default_handler,
    prepare_public_card,
    sign_card,
    wrap_card_modifier,
    wrap_extended_card_modifier,
)
from ._routes import build_card_routes_with_legacy


def build_jsonrpc_asgi(
    *,
    agent_executor: AgentExecutor,
    agent_card: AgentCard,
    extended_agent_card: AgentCard | None = None,
    card_modifier: CardModifier | None = None,
    extended_card_modifier: ExtendedCardModifier | None = None,
    card_signer: CardSigner | None = None,
    task_store: TaskStore | VersionedTaskStore | None = None,
    event_stream: TaskEventStream | None = None,
    push_config_store: PushNotificationConfigStore | None = None,
    push_sender: PushNotificationSender | None = None,
    push_url_validator: Callable[[str], Awaitable[bool]] | None = None,
    validate_input_modes: bool = False,
    plugins: PluginManager | None = None,
    rpc_url: str = "/",
    card_url: str = DEFAULT_AGENT_CARD_PATH,
    legacy_card_url: str | None = LEGACY_AGENT_CARD_PATH,
    card_cache_control: str | None = None,
) -> Starlette:
    """Starlette ASGI app exposing JSON-RPC dispatch + agent-card discovery."""
    agent_card = prepare_public_card(
        agent_card,
        extended=extended_agent_card is not None,
        push=push_config_store is not None,
        signer=card_signer,
    )
    if extended_agent_card is not None:
        extended_agent_card = sign_card(extended_agent_card, card_signer)
    card_modifier = wrap_card_modifier(card_modifier, card_signer)
    extended_card_modifier = wrap_extended_card_modifier(extended_card_modifier, card_signer)
    handler = build_default_handler(
        agent_executor=agent_executor,
        agent_card=agent_card,
        extended_agent_card=extended_agent_card,
        extended_card_modifier=extended_card_modifier,
        task_store=task_store,
        event_stream=event_stream,
        push_config_store=push_config_store,
        push_sender=push_sender,
        push_url_validator=push_url_validator,
        validate_input_modes=validate_input_modes,
        plugins=plugins,
    )
    routes: list[BaseRoute] = list(create_jsonrpc_routes(handler, rpc_url=rpc_url))
    routes.extend(
        build_card_routes_with_legacy(
            agent_card,
            card_modifier=card_modifier,
            card_url=card_url,
            legacy_card_url=legacy_card_url,
            cache_control=card_cache_control,
        ),
    )
    return Starlette(routes=routes)
