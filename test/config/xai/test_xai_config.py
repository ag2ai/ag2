# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict

import pytest
from dirty_equals import IsPartialDict
from xai_sdk.chat import user
from xai_sdk.proto import chat_pb2

from ag2 import Agent
from ag2.config import ModelProvider, XAIConfig
from ag2.config.xai import XAIClient, XAIFilesClient

from ._helpers import ChatServer, completion


def test_defaults() -> None:
    config = XAIConfig(model="grok-4-fast")

    assert config.provider is ModelProvider.XAI
    assert asdict(config) == IsPartialDict({
        "api_host": "api.x.ai",
        "timeout": None,
        "api_key": None,
        "streaming": False,
        "temperature": None,
        "max_tokens": None,
        "reasoning_effort": None,
        "include": None,
    })


def test_copy_without_overrides_returns_new_equal_instance() -> None:
    config = XAIConfig(model="grok-4-fast", temperature=0.2, streaming=True)

    copied = config.copy()

    assert copied == config
    assert copied is not config


def test_copy_applies_overrides_without_mutating_original() -> None:
    config = XAIConfig(model="grok-4-fast", api_key="key", temperature=0.2, max_tokens=50)

    copied = config.copy(model="grok-4.20", temperature=0.8, streaming=True, api_key=None)

    assert copied == XAIConfig(model="grok-4.20", temperature=0.8, streaming=True, max_tokens=50)
    assert config == XAIConfig(model="grok-4-fast", api_key="key", temperature=0.2, max_tokens=50)


@pytest.mark.asyncio
class TestXAIConfig:
    async def test_client_factories(self, xai_config: XAIConfig) -> None:
        assert isinstance(xai_config.create(), XAIClient)
        assert isinstance(xai_config.create_files_client(), XAIFilesClient)

    async def test_generation_options_reach_sdk(self, xai_config: XAIConfig, chat_server: ChatServer) -> None:
        chat_server.responses = [completion("ok")]
        config = xai_config.copy(
            temperature=0,
            top_p=0.75,
            seed=123,
            max_tokens=64,
            stop=["END"],
            reasoning_effort="high",
            include=["verbose_streaming", "code_execution_call_output"],
            parallel_tool_calls=False,
            store_messages=True,
            use_encrypted_content=True,
            previous_response_id="response-1",
        )

        reply = await Agent("assistant", config=config).ask("hi")

        assert reply.body == "ok"
        assert chat_server.requests == [
            chat_pb2.GetCompletionsRequest(
                messages=[user("hi")],
                model="grok-4-fast",
                n=1,
                temperature=0,
                top_p=0.75,
                seed=123,
                max_tokens=64,
                stop=["END"],
                reasoning_effort=chat_pb2.EFFORT_HIGH,
                include=[chat_pb2.INCLUDE_OPTION_VERBOSE_STREAMING, chat_pb2.INCLUDE_OPTION_CODE_EXECUTION_CALL_OUTPUT],
                parallel_tool_calls=False,
                store_messages=True,
                use_encrypted_content=True,
                previous_response_id="response-1",
            )
        ]

    async def test_end_user_safety_controls(self, xai_config: XAIConfig, chat_server: ChatServer) -> None:
        chat_server.responses = [completion("ok")]
        config = xai_config.copy(
            safety_identifier="user-7f3a9c",
            guidelines=[
                {"type": "policy", "category": "violence", "behavior": "decline"},
                {"type": "policy", "category": "profanity", "behavior": "decline"},
            ],
        )

        reply = await Agent("assistant", config=config).ask("hi")

        assert reply.body == "ok"
        assert chat_server.requests == [
            chat_pb2.GetCompletionsRequest(
                messages=[user("hi")],
                model="grok-4-fast",
                n=1,
                safety_identifier="user-7f3a9c",
                guidelines=[
                    chat_pb2.Guideline(
                        policy=chat_pb2.PolicyGuideline(
                            category=chat_pb2.GUIDELINE_CATEGORY_VIOLENCE,
                            behavior=chat_pb2.GUIDELINE_BEHAVIOR_DECLINE,
                        )
                    ),
                    chat_pb2.Guideline(
                        policy=chat_pb2.PolicyGuideline(
                            category=chat_pb2.GUIDELINE_CATEGORY_PROFANITY,
                            behavior=chat_pb2.GUIDELINE_BEHAVIOR_DECLINE,
                        )
                    ),
                ],
            )
        ]
