# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Callable
from contextlib import nullcontext

import pytest
from prometheus_client import CollectorRegistry

from ag2 import Agent, Context
from ag2.config import ModelProvider
from ag2.events import HumanInputRequest, HumanMessage, ModelMessage, ModelResponse, ToolCallEvent, Usage
from ag2.exceptions import HumanInputFailedError
from ag2.middleware import MetricsMiddleware, RetryMiddleware
from ag2.testing import Gate, TestConfig, TrackingConfig


@pytest.fixture
def registry() -> CollectorRegistry:
    return CollectorRegistry()


def _assert_observation(
    registry: CollectorRegistry, counter: str, duration: str, labels: dict[str, str], **counter_labels: str
) -> None:
    assert registry.get_sample_value(counter, labels | counter_labels) == 1
    assert registry.get_sample_value(f"{duration}_count", labels) == 1
    seconds = registry.get_sample_value(f"{duration}_sum", labels)
    assert isinstance(seconds, float) and seconds >= 0


def test_rejects_multiple_metrics_middlewares_for_same_registry(registry: CollectorRegistry) -> None:
    metrics = MetricsMiddleware(registry)
    assert metrics.describe().config == {"registry": True}

    with pytest.raises(ValueError, match="same CollectorRegistry"):
        MetricsMiddleware(registry)


class _TransientError(Exception):
    pass


@pytest.mark.asyncio
class TestModelMetrics:
    @pytest.mark.parametrize(
        ("provider", "label"),
        [
            (ModelProvider.ANTHROPIC, "anthropic"),
            (ModelProvider.BEDROCK, "bedrock"),
            (ModelProvider.DASHSCOPE, "dashscope"),
            (ModelProvider.GEMINI, "gemini"),
            (ModelProvider.MISTRAL, "mistral"),
            (ModelProvider.OLLAMA, "ollama"),
            (ModelProvider.OPENAI, "openai"),
            (ModelProvider.TYPESAFE, "typesafe"),
            (ModelProvider.VERTEXAI, "vertexai"),
            (ModelProvider.XAI, "xai"),
            (ModelProvider.ZAI, "zai"),
        ],
    )
    async def test_records_success_and_tokens_by_configured_provider(
        self, registry: CollectorRegistry, provider: ModelProvider, label: str
    ) -> None:
        response = ModelResponse(
            ModelMessage("Hello!"),
            usage=Usage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                cache_read_input_tokens=3,
                cache_creation_input_tokens=2,
                cache_creation_extended_input_tokens=1,
                thinking_tokens=296,
            ),
            provider="response-provider",
            model="response-model",
            finish_reason="stop",
        )
        config = TestConfig(response, provider=provider, model="metrics-model")
        agent = Agent("llm", config=config, middleware=[MetricsMiddleware(registry)])

        await agent.ask("Hi")

        labels = {"agent": "llm", "provider": label, "model": "metrics-model"}
        _assert_observation(
            registry,
            "ag2_llm_calls_total",
            "ag2_llm_call_duration_seconds",
            labels | {"outcome": "success", "error_type": ""},
            finish_reason="stop",
        )
        expected = {
            "input": 10,
            "output": 5,
            "total": 15,
            "cache_read_input": 3,
            "cache_creation_input": 2,
            "cache_creation_extended_input": 1,
            "thinking": 296,
        }
        for token_type, count in expected.items():
            assert registry.get_sample_value("ag2_llm_tokens_total", labels | {"token_type": token_type}) == count

    async def test_model_failure_records_both_call_and_turn(self, registry: CollectorRegistry) -> None:
        config = TestConfig(ValueError("Fail"), provider=ModelProvider.OPENAI, model="test-model")
        agent = Agent("failed", config=config, middleware=[MetricsMiddleware(registry)])

        with pytest.raises(ValueError, match="Fail"):
            await agent.ask("Hi")

        labels = {"agent": "failed", "outcome": "error", "error_type": "ValueError"}
        _assert_observation(registry, "ag2_agent_turns_total", "ag2_agent_turn_duration_seconds", labels)
        _assert_observation(
            registry,
            "ag2_llm_calls_total",
            "ag2_llm_call_duration_seconds",
            labels | {"provider": "openai", "model": "test-model"},
            finish_reason="unknown",
        )

    @pytest.mark.parametrize(
        ("retry_first", "errors"),
        [pytest.param(True, 1, id="each-attempt"), pytest.param(False, None, id="final-outcome-only")],
    )
    async def test_only_metrics_inside_retry_see_failed_attempts(
        self, registry: CollectorRegistry, retry_first: bool, errors: int | None
    ) -> None:
        response = ModelResponse(ModelMessage("Hello!"), finish_reason="stop")
        config = TrackingConfig(
            TestConfig(_TransientError("Fail"), response, provider=ModelProvider.OPENAI, model="retry")
        )
        retry = RetryMiddleware(max_retries=1, retry_on=(_TransientError,))
        metrics = MetricsMiddleware(registry)
        agent = Agent("retrying", config=config, middleware=[retry, metrics] if retry_first else [metrics, retry])

        await agent.ask("Hi")

        assert len(config.calls) == 2
        labels = {"agent": "retrying", "provider": "openai", "model": "retry"}
        failed = labels | {"outcome": "error", "finish_reason": "unknown", "error_type": "_TransientError"}
        succeeded = labels | {"outcome": "success", "finish_reason": "stop", "error_type": ""}
        assert registry.get_sample_value("ag2_llm_calls_total", failed) == errors
        assert registry.get_sample_value("ag2_llm_calls_total", succeeded) == 1

    async def test_normalizes_missing_finish_reason_and_omits_zero_tokens(self, registry: CollectorRegistry) -> None:
        usage = Usage(
            prompt_tokens=0,
            completion_tokens=5,
            cache_read_input_tokens=0,
            cache_creation_extended_input_tokens=0,
            thinking_tokens=0,
        )
        response = ModelResponse(ModelMessage("Hello!"), usage=usage, finish_reason=None)
        config = TestConfig(response, provider=ModelProvider.OPENAI, model="test-model")
        agent = Agent("normalize", config=config, middleware=[MetricsMiddleware(registry)])

        await agent.ask("Hi")

        labels = {"agent": "normalize", "provider": "openai", "model": "test-model"}
        success = labels | {"outcome": "success", "finish_reason": "unknown", "error_type": ""}
        assert registry.get_sample_value("ag2_llm_calls_total", success) == 1
        assert registry.get_sample_value("ag2_llm_tokens_total", labels | {"token_type": "output"}) == 5
        for token_type in ("input", "cache_read_input", "cache_creation_extended_input", "thinking"):
            assert registry.get_sample_value("ag2_llm_tokens_total", labels | {"token_type": token_type}) is None

    async def test_records_successful_turn(self, registry: CollectorRegistry) -> None:
        config = TestConfig(ModelResponse(ModelMessage("Hello!")), provider=ModelProvider.OPENAI, model="test-model")
        agent = Agent("turn", config=config, middleware=[MetricsMiddleware(registry)])

        await agent.ask("Hi")

        labels = {"agent": "turn", "outcome": "success", "error_type": ""}
        _assert_observation(registry, "ag2_agent_turns_total", "ag2_agent_turn_duration_seconds", labels)

    async def test_cancelled_call_without_model_metadata(self, registry: CollectorRegistry) -> None:
        gate = Gate()
        agent = Agent("paused", config=TestConfig(gate, "never reached"), middleware=[MetricsMiddleware(registry)])

        async with asyncio.TaskGroup() as group:
            task = group.create_task(agent.ask("Hi"))
            await gate.wait_until_running()
            task.cancel()

        assert task.cancelled() and gate.cancelled
        labels = {"agent": "paused", "outcome": "error", "error_type": "CancelledError"}
        _assert_observation(registry, "ag2_agent_turns_total", "ag2_agent_turn_duration_seconds", labels)
        _assert_observation(
            registry,
            "ag2_llm_calls_total",
            "ag2_llm_call_duration_seconds",
            labels | {"provider": "unknown", "model": "unknown"},
            finish_reason="unknown",
        )


async def _collect_human_input(context: Context) -> str:
    return await context.input("Enter input", timeout=1.0)


def _return_human_input(event: HumanInputRequest) -> HumanMessage:
    return HumanMessage(content=f"User input for {event.content}")


def _raise_timeout(_: HumanInputRequest) -> HumanMessage:
    raise TimeoutError("input timed out")


def _raise_cancelled(_: HumanInputRequest) -> HumanMessage:
    raise asyncio.CancelledError


def _input_agent(
    registry: CollectorRegistry,
    hook: Callable[[HumanInputRequest], HumanMessage],
    provider: ModelProvider = ModelProvider.OPENAI,
) -> Agent[str]:
    call = ToolCallEvent(name="_collect_human_input", arguments="{}")
    return Agent(
        "human",
        config=TestConfig(call, "Done", provider=provider, model="test-model"),
        tools=[_collect_human_input],
        hitl_hook=hook,
        middleware=[MetricsMiddleware(registry)],
    )


def successful_tool() -> str:
    return "result"


def failing_tool() -> str:
    raise ValueError("boom")


@pytest.mark.asyncio
class TestInteractionMetrics:
    async def test_human_input_success(self, registry: CollectorRegistry) -> None:
        agent = _input_agent(registry, _return_human_input, ModelProvider.ANTHROPIC)

        await agent.ask("Ask for input")

        labels = {"agent": "human", "outcome": "success", "error_type": ""}
        _assert_observation(registry, "ag2_human_input_requests_total", "ag2_human_input_duration_seconds", labels)

    async def test_records_original_hook_error_before_context_wraps_it(self, registry: CollectorRegistry) -> None:
        agent = _input_agent(registry, _raise_timeout)

        with pytest.raises(HumanInputFailedError) as caught:
            await agent.ask("Ask for input")

        assert isinstance(caught.value.cause, TimeoutError)
        labels = {"agent": "human", "outcome": "error", "error_type": "TimeoutError"}
        _assert_observation(registry, "ag2_human_input_requests_total", "ag2_human_input_duration_seconds", labels)

    async def test_cancelled_input_counts_as_an_error(self, registry: CollectorRegistry) -> None:
        agent = _input_agent(registry, _raise_cancelled)

        with pytest.raises(asyncio.CancelledError):
            await agent.ask("Ask for input")

        labels = {"agent": "human", "outcome": "error", "error_type": "CancelledError"}
        _assert_observation(registry, "ag2_human_input_requests_total", "ag2_human_input_duration_seconds", labels)

    @pytest.mark.parametrize(("tool", "error"), [(successful_tool, None), (failing_tool, ValueError)])
    async def test_tool_execution(
        self, registry: CollectorRegistry, tool: Callable[[], str], error: type[ValueError] | None
    ) -> None:
        call = ToolCallEvent(name=tool.__name__, arguments="{}")
        agent = Agent(
            "tools",
            config=TestConfig(call, "Done", provider=ModelProvider.OPENAI, model="test-model"),
            tools=[tool],
            middleware=[MetricsMiddleware(registry)],
        )

        with pytest.raises(error, match="boom") if error else nullcontext():
            await agent.ask(f"Call {tool.__name__}")

        labels = {
            "agent": "tools",
            "tool": tool.__name__,
            "outcome": "error" if error else "success",
            "error_type": "ValueError" if error else "",
        }
        _assert_observation(registry, "ag2_tool_calls_total", "ag2_tool_duration_seconds", labels)
