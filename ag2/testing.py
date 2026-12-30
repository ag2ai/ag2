# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self, TypeAlias
from unittest.mock import MagicMock

from ag2 import Context
from ag2.config import LLMClient, ModelConfig, ModelProvider
from ag2.eval._types import Winner
from ag2.eval.dataset.task import Task
from ag2.eval.pairwise import PairwiseOutcome
from ag2.eval.trace import Trace
from ag2.events import (
    BaseEvent,
    BuiltinToolCallEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
)
from ag2.exceptions import FilesAPIUnsupportedError
from ag2.files import FileContent, UploadedFile
from ag2.tools.schemas import ToolSchema

if TYPE_CHECKING:
    from ag2.files.protocol import FilesClient

__all__ = (
    "Gate",
    "ModelCall",
    "TestComparator",
    "TestConfig",
    "TestFilesClient",
    "TrackingConfig",
    "Turn",
)

Turn: TypeAlias = "str | ModelResponse | ToolCallEvent | Iterable[ToolCallEvent] | BaseEvent | BaseException | Gate"
"""One scripted LLM turn.

* ``str`` — the model replies with that text.
* ``ToolCallEvent`` (or an iterable of them) — the model calls tools.
* ``ModelResponse`` — the response, spelled out in full.
* ``BaseException`` — the call fails with it, the way a provider client would.
* ``Gate`` — pause inside the model call, then continue the script on release.
* any other ``BaseEvent`` — published to the stream *during* the turn, exactly as
  a provider client streams chunks or reasoning, then the script is read on for
  whatever ends the turn.
"""


class Gate:
    """Pause async work at a known point in a test.

    Use ``await gate.pause()`` in a tool or middleware, or pass the gate to
    :class:`TestConfig` to pause a model call without ending the turn::

        gate = Gate()
        agent = Agent("worker", config=TestConfig(gate, "done"))
        task = asyncio.create_task(agent.ask("go"))
        await gate.wait_until_running()
        gate.release()
        reply = await task

    ``running`` counts calls currently paused, ``peak`` is the largest number
    paused at once, and ``cancelled`` records whether any waiter was cancelled.
    Once released, the gate stays open. Use a new gate for the next pause.
    """

    def __init__(self) -> None:
        self.running = 0
        self.peak = 0
        self.cancelled = False
        self._entered = asyncio.Event()
        self._released = asyncio.Event()

    @property
    def entered(self) -> bool:
        """Whether a caller has ever paused here, even if it was later cancelled."""
        return self.peak > 0

    async def wait_until_running(self, count: int = 1, *, timeout: float = 5.0) -> None:
        """Wait until at least ``count`` calls are paused at this gate."""
        async with asyncio.timeout(timeout):
            while self.running < count:
                self._entered.clear()
                await self._entered.wait()

    def release(self) -> None:
        """Resume all waiting calls and let future calls pass through."""
        self._released.set()

    async def pause(self) -> None:
        """Wait for release, propagating cancellation to the caller."""
        if self._released.is_set():
            return
        self.running += 1
        self.peak = max(self.peak, self.running)
        self._entered.set()
        try:
            await self._released.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.running -= 1


class TestClient(LLMClient):
    __test__ = False

    def __init__(
        self,
        *events: "Turn",
        raise_tool_errors: bool = True,
    ) -> None:
        self.events = iter(events)
        self.raise_tool_errors = raise_tool_errors

    async def __call__(
        self,
        messages: Sequence[BaseEvent],
        context: Context,
        **kwargs: Any,
    ) -> ModelResponse:
        if self.raise_tool_errors:
            for m in messages:
                if isinstance(m, ToolErrorEvent):
                    raise m.error

        while True:
            scripted = next(self.events)

            if isinstance(scripted, Gate):
                await scripted.pause()
                continue

            if isinstance(scripted, BaseException):
                raise scripted

            if isinstance(scripted, str):
                message = ModelMessage(scripted)
                await context.send(message)
                return ModelResponse(message)

            if isinstance(scripted, ModelResponse):
                return scripted

            # A builtin call is not a request for the agent to run a tool: the
            # provider ran it, and the client only publishes it. It falls through
            # to the branch below.
            if isinstance(scripted, ToolCallEvent) and not isinstance(scripted, BuiltinToolCallEvent):
                return ModelResponse(tool_calls=ToolCallsEvent([scripted]))

            if isinstance(scripted, BaseEvent):
                # Anything else a provider publishes mid-turn — a streamed chunk,
                # reasoning, server-side tool activity. It does not end the turn,
                # so keep reading the script for what does.
                await context.send(scripted)
                continue

            return ModelResponse(tool_calls=ToolCallsEvent(list(scripted)))


@dataclass(frozen=True, slots=True)
class ModelCall:
    """What the framework handed the LLM for one attempt.

    ``messages`` is a detached snapshot of the complete ordered input, including
    mutable event payloads. It does not participate in equality, preserving
    comparisons with settings-only ``ModelCall`` values constructed by callers.
    """

    prompt: tuple[str, ...]
    tools: tuple[ToolSchema, ...]
    dependencies: Mapping[Any, Any]
    variables: Mapping[Any, Any]
    messages: tuple[BaseEvent, ...] = field(default=(), compare=False)

    @property
    def input_texts(self) -> tuple[str, ...]:
        """Text parts of all model requests in this call, including replayed history."""
        return tuple(
            part.content
            for message in self.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, TextInput)
        )


class TrackingClient(LLMClient):
    def __init__(self, client: LLMClient, mock: MagicMock, calls: list[ModelCall] | None = None) -> None:
        self.client = client
        self.mock = mock
        self.calls = calls if calls is not None else []

    async def __call__(
        self,
        messages: Sequence[BaseEvent],
        context: Context,
        **kwargs: Any,
    ) -> ModelResponse:
        self.mock(messages[-1])
        tools = tuple(kwargs.get("tools", ()))
        if "tools" in kwargs:
            kwargs["tools"] = tools
        self.calls.append(
            ModelCall(
                prompt=tuple(context.prompt),
                tools=tools,
                dependencies=dict(context.dependencies),
                variables=dict(context.variables),
                messages=deepcopy(tuple(messages)),
            )
        )
        return await self.client(messages, context=context, **kwargs)


class TrackingConfig(ModelConfig):
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.mock = MagicMock()
        self.calls: list[ModelCall] = []

    @property
    def provider(self) -> ModelProvider:
        return self.config.provider

    @property
    def model(self) -> str | None:
        return self.config.model

    def copy(self) -> Self:
        return self

    def create(self) -> TrackingClient:
        return TrackingClient(self.config.create(), self.mock, self.calls)

    def create_files_client(self) -> "FilesClient":
        raise FilesAPIUnsupportedError(type(self).__name__)


class TestFilesClient:
    """In-memory Files API: what is uploaded can be read, listed and deleted.

    Pass it to ``TestConfig(files=...)`` to exercise ``FilesAPI`` without a provider.
    Provider-specific upload options are accepted and ignored, as real clients do
    with options they do not recognize.
    """

    __test__ = False

    def __init__(self) -> None:
        self._files: dict[str, tuple[UploadedFile, bytes]] = {}
        self._uploads = 0

    async def upload(self, data: bytes, filename: str, purpose: str | None = None, **options: Any) -> UploadedFile:
        self._uploads += 1
        uploaded = UploadedFile(
            file_id=f"file-{self._uploads}",
            filename=filename,
            bytes_count=len(data),
            purpose=purpose,
        )
        self._files[uploaded.file_id] = (uploaded, data)
        return uploaded

    async def read(self, file_id: str) -> FileContent:
        uploaded, data = self._files[file_id]
        return FileContent(name=uploaded.filename, data=data)

    async def list(self) -> list[UploadedFile]:
        return [uploaded for uploaded, _ in self._files.values()]

    async def delete(self, file_id: str) -> None:
        del self._files[file_id]


class TestConfig(ModelConfig):
    __test__ = False

    def __init__(
        self,
        *events: "Turn",
        provider: ModelProvider | None = None,
        model: str | None = None,
        raise_tool_errors: bool = True,
        files: TestFilesClient | None = None,
        persistent: bool = False,
    ) -> None:
        """Script the LLM, one :data:`Turn` per positional event.

        Events that only *publish* (chunks, reasoning, builtin tool activity) do
        not consume a turn — they are sent to the stream and the next scripted
        event is read straight away, so a single turn can stream and then fail::

            TestConfig(ModelMessageChunk("Tok"), TimeoutError("dropped"), "Recovered")

        ``raise_tool_errors`` (default ``True``) re-raises any ``ToolErrorEvent``
        it finds in the history, which is the convenient way to assert that a
        tool blew up. Set it to ``False`` to model a *real* provider, which is
        handed a failed tool call as an ordinary result and carries on: a test
        asserting that something **ends the turn** needs that, or it is
        asserting this double's behaviour rather than the agent's.

        ``files`` backs ``FilesAPI(config)``; without it the Files API is unsupported.

        By default every ``ask`` replays the script from its first turn. With
        ``persistent=True`` all asks share one script and each reads on where
        the previous one stopped — for code that asks the same agent several
        times, such as a judge called once per order::

            TestConfig("first", "second", persistent=True)

        Every agent built from the same persistent config reads that one script,
        so concurrent asks take turns in whatever order they reach the model.
        """
        self.events = events
        self._persistent = persistent
        self._client: TestClient | None = None
        self._files = files
        self._provider = provider
        self._model = model
        self._raise_tool_errors = raise_tool_errors

    @property
    def provider(self) -> ModelProvider:
        if not self._provider:
            raise NotImplementedError
        return self._provider

    @property
    def model(self) -> str:
        if not self._model:
            raise NotImplementedError
        return self._model

    def copy(self) -> Self:
        return self

    def create(self) -> TestClient:
        if not self._persistent:
            return TestClient(*self.events, raise_tool_errors=self._raise_tool_errors)
        if self._client is None:
            self._client = TestClient(*self.events, raise_tool_errors=self._raise_tool_errors)
        return self._client

    def create_files_client(self) -> "FilesClient":
        if self._files is None:
            raise FilesAPIUnsupportedError(type(self).__name__)
        return self._files


class TestComparator:
    """A pairwise comparator that returns a fixed winner per ``task_id``.

    Tasks without a scripted winner come out as a tie. Use it to test what is
    built on pairwise outcomes — tallies, win-rates, agreement — without a
    judge model::

        TestComparator("quality", {"t1": "b", "t2": "a"})
    """

    __test__ = False

    def __init__(self, key: str, winners: Mapping[str, Winner]) -> None:
        self.key = key
        self._winners = winners

    async def compare(
        self,
        *,
        task: Task,
        trace_a: Trace,
        trace_b: Trace,
        reference_outputs: dict[str, Any] | None,
    ) -> PairwiseOutcome:
        return PairwiseOutcome(winner=self._winners.get(task.task_id, "tie"))
