# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""The AG2-side ACP client.

``BridgeState`` holds all the behavior (update routing, per-turn output buffer,
mediated ``fs/*``, permission resolution). ``make_bridge`` wraps a ``BridgeState``
in a concrete :class:`ACPBridge` (an ``acp.Client``) — the object passed to
``spawn_agent_process`` and bound to the connection for the whole run.
"""

import asyncio
import os
import signal
from collections.abc import Awaitable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, overload

import acp
from acp import schema
from acp.connection import StreamDirection, StreamEvent
from acp.core import ClientSideConnection
from acp.meta import AGENT_METHODS, CLIENT_METHODS

from ag2.events.types import BinaryResult, ModelMessage, Usage
from ag2.exceptions import HumanInputError

from .dispatch import InOrderUpdates
from .elicitation import resolve_elicitation_response
from .mappers import block_text, block_to_files, map_session_update, map_usage
from .permissions import resolve_permission_option_id
from .types import SessionUpdate

if TYPE_CHECKING:
    from acp._transport import Transport

    from ag2.context import ConversationContext

    from .config import ACPConfig


def _confine(fs_root: str, path: str) -> str:
    """Resolve ``path`` under ``fs_root``; raise ``PermissionError`` if it escapes."""
    root = os.path.realpath(fs_root)
    full = os.path.realpath(path if os.path.isabs(path) else os.path.join(root, path))
    if full != root and not full.startswith(root + os.sep):
        raise PermissionError(f"path {path!r} escapes fs_root {fs_root!r}")
    return full


def _signal_name(num: int) -> str:
    try:
        return signal.Signals(num).name
    except ValueError:
        return f"SIG{num}"


class _Terminal:
    """One running command, with capped output capture."""

    def __init__(self, proc: asyncio.subprocess.Process, output_byte_limit: int | None) -> None:
        self.proc = proc
        self.limit = output_byte_limit
        self.buf = bytearray()
        self.truncated = False
        self._reader: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._reader = asyncio.ensure_future(self._read())

    async def _read(self) -> None:
        stream = self.proc.stdout
        if stream is None:
            return
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                break
            self.buf.extend(chunk)
            if self.limit is not None and len(self.buf) > self.limit:
                # ACP retains the newest output. Skip any UTF-8 continuation
                # bytes at the cut so the retained text starts on a character.
                start = len(self.buf) - self.limit
                while start < len(self.buf) and self.buf[start] & 0xC0 == 0x80:
                    start += 1
                del self.buf[:start]
                self.truncated = True

    def exit_status(self) -> schema.TerminalExitStatus | None:
        rc = self.proc.returncode
        if rc is None:
            return None
        if rc < 0:
            return schema.TerminalExitStatus(exit_code=None, signal=_signal_name(-rc))
        return schema.TerminalExitStatus(exit_code=rc, signal=None)

    async def wait(self) -> schema.TerminalExitStatus:
        await self.proc.wait()
        if self._reader is not None:
            await self._reader
        return self.exit_status() or schema.TerminalExitStatus(exit_code=None, signal=None)

    def kill(self) -> None:
        try:
            if self.proc.returncode is None:
                self.proc.kill()
        except ProcessLookupError:
            pass


class TerminalManager:
    """Run commands on behalf of the agent, confined under ``fs_root``."""

    def __init__(self, fs_root: str) -> None:
        self.fs_root = fs_root
        self._terminals: dict[str, _Terminal] = {}
        self._counter = 0

    def _get(self, terminal_id: str) -> _Terminal:
        return self._terminals[terminal_id]

    async def create(
        self,
        command: str,
        args: list[str] | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        output_byte_limit: int | None = None,
    ) -> str:
        work_cwd = _confine(self.fs_root, cwd) if cwd else os.path.realpath(self.fs_root)
        proc = await asyncio.create_subprocess_exec(
            command,
            *(args or []),
            cwd=work_cwd,
            env={**os.environ, **env} if env else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        term = _Terminal(proc, output_byte_limit)
        term.start()
        self._counter += 1
        terminal_id = f"term-{self._counter}"
        self._terminals[terminal_id] = term
        return terminal_id

    def output(self, terminal_id: str) -> tuple[str, bool, schema.TerminalExitStatus | None]:
        term = self._get(terminal_id)
        return term.buf.decode(errors="replace"), term.truncated, term.exit_status()

    async def wait(self, terminal_id: str) -> schema.TerminalExitStatus:
        return await self._get(terminal_id).wait()

    async def kill(self, terminal_id: str) -> None:
        self._get(terminal_id).kill()

    async def release(self, terminal_id: str) -> None:
        term = self._terminals.pop(terminal_id, None)
        if term is not None:
            term.kill()


class BridgeState:
    """Run-scoped state and behavior for the ACP client."""

    def __init__(self, config: "ACPConfig") -> None:
        self.config = config
        self.context: ConversationContext | None = None  # updated by ACPClient before each turn
        # One entry per message the agent sent, each reassembled from its own chunks.
        self._turn_messages: list[str] = []
        self._current_message_id: str | None = None
        self._turn_files: list[BinaryResult] = []
        self._turn_worked = False
        # Set when a tool served over the gateway asked a human and could not
        # reach one. The gateway runs each ``tools/call`` on the HTTP server's
        # own task, so it cannot raise into the task awaiting ``session/prompt``;
        # this is how the failure crosses over. See :meth:`fail_channel`.
        self.channel_failure: HumanInputError | None = None
        self.channel_failed = asyncio.Event()
        self.terminals = TerminalManager(config.fs_root or config.cwd)
        # Owned here rather than per-connection: it orders the updates of whatever
        # connection this bridge is currently serving, and only one is ever live.
        self.updates = InOrderUpdates()

    def begin_turn(self) -> None:
        self._turn_messages = []
        self._current_message_id = None
        self._turn_files = []
        self._turn_worked = False
        self.channel_failure = None
        self.channel_failed.clear()

    def fail_channel(self, error: "HumanInputError") -> None:
        """Record that this turn's human-input channel failed, and stop the turn.

        First one wins: a batch of tools can each hit a dead channel, and the
        first is the one that describes what happened — the ones after it are
        being cancelled, not diagnosing anything. Setting the event is what lets
        the client stop the agent instead of waiting out a prompt whose answer
        is already known to be worthless.
        """
        if self.channel_failure is None:
            self.channel_failure = error
        self.channel_failed.set()

    @property
    def turn_messages(self) -> list[str]:
        return list(self._turn_messages)

    @property
    def turn_files(self) -> list[BinaryResult]:
        return list(self._turn_files)

    @property
    def turn_worked(self) -> bool:
        """Whether the agent did anything this turn beyond replying with text.

        Thoughts, tool calls and plans all count. Session-scoped updates (mode,
        available commands, usage) do not — they arrive even on a turn where the
        agent never ran, so counting them would mask exactly the case this
        tracks: a turn that produced nothing at all.
        """
        return self._turn_worked

    async def handle_update(self, update: SessionUpdate) -> None:
        """Route one ``session/update`` to the stream + accumulate agent output."""
        if isinstance(update, schema.AgentMessageChunk):
            closed = self._add_message_text(block_text(update.content), update.message_id)
            if closed is not None and self.context is not None:
                # Close the previous message before its successor's chunks go out:
                # consumers read a `ModelMessage` as the end of the chunks before it.
                await self.context.send(ModelMessage(closed))
            self._turn_files.extend(block_to_files(update.content))
        if isinstance(
            update,
            schema.AgentThoughtChunk
            | schema.ToolCallStart
            | schema.ToolCallProgress
            | schema.AgentPlanUpdate
            | schema.AgentPlanContentUpdate,
        ):
            self._turn_worked = True
        event = map_session_update(update)
        if event is not None and self.context is not None:
            await self.context.send(event)

    def _add_message_text(self, text: str, message_id: str | None) -> str | None:
        """File a chunk's text under the message it belongs to.

        Chunks are the pieces of one message, so they are put back together; a chunk
        that names a different message starts the next one rather than being run into
        it. An agent that names no message gets all of a turn's chunks as one message.

        Returns the text of the message this chunk closes, if it starts a new one
        after an earlier message of the turn. The turn's last message is never
        closed here: the client closes it once the turn is over.
        """
        if not text:
            return None
        if self._turn_messages and message_id == self._current_message_id:
            self._turn_messages[-1] += text
            return None
        closed = self._turn_messages[-1] if self._turn_messages else None
        self._turn_messages.append(text)
        self._current_message_id = message_id
        return closed

    @property
    def _fs_root(self) -> str:
        return self.config.fs_root or self.config.cwd

    def read_text_file(self, path: str, line: int | None = None, limit: int | None = None) -> str:
        full = _confine(self._fs_root, path)
        with open(full, encoding="utf-8") as f:
            lines = f.readlines()
        if line is not None:
            lines = lines[line - 1 :]
        if limit is not None:
            lines = lines[:limit]
        return "".join(lines)

    def write_text_file(self, content: str, path: str) -> None:
        full = _confine(self._fs_root, path)
        parent = os.path.dirname(full)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)

    async def resolve_permission(
        self, options: list[schema.PermissionOption], tool_call: schema.ToolCallUpdate
    ) -> str | None:
        return await resolve_permission_option_id(self.config.permission_policy, options, tool_call, self.context)

    async def resolve_elicitation(self, message: str, mode: schema.ElicitationMode) -> schema.CreateElicitationResponse:
        return await resolve_elicitation_response(self.config.elicitation_policy, message, mode, self.context)


class _PromptUsage:
    """Counts for one prompt, including its response while the SDK drains chunk handlers."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.total = Usage()
        self.request_id: int | str | None = None
        self._responses: dict[int | str, Usage] = {}

    async def snapshot(self, request_id: int | str) -> None:
        # The SDK queues this coroutine after earlier notification handlers, even
        # when it reads them in one batch. HTTP may acknowledge the POST (and
        # expose its request ID) only *after* the SSE response has arrived.
        self._responses.setdefault(request_id, self.total)

    def result(self, *, completed: bool) -> Usage:
        if self.request_id is not None and self.request_id in self._responses:
            return self._responses[self.request_id]
        # Direct, in-process connections have no observer. Never charge a
        # partial turn on a hard stop without a matching response.
        return self.total if completed else Usage()


class ACPBridge(acp.Client):
    """Concrete ``acp.Client`` that routes ACP callbacks into a ``BridgeState``."""

    def __init__(self, state: BridgeState) -> None:
        self.state = state
        self.turn_usage = Usage()
        self._active: _PromptUsage | None = None
        self._at_receipt: ContextVar[_PromptUsage | None] = ContextVar("acp_prompt_at_receipt")

    @contextmanager
    def track_usage(self, session_id: str) -> Generator[None]:
        prompt = self._active = _PromptUsage(session_id)
        completed = False
        try:
            yield
            completed = True
        finally:
            self._active = None
            self.turn_usage = prompt.result(completed=completed)

    def observe_prompt(self, event: StreamEvent) -> Awaitable[None] | None:
        message = event.message
        if event.direction == StreamDirection.INCOMING and message.get("method") == CLIENT_METHODS["session_update"]:
            # The SDK calls us synchronously before creating the notification task.
            # That task inherits this context, even if a new prompt starts before
            # it runs. Leave decoding and validation to the SDK's typed handler.
            self._at_receipt.set(self._active)
            return None
        request_id = message.get("id")
        if self._active is None or not isinstance(request_id, int | str) or isinstance(request_id, bool):
            return None
        if event.direction == StreamDirection.OUTGOING:
            if message.get("method") == AGENT_METHODS["session_prompt"]:
                self._active.request_id = request_id
        elif "method" not in message and "result" in message:
            return self._active.snapshot(request_id)
        return None

    async def session_update(self, session_id: str, update: SessionUpdate, **kwargs: Any) -> None:
        if isinstance(update, schema.SessionUpdateTokenUsage):
            # Direct in-process calls have no receive loop or observer.
            prompt = self._at_receipt.get(self._active)
            if prompt is not None and prompt is self._active and session_id == prompt.session_id:
                prompt.total += map_usage(update.usage)
            return
        # Serialized: the SDK spawns a task per notification, so without this the
        # handlers can interleave and chunks land out of order (see `dispatch`).
        async with self.state.updates.in_order():
            await self.state.handle_update(update)

    async def request_permission(
        self,
        session_id: str,
        tool_call: schema.ToolCallUpdate,
        options: list[schema.PermissionOption],
        **kwargs: Any,
    ) -> schema.RequestPermissionResponse:
        chosen = await self.state.resolve_permission(options, tool_call)
        if chosen is None:
            return schema.RequestPermissionResponse(outcome=schema.DeniedOutcome(outcome="cancelled"))
        return schema.RequestPermissionResponse(outcome=schema.AllowedOutcome(option_id=chosen, outcome="selected"))

    async def create_elicitation(
        self, message: str, mode: schema.ElicitationMode, **kwargs: Any
    ) -> schema.CreateElicitationResponse:
        """Answer the agent's question — accept, decline or cancel.

        ``mode`` is ``acp``'s own union of the four form/url × session/request
        models, which is what its router validates before dispatching here. The
        rendering still guards with ``isinstance``: a mode a later protocol release
        adds is declined rather than raising, so an agent using a newer mode falls
        back instead of seeing a transport failure.
        """
        return await self.state.resolve_elicitation(message, mode)

    async def complete_elicitation(self, elicitation_id: str, **kwargs: Any) -> None:
        """Accept the agent's ``elicitation/complete`` and do nothing with it.

        It signals that an out-of-band ``url``-mode flow finished. AG2 waits on
        the *human's* confirmation rather than on this notification (the human is
        the one who knows the flow really completed), so there is nothing to act
        on — but it must not error, or the agent's turn fails over a courtesy.
        """

    async def read_text_file(
        self,
        session_id: str,
        path: str,
        line: int | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> schema.ReadTextFileResponse:
        content = self.state.read_text_file(path, line=line, limit=limit)
        return schema.ReadTextFileResponse(content=content)

    async def write_text_file(
        self, session_id: str, path: str, content: str, **kwargs: Any
    ) -> schema.WriteTextFileResponse:
        self.state.write_text_file(content, path)
        return schema.WriteTextFileResponse()

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        env: list[schema.EnvVariable] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kwargs: Any,
    ) -> schema.CreateTerminalResponse:
        self._require_terminal("terminal/create")
        env_map = {e.name: e.value for e in env} if env else None
        terminal_id = await self.state.terminals.create(
            command, args=args, cwd=cwd, env=env_map, output_byte_limit=output_byte_limit
        )
        return schema.CreateTerminalResponse(terminal_id=terminal_id)

    async def terminal_output(self, session_id: str, terminal_id: str, **kwargs: Any) -> schema.TerminalOutputResponse:
        self._require_terminal("terminal/output")
        output, truncated, status = self.state.terminals.output(terminal_id)
        return schema.TerminalOutputResponse(output=output, truncated=truncated, exit_status=status)

    async def wait_for_terminal_exit(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> schema.WaitForTerminalExitResponse:
        self._require_terminal("terminal/wait_for_exit")
        status = await self.state.terminals.wait(terminal_id)
        return schema.WaitForTerminalExitResponse(exit_code=status.exit_code, signal=status.signal)

    async def kill_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> schema.KillTerminalResponse:
        self._require_terminal("terminal/kill")
        await self.state.terminals.kill(terminal_id)
        return schema.KillTerminalResponse()

    async def release_terminal(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> schema.ReleaseTerminalResponse:
        self._require_terminal("terminal/release")
        await self.state.terminals.release(terminal_id)
        return schema.ReleaseTerminalResponse()

    def _require_terminal(self, method: str) -> None:
        """Refuse ``method`` unless the terminal capability is allowed.

        Not advertising the capability is not enough: the ``acp`` router
        dispatches terminal requests whatever the client advertised, so an agent
        that ignores ``terminal: false`` would otherwise still run commands here.
        """
        if not self.state.config.allow_terminal:
            raise acp.RequestError.method_not_found(method)

    async def mcp_message(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        session_id: str | None = None,
        tool_call_id: str | None = None,
        **kwargs: Any,
    ) -> schema.MessageMcpResponse:
        raise acp.RequestError.method_not_found(CLIENT_METHODS["mcp_message"])

    async def quota_status_update(self, pools: list[schema.QuotaPool], **kwargs: Any) -> None:
        """Quota snapshots are not token usage for this turn."""

    async def auth_status_update(
        self, state: str, accounts: list[schema.AuthAccount] | None = None, **kwargs: Any
    ) -> None:
        """Ignore the notification: the bridge does not track the Agent's auth status."""

    def on_connect(self, conn: "acp.Agent") -> None:
        """No-op: the bridge does not need the reverse agent handle."""

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError(f"unsupported ACP extension method: {method!r}")

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        """Ignore unsupported extension notifications."""


@overload
def connect_client(
    client: acp.Client, writer: asyncio.StreamWriter, reader: asyncio.StreamReader
) -> ClientSideConnection: ...


@overload
def connect_client(client: acp.Client, writer: "Transport") -> ClientSideConnection: ...


def connect_client(
    client: acp.Client, writer: "asyncio.StreamWriter | Transport", reader: asyncio.StreamReader | None = None
) -> ClientSideConnection:
    """Keep prompt accounting and the unstable elicitation routes identical across transports."""
    return acp.connect_to_agent(
        client,
        writer,
        reader,
        use_unstable_protocol=True,
        observers=[client.observe_prompt] if isinstance(client, ACPBridge) else [],
    )


def make_bridge(config: "ACPConfig") -> ACPBridge:
    """Build an :class:`ACPBridge` bound to a fresh ``BridgeState``.

    ``bridge.state`` exposes the ``BridgeState`` so ``ACPClient`` can update
    ``context`` and read per-turn output.
    """
    return ACPBridge(BridgeState(config))
