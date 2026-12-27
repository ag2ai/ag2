# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""``ACPClient`` — the :class:`LLMClient` that drives a CLI agent over ACP.

One AG2 model turn maps to one ACP ``session/prompt``. The agent's own tool loop
runs inside that single call; ``session/update`` notifications stream onto the
AG2 event stream via the bridge, and the accumulated text becomes a
``ModelResponse``.

Lifecycle: the framework calls ``config.create()`` once per ``AgentRun``, so the
live ACP session is keyed by ``context.stream.id`` in a per-config registry and
reused across the run's internal model-turns. A ``weakref.finalize`` on the
stream terminates the subprocess if the run is dropped without an explicit
``config.aclose()``, and the subprocess of a session still open when the event loop shuts
down exits with it. When the run's tools include function tools, a per-session
:class:`~.tool_gateway.ToolGateway` serves them to the agent over HTTP MCP; it
lives and dies with the session.
"""

import asyncio
import logging
import weakref
from asyncio.subprocess import Process
from collections.abc import Awaitable, Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import acp
from acp import schema
from fast_depends.library.serializer import SerializerProto

from ag2.context import ConversationContext
from ag2.events import BaseEvent
from ag2.events.types import ModelMessage, ModelResponse
from ag2.response import ResponseProto
from ag2.tools.final import FunctionToolSchema
from ag2.tools.schemas import ToolSchema
from ag2.usage import _sum_usage
from ag2.utils import CONFIGURED_PROMPT_CONTEXT_KEY

from .bridge import make_bridge
from .mappers import text_block
from .session import ACPSession, new_prompt_blocks
from .tool_gateway import GATEWAY_SERVER_NAME, ToolGateway, partition_tools
from .transport import ACPTransportError

if TYPE_CHECKING:
    from ag2.hitl import ElicitationPolicy

    from .bridge import BridgeState
    from .config import ACPConfig

logger = logging.getLogger(__name__)


def _elicitation_capabilities(policy: "ElicitationPolicy") -> schema.ElicitationCapabilities | None:
    """What ``initialize`` advertises for elicitation, per policy.

    ``"decline"`` advertises nothing at all rather than advertising support and
    refusing every request: the protocol already has a way to say "don't ask me",
    and using it saves the agent a round trip and a branch on the refusal.
    """
    if policy == "decline":
        return None
    return schema.ElicitationCapabilities(
        form=schema.ElicitationFormCapabilities(),
        url=schema.ElicitationUrlCapabilities(),
    )


def _session_instructions(context: ConversationContext, agent_label: str) -> list[str]:
    """The instructions an ACP session may be created with: the agent's own prompt.

    ACP fixes ``systemPrompt`` at ``session/new``, and the session outlives the
    invocation that created it. What was supplied for a single invocation (an
    ``ask(..., plugins=[...])`` prompt, invocation middleware rewriting the
    prompt) lives only as long as that invocation, so it is left out: the CLI
    agent would otherwise keep following it on every later turn, after AG2 had
    already dropped it. A warning says it was not delivered.
    """
    configured = context.dependencies.get(CONFIGURED_PROMPT_CONTEXT_KEY, ())
    if list(configured) != list(context.prompt):
        logger.warning(
            "Instructions supplied for this invocation only are not sent to ACP agent %r: ACP fixes the"
            " system prompt for the whole session, and they apply to this invocation only.",
            agent_label,
        )
    return list(configured)


def _terminate_proc(proc: Process | None) -> None:
    """Best-effort synchronous subprocess termination (finalizer safety net)."""
    try:
        if proc is not None and proc.returncode is None:
            proc.terminate()
    except ProcessLookupError:
        pass


class ACPClient:
    """ACP client implementing :class:`LLMClient`, one live session per run.

    Transport-blind: every difference between a locally-launched agent and a
    remote one is settled by the config, through the connection hook it opens
    and the gateway address it nominates.
    """

    def __init__(self, config: "ACPConfig") -> None:
        self.config = config

    def _client_capabilities(self) -> schema.ClientCapabilities:
        return schema.ClientCapabilities(
            fs=schema.FileSystemCapabilities(read_text_file=True, write_text_file=True),
            terminal=bool(self.config.allow_terminal),
            session=schema.ClientSessionCapabilities(token_usage=schema.TokenUsageCapabilities()),
            elicitation=_elicitation_capabilities(self.config.elicitation_policy),
        )

    async def _session_for(self, context: ConversationContext, tools: Sequence[ToolSchema]) -> ACPSession:
        # Every turn, not only the one that creates the session: a later
        # invocation's own instructions never reach the agent either.
        instructions = _session_instructions(context, self.config._agent_label)
        key = context.stream.id
        session = self.config._sessions.get(key)
        if session is not None and session.started:
            if self.config.expose_tools:
                _refresh_tools(session, tools)
            return session

        session = ACPSession()
        session.bridge = make_bridge(self.config)
        # Before `ensure`, not after: an elicitation scoped to a *request* rather
        # than a session (a pre-session auth flow) arrives during initialize, and
        # the bridge needs a context to reach the human with it.
        session.bridge.state.context = context

        mcp_servers: list[schema.HttpMcpServer] = []
        functions: list[FunctionToolSchema] = []
        external: list[schema.HttpMcpServer] = []
        if self.config.expose_tools:
            functions, external = partition_tools(tools)
            mcp_servers.extend(external)

        try:
            if functions:
                # Two identically-named entries in mcp_servers are not resolvable:
                # ACP does not define precedence, and agents namespace tools by
                # server name (mcp__<name>__<tool>), so one set would silently
                # shadow the other. Checked here, not in partition_tools, because
                # an external server named "ag2" is fine when no gateway is built.
                if any(server.name == GATEWAY_SERVER_NAME for server in external):
                    raise ValueError(
                        f"MCPServerTool server_label {GATEWAY_SERVER_NAME!r} collides with the name AG2 "
                        "uses for its own tool gateway in mcp_servers; rename that server."
                    )
                # Asked for before the server starts: a config whose agent could
                # never reach the gateway refuses here rather than handing out an
                # address that does not work.
                session.gateway = ToolGateway(
                    session.bridge.state,
                    functions,
                    address=self.config._gateway_address(),
                    startup_timeout=self.config.startup_timeout,
                )
                await session.gateway.start()
                mcp_servers.insert(0, session.gateway.as_acp_server())
            await session.ensure(
                session.bridge,
                connect=self.config._open_connection,
                cwd=str(Path(self.config.cwd).resolve()),
                protocol_version=acp.PROTOCOL_VERSION,
                client_capabilities=self._client_capabilities(),
                additional_directories=[str(Path(d).resolve()) for d in self.config.additional_directories],
                model=self.config.model,
                system_prompt=instructions,
                mcp_servers=mcp_servers or None,
                agent_label=self.config._agent_label,
            )
        except BaseException:
            # ensure() closes itself on failure, but a gateway startup that
            # raised (or was cancelled) never reached ensure() — make
            # teardown unconditional so the HTTP server can't outlive this.
            await session.close()
            raise

        session.external_servers = external
        self.config._sessions[key] = session
        # Safety net: terminate the subprocess if the stream is dropped without
        # an explicit aclose(). Keyed on the stream, not the (per-run) client.
        # A connection with no process behind it makes this a no-op.
        weakref.finalize(context.stream, _terminate_proc, session.proc)
        return session

    async def __call__(
        self,
        messages: Sequence[BaseEvent],
        context: ConversationContext,
        *,
        tools: Iterable[ToolSchema],
        response_schema: "ResponseProto[Any] | None",
        serializer: SerializerProto,
    ) -> ModelResponse:
        session = await self._session_for(context, list(tools))
        bridge = session.bridge
        conn = session.conn
        session_id = session.session_id
        assert bridge is not None and conn is not None and session_id is not None  # ensured by _session_for
        state = bridge.state
        state.context = context
        state.begin_turn()

        blocks, new_count = new_prompt_blocks(messages, session.sent_count, session.prompt_capabilities)

        async def _run_turn() -> schema.PromptResponse:
            state.usage_session_id = session_id
            try:
                # ACP 0.11 dropped PromptRequest.message_id; extra kwargs would only
                # end up in the request's `_meta`, so send none.
                return await conn.prompt(
                    prompt=blocks or [text_block("")],
                    session_id=session_id,
                )
            except self.config._transport_errors as e:
                # A connection that dropped mid-turn must not read as an agent
                # with nothing to say; name the transport and fail the turn.
                raise ACPTransportError(self.config._transport_label, e) from e
            finally:
                # Close accounting at the prompt boundary, before notifying observers.
                state.usage_session_id = None

        try:
            timed_out, response = await self._drive_turn(session, _run_turn, state)
        except ACPTransportError:
            # The connection is gone, so the session it carried is gone too:
            # drop it rather than leaving a started session with a dead
            # connection (and, for a remote agent, an open client) that the next
            # turn on this stream would reuse. Nothing is resumed or replayed —
            # a later turn starts a new session, as it does after a hard stop.
            self.config._sessions.pop(context.stream.id, None)
            await session.close()
            raise

        # The turn is read out below without waiting on anything: since SDK 0.12.1
        # `conn.prompt` itself does not return until every `session/update` handler
        # this session has in flight has returned, so the response arriving means
        # the tail has landed. A wedged handler therefore holds up the prompt, and
        # is bounded by `turn_timeout` — the same ceiling as a wedged agent. Order
        # among those handlers is AG2's own doing; see `dispatch`.
        if response is not None:
            session.sent_count = new_count

        if state.channel_failure is not None:
            # A tool asked a human over the gateway and the channel was dead.
            # The agent's own words are not the answer to that question: letting
            # the turn report success would tell the caller it finished, and tell
            # the model it may find another route to what an approval refused it.
            # Same failure, and the same type, as every surface where AG2 itself
            # runs the loop.
            raise state.channel_failure

        finish_reason = "timeout" if timed_out else (response.stop_reason if response is not None else None)

        # What the agent says it is running beats what was asked for: with no
        # `model` set, config.model is None while the agent may be on a default
        # that cannot answer at all — exactly the case the warning below is for.
        model = session.model or self.config.model

        # The bridge closed every earlier message as its successor began; only the
        # last one is still open, and the turn being over is what closes it.
        usage_sources = tuple(state.turn_usage)
        texts = state.turn_messages
        reply = ModelMessage(texts[-1]) if texts else None
        if reply is not None:
            await context.send(reply)

        if finish_reason == "end_turn" and reply is None and not state.turn_files and not state.turn_worked:
            # The agent reported a clean finish yet emitted nothing at all. Some
            # CLI agents end a turn this way when the provider call failed on
            # their side (an unauthorized model, or one that cannot do text) —
            # nothing reaches the ACP wire, so the empty reply would otherwise
            # be the only clue.
            logger.warning(
                "ACP agent ended the turn with stop_reason='end_turn' but produced no output "
                "(agent=%r, model=%r). The agent may have failed the provider call silently — "
                "check its own logs, and that the model is spelled right and authorized.",
                self.config._agent_label,
                model,
            )

        return ModelResponse(
            message=reply,
            usage=_sum_usage(usage_sources),
            _usage_sources=usage_sources,
            files=state.turn_files,
            finish_reason=finish_reason,
            provider="acp",
            model=model,
        )

    async def _drive_turn(
        self,
        session: ACPSession,
        run_turn: "Callable[[], Awaitable[schema.PromptResponse]]",
        state: "BridgeState",
    ) -> "tuple[bool, schema.PromptResponse | None]":
        """Run one prompt turn, stopping early on the deadline or a dead channel.

        Two things end a turn before the agent is finished with it, and they end
        it the same way. The deadline is one. The other is a tool that asked a
        human over the gateway and could not reach one: the turn's answer is
        already known to be worthless, so letting the agent carry on would leave
        it working — editing files, calling more tools — for a caller who is
        about to be told the turn failed.

        A third way is the caller itself being cancelled, which ends the turn
        without reporting anything at all.

        Reports ``(timed out, response)``; a dead channel is not a timeout, and
        the caller raises for it separately.
        """
        # Prefer cooperative cancellation: signal session/cancel and let the
        # agent return the in-flight prompt with stop_reason="cancelled".
        # Cancelling the coroutine outright would corrupt the JSON-RPC stream.
        task = asyncio.ensure_future(run_turn())
        stopped = asyncio.ensure_future(state.channel_failed.wait())
        try:
            done, _ = await asyncio.wait(
                {task, stopped},
                timeout=self.config.turn_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if task in done:
                return False, await task

            # Nothing finished within the deadline, or the channel died. The
            # agent is asked to stop the same way either way.
            timed_out = stopped not in done
            await _cancel_quietly(session)
            # Bounded grace for the agent to honor the cancel.
            done, _ = await asyncio.wait({task}, timeout=self.config.cancel_timeout)
            if task in done:
                return timed_out, await task

            # Agent ignored the cancel; hard-stop so we never block the turn
            # forever.
            await _hard_stop(session, task)
            return timed_out, None
        except asyncio.CancelledError:
            # The caller was cancelled out from under us, and the prompt is
            # ours to end: ``asyncio.wait`` does not cancel what it waits on, so
            # without this the turn would outlive the call that started it — the
            # agent still editing files and calling tools for nobody, and the
            # session never torn down. There is no cooperative attempt first: the
            # caller is already gone, so spending ``cancel_timeout`` on a stop
            # reason nobody will read only delays its cancellation.
            await _hard_stop(session, task)
            raise
        finally:
            stopped.cancel()


def _refresh_tools(session: ACPSession, tools: Sequence[ToolSchema]) -> None:
    """Re-validate this turn's tools against the session created on turn one.

    Function tools hot-update the gateway's served list (``tools/list`` reads it
    live). Anything ACP cannot change mid-session is a hard error: the external
    ``mcp_servers`` set is fixed at ``session/new``, and a gateway cannot be
    added after the fact.
    """
    functions, external = partition_tools(tools)
    if external != session.external_servers:
        raise ValueError(
            "the run's MCPServerTool set changed after the ACP session was created; "
            "ACP fixes mcp_servers at session/new — keep the set stable for the whole run."
        )
    if session.gateway is not None:
        session.gateway.tools = functions
    elif functions:
        raise ValueError(
            "function tools appeared after the ACP session was created without a tool "
            "gateway; ACP fixes mcp_servers at session/new — provide the tools on the first turn."
        )


async def _cancel_quietly(session: ACPSession) -> None:
    try:
        if session.conn is not None and session.session_id is not None:
            await session.conn.cancel(session_id=session.session_id)
    except Exception as e:  # noqa: BLE001 — cancellation is best-effort
        logger.debug("session/cancel failed (best-effort): %s", e)


async def _hard_stop(session: ACPSession, task: "asyncio.Task[schema.PromptResponse]") -> None:
    """Cancel an in-flight prompt outright and tear its session down.

    For a turn that cannot be ended cooperatively — the agent ignored
    ``session/cancel``, or the caller is gone and there is nobody left to wait
    for it. Cancelling mid-exchange leaves the JSON-RPC stream unusable, so the
    session goes with it and the next turn re-opens one; closing the connection
    is what stops a remote agent, which leaves no process to kill.
    """
    task.cancel()
    # Drain the cancelled/broken prompt before tearing down.
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.debug("draining the hard-stopped prompt raised", exc_info=True)
    await session.close()
