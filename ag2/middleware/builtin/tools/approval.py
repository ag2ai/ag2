# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

from ag2.annotations import Context
from ag2.events import ToolApprovalRequest, ToolCallEvent, ToolResultEvent
from ag2.middleware.base import ToolExecution, ToolMiddleware, ToolResultType
from ag2.middleware.describe import MiddlewareDescription

_DEFAULT_MESSAGE = (
    "Agent wants to call the tool:\n`{tool_name}`, {tool_arguments}\nPlease approve or deny this request.\nY/N?\n"
)
_DEFAULT_MESSAGE_ALWAYS = "Agent wants to call the tool:\n`{tool_name}`, {tool_arguments}\nPlease approve or deny this request.\nY/N/Always?\n"
BYPASS_KEY = "ag:approval_required:always"


class ApprovalRequired:
    """Tool middleware that requests human approval before executing a tool call.

    Callable, so it satisfies :data:`~ag2.middleware.ToolMiddleware` wherever a
    hook is accepted. Approval state lives in ``context.variables``, not here.

    An "always" answer is granted to the tool implementation handling the call
    (:attr:`ToolCallEvent.source`), so another tool of the same name is still
    asked about. A call with no ``source`` is granted by name.
    """

    def __init__(
        self,
        message: str | None = None,
        denied_message: str = "User denied the tool call request",
        *,
        timeout: float | None = None,
        allow_always: bool = True,
    ) -> None:
        self._prompt = (
            message if message is not None else (_DEFAULT_MESSAGE_ALWAYS if allow_always else _DEFAULT_MESSAGE)
        )
        self._denied_message = denied_message
        self._timeout = timeout
        self._allow_always = allow_always

    def describe(self) -> MiddlewareDescription:
        return MiddlewareDescription(
            kind=type(self).__qualname__,
            config={
                "message": self._prompt,
                "denied_message": self._denied_message,
                "timeout": self._timeout,
                "allow_always": self._allow_always,
            },
        )

    async def __call__(
        self,
        call_next: ToolExecution,
        event: ToolCallEvent,
        context: Context,
    ) -> ToolResultType:
        grant = event.source or event.name
        if self._allow_always and context.variables.get(BYPASS_KEY, {}).get(grant):
            return await call_next(event, context)

        # Asked as a request that names the call, so a transport putting the
        # question to a remote human can render it as the approval it is. To
        # everything in between it is an ordinary human-input request.
        # Rendering a question must not populate the execution cache: later
        # middleware may still replace raw JSON before it is first decoded.
        arguments = event.arguments
        if event.outer_call_id is not None and event._serialized_arguments is not None:
            arguments = json.dumps(event.serialized_arguments, default=str)
        request = ToolApprovalRequest(
            self._prompt.format(tool_name=event.name, tool_arguments=arguments),
            tool_call_id=event.id,
            timeout=self._timeout,
        )
        user_result = (await context.ask(request)).lower()

        if self._allow_always and user_result == "always":
            context.variables[BYPASS_KEY] = {**context.variables.get(BYPASS_KEY, {}), grant: True}
            return await call_next(event, context)

        elif user_result in ("y", "yes", "1"):
            return await call_next(event, context)

        return ToolResultEvent.from_call(event, result=self._denied_message)


def approval_required(
    message: str | None = None,
    denied_message: str = "User denied the tool call request",
    *,
    timeout: float | None = None,
    allow_always: bool = True,
) -> ToolMiddleware:
    """Tool middleware that requests human approval before executing a tool call.

    Args:
        message: Prompt template shown to the user. Supports ``{tool_name}`` and
            ``{tool_arguments}`` placeholders. Defaults to a built-in prompt
            that includes "Always" when *allow_always* is enabled.
        denied_message: Message shown to the LLM after the tool call is denied.
        timeout: Seconds to wait for the human's answer before giving up, or
            ``None`` (the default) to wait as long as it takes. An approval is a
            question for a person, so a deadline is the caller's decision to
            make — same as :meth:`ag2.Context.input`. When one is set and it
            expires, the turn ends with
            :class:`~ag2.exceptions.HumanInputTimeoutError` and the gated tool
            does not run.
        allow_always: When ``True``, the user can respond with ``always`` to
            approve the current and all subsequent calls of the same tool in the
            same context. The answer covers only the tool implementation that was
            asked about: a different tool with the same name is still asked.

    Returns:
        An :class:`ApprovalRequired` hook that can be passed to the
        ``middleware`` parameter of :func:`~ag2.tool`.
    """

    return ApprovalRequired(
        message,
        denied_message,
        timeout=timeout,
        allow_always=allow_always,
    )
