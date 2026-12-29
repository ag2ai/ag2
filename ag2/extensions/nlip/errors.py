# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0


from typing_extensions import deprecated


@deprecated(
    "AG2 1.6.0 will remove this import. Use ag2_extensions.nlip.errors.NlipError once available.",
    category=None,
)
class NlipError(Exception):
    """Base class for NLIP integration errors."""


@deprecated(
    "AG2 1.6.0 will remove this import. Use ag2_extensions.nlip.errors.NlipConnectionError once available.",
    category=None,
)
class NlipConnectionError(NlipError):
    """Raised when the HTTP connection to the remote NLIP server fails."""


@deprecated(
    "AG2 1.6.0 will remove this import. Use ag2_extensions.nlip.errors.NlipTimeoutError once available.",
    category=None,
)
class NlipTimeoutError(NlipError):
    """Raised when a request to a remote NLIP server times out."""


@deprecated(
    "AG2 1.6.0 will remove this import. Use ag2_extensions.nlip.errors.NlipServerError once available.",
    category=None,
)
class NlipServerError(NlipError):
    """Raised when a remote NLIP server returns a non-2xx HTTP response."""

    def __init__(self, *, status_code: int, body: str) -> None:
        self.status_code = status_code
        self.body = body
        super().__init__(f"NLIP server returned HTTP {status_code}: {body}")


@deprecated(
    "AG2 1.6.0 will remove this import. Use ag2_extensions.nlip.errors.RehydratedNlipToolError once available.",
    category=None,
)
class RehydratedNlipToolError(Exception):
    """Placeholder error type for a ``ToolErrorEvent`` rebuilt from the wire.

    The original exception type is lost in transit — only the rendered
    string is carried. Subclassing ``Exception`` keeps ``ToolErrorEvent``'s
    invariants intact (``str(ev.error)`` round-trips) without pretending we
    have the real type.
    """


@deprecated(
    "AG2 1.6.0 will remove this import. Use ag2_extensions.nlip.errors.NlipInputRequiredError once available.",
    category=None,
)
class NlipInputRequiredError(NlipError):
    """Raised when a remote NLIP server asks for human input.

    NLIP is stateless and has no HITL hook on the wire; the caller is
    expected to catch this, obtain the answer, and resend a fresh
    request with the user's reply appended to the conversation history.
    """

    def __init__(self, prompt: str) -> None:
        self.prompt = prompt
        super().__init__(f"NLIP server requires input: {prompt}")
