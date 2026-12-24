# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import assert_type

import pytest

import ag2.middleware as middleware_pkg
from ag2 import Context
from ag2.events import BaseEvent, ToolCallEvent
from ag2.middleware import (
    ApprovalRequired,
    BaseMiddleware,
    ConditionalMiddleware,
    DescribableMiddleware,
    DescribedMiddleware,
    HistoryLimiter,
    LoggingMiddleware,
    Middleware,
    MiddlewareDescription,
    RetryMiddleware,
    TokenLimiter,
    ToolMiddleware,
    approval_required,
)
from ag2.middleware.base import MiddlewareFactory


class Guard(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, *, api_key: str, level: int) -> None:
        super().__init__(event, context)
        self.api_key = api_key
        self.level = level


def guard_factory(event: BaseEvent, context: Context) -> Guard:
    return Guard(event, context, api_key="secret", level=1)


class UndescribedGuard:
    def __init__(self, level: int) -> None:
        self.level = level

    def __call__(self, event: BaseEvent, context: Context) -> Guard:
        return Guard(event, context, api_key="secret", level=self.level)


class RaisingGuard(UndescribedGuard):
    def describe(self) -> MiddlewareDescription:
        raise RuntimeError("kaboom")


class WrongTypeGuard(UndescribedGuard):
    def describe(self) -> dict[str, str]:
        return {"kind": "WrongTypeGuard"}


class TestBuiltinsDescribeThemselves:
    def test_limiters(self) -> None:
        assert TokenLimiter(max_tokens=100).describe() == MiddlewareDescription(
            kind="TokenLimiter", config={"max_tokens": 100, "chars_per_token": 4}
        )
        assert HistoryLimiter(max_events=5).describe() == MiddlewareDescription(
            kind="HistoryLimiter", config={"max_events": 5}
        )

    def test_retry_middleware_names_exception_types(self) -> None:
        assert RetryMiddleware(max_retries=2, retry_on=(ValueError,)).describe() == MiddlewareDescription(
            kind="RetryMiddleware", config={"max_retries": 2, "retry_on": ("ValueError",)}
        )

    def test_logging_middleware_reports_logger_name_not_object(self) -> None:
        assert LoggingMiddleware().describe() == MiddlewareDescription(
            kind="LoggingMiddleware", config={"logger": "ag2"}
        )

    def test_approval_factory_returns_a_describable_tool_hook(self) -> None:
        hook = assert_type(approval_required(message="Allow?", timeout=5, allow_always=False), ApprovalRequired)
        assert isinstance(hook, ApprovalRequired)
        assert hook.describe() == MiddlewareDescription(
            kind="ApprovalRequired",
            config={
                "message": "Allow?",
                "denied_message": "User denied the tool call request",
                "timeout": 5,
                "allow_always": False,
            },
        )
        middleware: ToolMiddleware = hook
        assert callable(middleware)


class TestWrappers:
    @pytest.mark.parametrize(
        ("factory", "kind"),
        [
            (guard_factory, "guard_factory"),
            (UndescribedGuard(3), "UndescribedGuard"),
            (RaisingGuard(3), "RaisingGuard"),
            (WrongTypeGuard(3), "WrongTypeGuard"),
        ],
    )
    def test_missing_or_broken_descriptions_are_incomplete(self, factory: MiddlewareFactory, kind: str) -> None:
        assert ConditionalMiddleware(factory, ToolCallEvent).describe() == MiddlewareDescription(
            kind="ConditionalMiddleware",
            config={"condition": "TypeCondition"},
            inner=(MiddlewareDescription(kind=kind, complete=False),),
            complete=False,
        )

    def test_does_not_inspect_closure_cells(self) -> None:
        secret = "sk-SECRET-123"

        def factory(event: BaseEvent, context: Context) -> Guard:
            return Guard(event, context, api_key=secret, level=7)

        description = DescribedMiddleware(factory).description
        assert description.config == {}
        assert not description.complete
        assert secret not in repr(description)

    def test_middleware_reports_option_names_but_not_values(self) -> None:
        factory = Middleware(Guard, level=10, api_key="sk-SECRET-123")
        assert factory.cls is Guard
        assert factory.options == {"level": 10, "api_key": "sk-SECRET-123"}
        assert factory.describe() == MiddlewareDescription(
            kind="Guard", config={"options": ("api_key", "level")}, complete=False
        )
        assert "sk-SECRET-123" not in repr(factory.describe())

    def test_conditional_middleware_reports_inner_separately_from_config(self) -> None:
        limiter = TokenLimiter(max_tokens=10)
        assert ConditionalMiddleware(limiter, ToolCallEvent).describe() == MiddlewareDescription(
            kind="ConditionalMiddleware", config={"condition": "TypeCondition"}, inner=(limiter.describe(),)
        )


class TestMiddlewareDescription:
    @pytest.mark.parametrize(
        ("outer", "inner", "expected"), [(True, False, False), (True, True, True), (False, True, False)]
    )
    def test_completeness_requires_every_component(self, outer: bool, inner: bool, expected: bool) -> None:
        composite = MiddlewareDescription(
            kind="Composite",
            complete=outer,
            inner=(MiddlewareDescription(kind="A"), MiddlewareDescription(kind="B", complete=inner)),
        )
        assert composite.complete is expected

    def test_compares_by_configuration_but_is_not_hashable(self) -> None:
        description = TokenLimiter(max_tokens=50).describe()
        assert description == TokenLimiter(max_tokens=50).describe()
        assert description != TokenLimiter(max_tokens=99).describe()
        with pytest.raises(TypeError, match="unhashable type: 'MiddlewareDescription'"):
            hash(description)

    def test_protocol_is_opt_in(self) -> None:
        assert isinstance(TokenLimiter(max_tokens=1), DescribableMiddleware)
        assert not isinstance(guard_factory, DescribableMiddleware)

    def test_public_surface_exposes_types_not_a_free_function(self) -> None:
        assert {"MiddlewareDescription", "DescribableMiddleware"} <= set(middleware_pkg.__all__)
        assert not hasattr(middleware_pkg, "describe_middleware")
        assert "describe_middleware" not in middleware_pkg.__all__
