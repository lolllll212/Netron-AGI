"""
Token usage and cost accounting value objects.

Providers report *real* token counts in their API responses; NEXUS never
invents them. If a provider returns no usage block, no usage is recorded.
Costs are only computed for models with an explicitly registered price - an
unknown model is reported as ``unpriced`` instead of being assigned a made-up
number.

The usage context variable lets adapters report usage without changing the
``LLMProvider`` port signature: the application installs a recorder for the
duration of one request, and each provider call in that task reports into it.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TokenUsage:
    """Token counts for one provider call, as reported by the provider."""

    prompt_tokens: int
    completion_tokens: int
    model: str
    provider: str
    cached_tokens: int = 0

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0 or self.completion_tokens < 0 or self.cached_tokens < 0:
            raise ValueError("token counts cannot be negative")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "model": self.model,
            "provider": self.provider,
        }


@dataclass(frozen=True)
class CostSummary:
    """Aggregated usage and cost for one tenant."""

    tenant_id: str
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    priced_requests: int = 0
    unpriced_requests: int = 0
    cost_usd: float = 0.0
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "total_tokens": self.total_tokens,
            "priced_requests": self.priced_requests,
            "unpriced_requests": self.unpriced_requests,
            "cost_usd": round(self.cost_usd, 6),
            "by_model": {name: dict(values) for name, values in sorted(self.by_model.items())},
        }


UsageRecorder = Callable[[TokenUsage], None]

_usage_recorder: ContextVar[UsageRecorder | None] = ContextVar("nexus_usage_recorder", default=None)


def set_usage_recorder(recorder: UsageRecorder) -> Token[UsageRecorder | None]:
    """Install a recorder for the current task; return the reset token."""
    return _usage_recorder.set(recorder)


def reset_usage_recorder(token: Token[UsageRecorder | None]) -> None:
    _usage_recorder.reset(token)


def record_usage(usage: TokenUsage) -> None:
    """Report usage to the recorder installed for this task, if any."""
    recorder = _usage_recorder.get()
    if recorder is not None:
        recorder(usage)


def _field(container: Any, name: str, default: Any = 0) -> Any:
    if container is None:
        return default
    if isinstance(container, dict):
        return container.get(name, default)
    return getattr(container, name, default)


def usage_from_response(
    response: Any,
    *,
    model: str,
    provider: str,
) -> TokenUsage | None:
    """Map an OpenAI-compatible response's ``usage`` block to ``TokenUsage``.

    Returns ``None`` when the provider sent no usage data - callers must not
    substitute an estimate.
    """
    usage = _field(response, "usage", None)
    if usage is None:
        return None
    prompt_tokens = int(_field(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(_field(usage, "completion_tokens", 0) or 0)
    if prompt_tokens <= 0 and completion_tokens <= 0:
        return None
    details = _field(usage, "prompt_tokens_details", None)
    cached_tokens = int(_field(details, "cached_tokens", 0) or 0)
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model=model,
        provider=provider,
        cached_tokens=max(0, cached_tokens),
    )
