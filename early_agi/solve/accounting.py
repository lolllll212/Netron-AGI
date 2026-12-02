"""Explicit-only prices and fail-closed live usage metering."""

import math
from dataclasses import dataclass, field

from .guardrails import PolicyError


class BudgetError(PolicyError):
    """Terminal budget/unknown-usage failure; never retry automatically."""


def count(value):
    if type(value) is not int or value < 0:
        raise BudgetError("missing/invalid complete provider usage")
    return value


@dataclass
class Accounting:
    models: tuple
    max_tokens: int
    max_requests: int
    pricing: dict = field(default_factory=dict)
    max_cost_usd: float | None = None
    requests: int = 0
    tokens: int = 0
    known: bool = True
    spend: float = 0.0
    usage: list = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.pricing, dict) or any(
            not isinstance(k, str) or not isinstance(v, dict) for k, v in self.pricing.items()
        ):
            raise BudgetError("pricing must be an object mapping model IDs to rates")
        if any(type(n) is not int or n < 1 for n in (self.max_tokens, self.max_requests)):
            raise BudgetError("positive token/request limits required")
        if self.max_cost_usd is not None and (not math.isfinite(self.max_cost_usd) or self.max_cost_usd < 0):
            raise BudgetError("invalid maximum USD cost")
        for rates in self.pricing.values():
            for key in ("input", "output", "cached_input"):
                if key not in rates and key == "cached_input":
                    continue
                value = rates.get(key)
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                    raise BudgetError("pricing requires finite nonnegative input/output rates per 1M tokens")
        if self.max_cost_usd is not None and any(m not in self.pricing for m in self.models):
            self.known = False
            raise BudgetError("maximum cost requires explicit pricing for all active models")

    @property
    def cost_usd(self):
        return self.spend if self.known and all(m in self.pricing for m in self.models) else None

    def reserve(self, model, messages, requested):
        if not self.known:
            raise BudgetError("usage unknown: further requests disabled")
        if self.requests >= self.max_requests:
            raise BudgetError("request budget exhausted")
        # Conservative UTF-8 byte reservation, not an authoritative tokenizer.
        # Actual returned usage is always charged and checked too.
        prompt_bound = sum(len(m["content"].encode()) + 32 for m in messages) + 64
        remaining = self.max_tokens - self.tokens - prompt_bound
        output = min(requested, remaining)
        if self.max_cost_usd is not None:
            rates = self.pricing[model]
            money = (
                self.max_cost_usd
                - self.spend
                - prompt_bound * max(rates["input"], rates.get("cached_input", rates["input"])) / 1e6
            )
            if money < 0:
                raise BudgetError("cost budget exhausted before request")
            if rates["output"]:
                output = min(output, int(money * 1e6 / rates["output"]))
        if output < 1:
            raise BudgetError("token/cost budget exhausted before request")
        self.requests += 1
        return output

    def record(self, model, usage):
        self.usage.append({"model": model, "usage": usage})
        try:
            prompt = count(usage.get("prompt_tokens"))
            completion = count(usage.get("completion_tokens"))
            cached = count(usage.get("prompt_tokens_details", {}).get("cached_tokens"))
            reasoning = count(usage.get("completion_tokens_details", {}).get("reasoning_tokens"))
            if cached > prompt or reasoning > completion:
                raise BudgetError("inconsistent provider usage")
        except (AttributeError, TypeError, BudgetError) as exc:
            self.known = False
            raise BudgetError("complete provider usage missing; cost unknown, stopping live run") from exc
        self.tokens += prompt + completion  # reasoning is included, never double charged
        if model not in self.pricing:
            # Complete token counts permit token-capped runs with unknown USD.
            cost = None
        else:
            rates = self.pricing[model]
            cost = (
                (prompt - cached) * rates["input"]
                + cached * rates.get("cached_input", rates["input"])
                + completion * rates["output"]
            ) / 1e6
            self.spend += cost
        if self.tokens > self.max_tokens:
            raise BudgetError("provider exceeded token budget")
        if self.max_cost_usd is not None and (cost is None or self.spend > self.max_cost_usd):
            raise BudgetError("provider exceeded cost budget")
