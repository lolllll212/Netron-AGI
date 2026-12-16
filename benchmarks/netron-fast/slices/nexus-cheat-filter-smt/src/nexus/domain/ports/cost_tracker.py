"""Port for per-tenant token and cost accounting."""

from __future__ import annotations

from abc import ABC, abstractmethod

from nexus.domain.value_objects.token_usage import CostSummary, TokenUsage


class CostTracker(ABC):
    """Records real provider usage and aggregates it per tenant."""

    @abstractmethod
    def record(self, tenant_id: str, usage: TokenUsage) -> None:
        """Record one provider call's usage for a tenant."""

    @abstractmethod
    def summary(self, tenant_id: str) -> CostSummary:
        """Return the current aggregate for a tenant."""

    @abstractmethod
    def register_price(self, model: str, input_per_1m: float, output_per_1m: float) -> None:
        """Register an explicit USD price per 1M tokens for a model.

        Callers must supply real prices; an unregistered model stays
        ``unpriced`` rather than being assigned a guess.
        """
