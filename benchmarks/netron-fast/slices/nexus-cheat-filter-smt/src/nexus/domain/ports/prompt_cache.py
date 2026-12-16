"""Port for caching rendered prompt prefixes.

A prompt prefix is the leading run of system messages that does not change
between requests. Providers bill and cache on a byte-identical prefix, so the
cache exists to (a) guarantee those bytes are reused rather than re-rendered
and (b) make prefix reuse observable through hit/miss counters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from nexus.domain.value_objects.system_prompt import PrefixCacheStats


class PromptCache(ABC):
    """Caches the rendered blocks of a stable prompt prefix."""

    @abstractmethod
    async def get_prefix(self, key: str) -> list[str] | None:
        """Return the cached prefix blocks for ``key``, or ``None`` on a miss."""

    @abstractmethod
    async def put_prefix(self, key: str, blocks: list[str]) -> None:
        """Store the rendered prefix blocks for ``key``."""

    @abstractmethod
    async def stats(self) -> PrefixCacheStats:
        """Return current hit/miss/entry counters."""

    @abstractmethod
    async def clear(self) -> None:
        """Drop every cached prefix (counters are preserved)."""
