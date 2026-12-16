"""Durable conversation storage port.

The conscious loop keeps the live working set in ``ShortTermMemory`` (Redis or
process RAM). That store is deliberately ephemeral: it has a TTL and it does not
survive a restart. A conversation, unlike a working set, is expected to still be
there tomorrow - so the transcript needs a second, durable home.

The application layer depends on this port only. ``ChatHistoryStore`` (file
backed JSON) is the adapter that happens to satisfy it today; nothing in
``nexus.application`` may import it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ConversationStore(ABC):
    """Durable per-owner transcript storage.

    Every method is scoped by ``(tenant_id, user_id)``: a session id alone is
    never authority to read or write a transcript.
    """

    @abstractmethod
    def append_turns(
        self,
        session_id: str,
        user_id: str,
        tenant_id: str,
        turns: list[dict[str, Any]],
        *,
        model: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any] | None:
        """Append turns to a session, creating it on the first turn.

        Implementations must be idempotent on ``turn["id"]`` so a retried
        request cannot duplicate a turn. Returns the stored session summary, or
        ``None`` when the session belongs to another owner.
        """

    @abstractmethod
    def load_turns(
        self,
        session_id: str,
        user_id: str,
        tenant_id: str,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return stored turns oldest-first, optionally only the last ``limit``.

        An unknown or foreign session returns an empty list, never raises.
        """

    @abstractmethod
    def session_exists(self, session_id: str, user_id: str, tenant_id: str) -> bool:
        """True when this owner has a stored transcript for the session."""
