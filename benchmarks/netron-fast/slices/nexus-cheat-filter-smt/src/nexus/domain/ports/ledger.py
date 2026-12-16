"""Ledger port - the append-only, content-addressed record of work states.

A ledger is what lets an agent answer "what did I already try, and what did it
cost?" without re-reading its own transcript.  Two properties matter and both
are part of the contract, not an implementation detail:

* **Content addressing.**  A state's identity is the SHA-256 of its canonical
  payload, so writing the same state twice collapses to one row and a reader can
  verify what it got without trusting the store.
* **Append-only.**  States are never updated or deleted.  A correction is a new
  state whose ``parent_hash`` points at what it replaces, so history stays
  auditable and an undo is a lookup rather than a destructive operation.

Provenance (which agent, run, or branch observed a state) is kept *beside* the
content rather than inside it: the same state reached by two agents is one
record with two commits.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "LEDGER_SCOPE_FIELDS",
    "LedgerRecord",
    "LedgerRepository",
    "LedgerScope",
]

#: Provenance dimensions a ledger can be filtered by.
LEDGER_SCOPE_FIELDS: tuple[str, ...] = ("user_id", "agent_id", "run_id", "branch_id")


def _normalise_scope_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text or None


@dataclass(frozen=True, slots=True)
class LedgerScope:
    """Explicit entity/run/branch provenance for one ledger commit."""

    user_id: str | None = None
    agent_id: str | None = None
    run_id: str | None = None
    branch_id: str | None = None

    @classmethod
    def coerce(cls, value: LedgerScope | Mapping[str, Any] | Any | None) -> LedgerScope:
        """Accept a scope, a mapping, an object with the same attributes, or None."""

        if value is None or value is False:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(
                _normalise_scope_value(value.get("user_id")),
                _normalise_scope_value(value.get("agent_id")),
                _normalise_scope_value(value.get("run_id")),
                _normalise_scope_value(value.get("branch_id")),
            )
        return cls(
            _normalise_scope_value(getattr(value, "user_id", None)),
            _normalise_scope_value(getattr(value, "agent_id", None)),
            _normalise_scope_value(getattr(value, "run_id", None)),
            _normalise_scope_value(getattr(value, "branch_id", None)),
        )

    def values(self) -> tuple[str | None, str | None, str | None, str | None]:
        return (self.user_id, self.agent_id, self.run_id, self.branch_id)

    def as_dict(self) -> dict[str, str]:
        return {
            key: str(value) for key, value in zip(LEDGER_SCOPE_FIELDS, self.values(), strict=True) if value
        }


@dataclass(frozen=True)
class LedgerRecord:
    """One immutable state in the ledger."""

    hash: str
    parent_hash: str | None
    scale: int
    kind: str
    payload: dict[str, Any]
    eta_cog: float | None
    created_at: float
    scope: LedgerScope = field(default_factory=LedgerScope)

    @property
    def short(self) -> str:
        return self.hash[:10]

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "hash": self.hash,
            "parent_hash": self.parent_hash,
            "scale": self.scale,
            "kind": self.kind,
            "payload": self.payload,
            "eta_cog": self.eta_cog,
            "created_at": self.created_at,
        }
        scoped = self.scope.as_dict()
        if scoped:
            out["scope"] = scoped
        return out


class LedgerRepository(Protocol):
    """Interface for an append-only, content-addressed state ledger."""

    def put(
        self,
        kind: str,
        payload: Mapping[str, Any] | Any,
        scale: int = 0,
        parent_hash: str | None = None,
        eta_cog: float | None = None,
        *,
        scope: LedgerScope | Mapping[str, Any] | Any | None = None,
    ) -> str:
        """Commit a state and return its content hash (idempotent for identical content)."""
        ...

    def get(self, digest: str, *, verify: bool = True) -> LedgerRecord | None:
        """Fetch one state by hash, re-deriving the hash to detect tampering."""
        ...

    def recall(
        self,
        kind: str = "pruned_branch",
        limit: int = 5,
        *,
        min_eta: float | None = None,
        scale: int | None = None,
        scope: LedgerScope | Mapping[str, Any] | Any | None = None,
    ) -> list[LedgerRecord]:
        """Most recent states of one kind, newest first."""
        ...

    def records(
        self,
        kinds: Sequence[str] | None = None,
        *,
        scale: int | None = None,
        min_eta: float | None = None,
        limit: int | None = None,
        oldest_first: bool = True,
        scope: LedgerScope | Mapping[str, Any] | Any | None = None,
    ) -> list[LedgerRecord]:
        """Filtered state listing in chronological (or reverse) order."""
        ...

    def lineage(self, digest: str, *, limit: int = 256) -> list[LedgerRecord]:
        """The parent chain ending at ``digest``, oldest first."""
        ...

    def commits(self, digest: str) -> list[dict[str, Any]]:
        """Every provenance commit recorded for one content hash."""
        ...

    def count(
        self,
        kind: str | None = None,
        *,
        scope: LedgerScope | Mapping[str, Any] | Any | None = None,
    ) -> int:
        """Number of stored states, optionally filtered by kind and scope."""
        ...

    def stats(self) -> dict[str, Any]:
        """Store-level totals: record count, bytes, per-kind scale ranges."""
        ...

    def close(self) -> None: ...
