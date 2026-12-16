"""Versioned system prompts and prompt-prefix cache statistics.

A system prompt is agent behaviour stored as data: a name, monotonic version,
and immutable content. Versioning lets an operator change how the agent reasons
and roll back by activating an older version, and it lets a response state
exactly which prompt produced it.

Both prompt-prefix caching (byte-identical request prefixes) and prompt
versioning hinge on the same identity: the content bytes plus the modifiers
that change the rendered prefix. ``prompt_prefix_key`` is that identity.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp (never a naive local clock)."""
    return datetime.now(timezone.utc)


def prompt_prefix_key(
    content: str,
    *,
    tool_catalog: str = "",
    thinking: bool = False,
    version: int = 0,
) -> str:
    """Return the stable SHA-256 identity of a rendered prompt prefix.

    Providers cache on a byte-identical request prefix, so the key is derived
    from exactly the inputs that determine those bytes: the prompt content and
    version, whether the extended-thinking directive is appended, and the tool
    catalog the model was told about.
    """
    digest = hashlib.sha256()
    digest.update(f"v{int(version)}\x00".encode("utf-8"))
    digest.update(content.encode("utf-8"))
    digest.update(b"\x00tools\x00")
    digest.update(tool_catalog.encode("utf-8"))
    digest.update(b"\x00thinking\x00")
    digest.update(b"1" if thinking else b"0")
    return digest.hexdigest()


@dataclass(frozen=True)
class SystemPrompt:
    """One immutable version of a named system prompt."""

    name: str
    content: str
    version: int
    id: str = ""
    active: bool = False
    created_at: datetime = field(default_factory=utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name or ""):
            raise ValueError(
                f"invalid prompt name {self.name!r}: use lowercase letters, digits, '.', '_' or '-'"
            )
        if not (self.content or "").strip():
            raise ValueError("prompt content cannot be blank")
        if self.version < 1:
            raise ValueError("prompt version starts at 1")
        if not self.id:
            object.__setattr__(self, "id", f"{self.name}:v{self.version}")

    @property
    def content_hash(self) -> str:
        """SHA-256 of the raw content, independent of name/version."""
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()

    def prefix_key(self, *, tool_catalog: str = "", thinking: bool = False) -> str:
        """Cache identity for this version's rendered prefix."""
        return prompt_prefix_key(
            self.content,
            tool_catalog=tool_catalog,
            thinking=thinking,
            version=self.version,
        )

    def as_dict(self, *, include_content: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "active": self.active,
            "created_at": self.created_at.isoformat(),
            "content_hash": self.content_hash,
            "length": len(self.content),
            "metadata": dict(self.metadata),
        }
        if include_content:
            data["content"] = self.content
        return data


@dataclass(frozen=True)
class PrefixCacheStats:
    """Counters for a prompt-prefix cache."""

    hits: int = 0
    misses: int = 0
    entries: int = 0
    evictions: int = 0

    @property
    def requests(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return 0.0 if self.requests == 0 else self.hits / self.requests

    def as_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "requests": self.requests,
            "hit_rate": round(self.hit_rate, 4),
            "entries": self.entries,
            "evictions": self.evictions,
        }
