"""Domain conversation entities - the working memory of the conscious loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from uuid import uuid4

from nexus.domain.value_objects.clock import utc_now
from nexus.domain.value_objects.emotion import EmotionalState, infer_emotional_state


class MessageRole(Enum):
    USER = "user"
    NEXUS = "nexus"
    SYSTEM = "system"
    TOOL = "tool"

    @classmethod
    def from_value(cls, raw: object) -> "MessageRole":
        """Coerce a stored/LLM role name back into this enum.

        `to_llm_context` emits the provider spelling (`assistant`) while the
        enum spells the same role `nexus`. Restoring a transcript used to call
        `MessageRole("assistant")` and raise ValueError, so every attempt to
        rehydrate a session that had an answer in it failed and the caller fell
        back to an empty conversation - the visible symptom of "Nexus forgot our
        conversation". Aliases are the fix, not a wider enum: the enum is what
        the rest of the domain switches on.
        """
        text = str(getattr(raw, "value", raw) or "").strip().lower()
        aliases = {
            "assistant": cls.NEXUS,
            "nexus": cls.NEXUS,
            "ai": cls.NEXUS,
            "model": cls.NEXUS,
            "human": cls.USER,
            "user": cls.USER,
            "system": cls.SYSTEM,
            "tool": cls.TOOL,
            "function": cls.TOOL,
            "observation": cls.TOOL,
        }
        return aliases.get(text, cls.USER)


def llm_role(role: MessageRole | str) -> str:
    """Provider-facing name for a role (`nexus` is `assistant` on the wire)."""
    value = str(getattr(role, "value", role) or "")
    return "assistant" if value in {"nexus", "assistant"} else value


@dataclass
class Message:
    """A single message within a conversation."""

    role: MessageRole
    content: str
    id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=utc_now)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class Session:
    """A persistent interaction session."""

    session_id: str = field(default_factory=lambda: str(uuid4()))
    user_id: str = "anonymous"
    tenant_id: str = "default"
    started_at: datetime = field(default_factory=utc_now)
    ended_at: datetime | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class Conversation:
    """The short-term working context of the conscious loop."""

    session_id: str
    user_id: str
    tenant_id: str = "default"
    messages: list[Message] = field(default_factory=list)
    active_concepts: list[str] = field(default_factory=list)
    emotional_state: EmotionalState = field(default_factory=EmotionalState)
    current_task: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    def add_message(self, role: MessageRole, content: str, metadata: dict | None = None) -> Message:
        msg = Message(role=role, content=content, metadata=metadata or {})
        self.messages.append(msg)
        self.updated_at = utc_now()
        return msg

    def observe_message(self, role: MessageRole, content: str) -> None:
        """Update the room's emotional state from an incoming message (the seed for tone)."""
        if role == MessageRole.USER:
            self.emotional_state = self.emotional_state.blend(infer_emotional_state(content))

    def recent(self, n: int = 10) -> list[Message]:
        return self.messages[-n:] if n > 0 else []

    def to_llm_context(self, n: int | None = None) -> list[dict[str, str]]:
        """Serialize recent messages for LLM consumption.

        Maps the internal ``nexus`` assistant role to ``assistant`` so
        providers that strictly validate OpenAI message roles (e.g. NVIDIA NIM)
        do not reject multi-turn requests with a 400 error.

        ``n=None`` sends the whole transcript. The old default of 10 messages
        meant a five-turn window: anything said earlier was silently dropped
        from the prompt, which looks identical to the agent having forgotten it.
        """
        window = self.messages if n is None else self.recent(n)
        return [{"role": llm_role(m.role), "content": m.content} for m in window]

    def restore_messages(self, rows: list[dict[str, object]], *, keep_last: int | None = None) -> int:
        """Rebuild ``messages`` from stored transcript rows. Returns the count restored.

        Unknown roles fall back to ``user`` rather than raising: a transcript
        written by an older build must never take a live session down.
        """
        selected = rows[-keep_last:] if keep_last and keep_last > 0 else rows
        restored = 0
        for row in selected:
            content = row.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            self.add_message(MessageRole.from_value(row.get("role")), content)
            restored += 1
        return restored
