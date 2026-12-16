"""
Event bus ports - the nervous system connecting cortex and subcortex.

Publish/subscribe decouples the two loops. The conscious engine emits events
without knowing or caring who consumes them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from nexus.domain.value_objects.clock import utc_now


class EventTopic(Enum):
    """Canonical event topics on the bus."""

    USER_MESSAGE = "cortex.user_message"
    CONTEXT_INJECTION = "subcortex.context_injection"
    MEMORY_STORED = "memory.stored"
    CONCEPT_ACCESSED = "memory.concept_accessed"
    TOOL_REGISTERED = "tools.registered"
    TOOL_GENERATION_REQUESTED = "tools.generation_requested"
    TOOL_GENERATED = "tools.generated"
    TOOL_GENERATION_FAILED = "tools.generation_failed"
    TOOL_USED = "tools.used"
    DREAM_TRIGGERED = "dreaming.triggered"
    DREAM_COMPLETED = "dreaming.completed"
    DREAM_FAILED = "dreaming.failed"
    KNOWLEDGE_UPDATED = "knowledge.updated"
    SYSTEM_HEALTH = "system.health"
    ATTENTION_GATED = "cognition.attention_gated"
    ACTION_SELECTED = "cognition.action_selected"
    VALENCE_TAGGED = "cognition.valence_tagged"
    GRID_NAVIGATION = "cognition.grid_navigation"
    HEX_ZOOM = "cognition.hex_zoom"
    AGENT_MEMORY_STORED = "agent_memory.stored"
    CONSENSUS_PROPOSED = "consensus.proposed"
    CONSENSUS_RESOLVED = "consensus.resolved"
    HEAL_ITERATION = "heal.iteration"
    MODEL_ROUTED = "model.routed"
    GOAL_GENERATED = "autonomy.goal_generated"
    GOAL_EVALUATED = "autonomy.goal_evaluated"
    GOAL_SHADOWED = "autonomy.goal_shadowed"
    GOAL_SHADOW_EVALUATED = "autonomy.goal_shadow_evaluated"
    GOAL_PIVOTED = "autonomy.goal_pivoted"
    AUTONOMOUS_CYCLE_COMPLETED = "autonomy.cycle_completed"


class EventPriority(Enum):
    LOW = 0
    NORMAL = 50
    HIGH = 100
    CRITICAL = 200


@dataclass
class Event:
    """An event flowing through the nervous system."""

    topic: EventTopic
    payload: dict[str, Any]
    id: str = field(default_factory=lambda: str(uuid4()))
    priority: EventPriority = EventPriority.NORMAL
    timestamp: datetime = field(default_factory=utc_now)
    correlation_id: str | None = None


EventHandler = Callable[[Event], Awaitable[None]]


class EventPublisher(ABC):
    @abstractmethod
    async def publish(self, event: Event) -> None: ...


class EventSubscriber(ABC):
    @abstractmethod
    async def subscribe(self, topic: EventTopic, handler: EventHandler) -> None: ...


class EventBus(EventPublisher, EventSubscriber):
    """Full bus: publish and subscribe."""
