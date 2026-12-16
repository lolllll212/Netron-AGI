"""
NEXUS Ports - the interfaces that decouple domain/application from infrastructure.

These are the "ports" of Hexagonal (Ports & Adapters) architecture.
The application depends ONLY on these abstractions, never on concrete
implementations. Swapping Redis for Kafka, OpenAI for Llama, or Neo4j for
a different graph DB requires writing a new adapter - zero changes to the brain.
"""

from nexus.domain.ports.deployment import DeploymentProvider
from nexus.domain.ports.drives import DriveKernelPort
from nexus.domain.ports.event_bus import Event, EventBus, EventPublisher, EventSubscriber
from nexus.domain.ports.execution import ToolExecutor
from nexus.domain.ports.goal_check import CheckSuiteResult, GoalCheckRunner, GoalCheckRunnerPort
from nexus.domain.ports.goal_evaluator import GoalEvaluatorPort
from nexus.domain.ports.goal_selection import GoalCandidateSourcePort, GoalSelectorPort
from nexus.domain.ports.llm_provider import EmbeddingProvider, LLMProvider, StreamingLLMProvider
from nexus.domain.ports.memory_repository import ConceptRepository, MemoryRepository, ShortTermMemory
from nexus.domain.ports.replay import ReplayBufferPort, ReplayItem
from nexus.domain.ports.sandbox import Sandbox
from nexus.domain.ports.subcortex import (
    DreamSessionPort,
    DreamSessionResult,
    DreamSessionUseCase,
    EntitySynthesisPort,
    EntitySynthesisUseCase,
    PatternDetectionPort,
    PatternDetectionResult,
    PatternDetectionUseCase,
    PatternInsight,
)
from nexus.domain.ports.swarm_state import SwarmStatePort
from nexus.domain.ports.tool_registry import ToolRegistry
from nexus.domain.ports.workspace_repository import WorkspaceRepository, WorkspaceRepositoryFactory
from nexus.domain.ports.world_model import PredictiveModelPort

__all__ = [
    "CheckSuiteResult",
    "ConceptRepository",
    "DeploymentProvider",
    "DreamSessionPort",
    "DreamSessionResult",
    "DreamSessionUseCase",
    "DriveKernelPort",
    "EmbeddingProvider",
    "EntitySynthesisPort",
    "EntitySynthesisUseCase",
    "Event",
    "EventBus",
    "EventPublisher",
    "EventSubscriber",
    "GoalCandidateSourcePort",
    "GoalCheckRunner",
    "GoalCheckRunnerPort",
    "GoalEvaluatorPort",
    "GoalSelectorPort",
    "LLMProvider",
    "MemoryRepository",
    "PatternDetectionPort",
    "PatternDetectionResult",
    "PatternDetectionUseCase",
    "PatternInsight",
    "PredictiveModelPort",
    "ReplayBufferPort",
    "ReplayItem",
    "Sandbox",
    "ShortTermMemory",
    "StreamingLLMProvider",
    "SwarmStatePort",
    "ToolExecutor",
    "ToolRegistry",
    "WorkspaceRepository",
    "WorkspaceRepositoryFactory",
]
