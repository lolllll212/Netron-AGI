"""Process supervisor domain entities."""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class ProcessStatus(str, Enum):
    """Process lifecycle states."""
    STARTING = "starting"
    RUNNING = "running"
    EXITED = "exited"
    TERMINATED = "terminated"
    FAILED = "failed"


class ProcessInfo(BaseModel):
    """Immutable process metadata."""
    pid: int
    command: List[str]
    cwd: str
    env: Dict[str, str] = Field(default_factory=dict)
    session_id: str
    owner: str = "nexus-agent"
    started_at: float = Field(default_factory=time.time)
    exited_at: Optional[float] = None
    exit_code: Optional[int] = None
    status: ProcessStatus = ProcessStatus.STARTING
    tags: Dict[str, str] = Field(default_factory=dict)

    @property
    def runtime_seconds(self) -> float:
        end = self.exited_at or time.time()
        return end - self.started_at

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ProcessSpawnRequest(BaseModel):
    """Request to spawn a new managed process."""
    command: List[str] = Field(..., min_length=1, description="Command and args as list")
    cwd: Optional[str] = Field(None, description="Working directory (default: supervisor cwd)")
    env: Dict[str, str] = Field(default_factory=dict, description="Additional environment variables")
    session_id: str = Field(..., min_length=1, description="Owner session ID")
    owner: str = Field("nexus-agent", description="Owner identifier")
    tags: Dict[str, str] = Field(default_factory=dict, description="Arbitrary metadata tags")
    capture_logs: bool = Field(True, description="Capture stdout/stderr to ring buffer")
    log_buffer_lines: int = Field(1000, ge=50, le=100000, description="Rolling buffer size")

    @field_validator("command")
    @classmethod
    def validate_command(cls, v: List[str]) -> List[str]:
        if not v or not v[0].strip():
            raise ValueError("Command must have at least one non-empty element")
        return v


class ProcessSpawnResponse(BaseModel):
    """Response after spawning a process."""
    pid: int
    status: ProcessStatus
    message: str


class ProcessLogsResponse(BaseModel):
    """Rolling log output."""
    pid: int
    stdout: List[str]
    stderr: List[str]
    truncated: bool
    total_lines: int


class SessionInfo(BaseModel):
    """Session metadata."""
    session_id: str
    process_count: int
    running_count: int
    created_at: float
    last_activity: float
    tags: Dict[str, str] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    supervisor_pid: int
    uptime_seconds: float
    active_processes: int
    total_spawned: int
    total_reaped: int