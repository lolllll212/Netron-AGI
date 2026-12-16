"""Process supervisor port (interface)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from nexus.domain.entities.process import (
    HealthResponse,
    ProcessInfo,
    ProcessLogsResponse,
    ProcessSpawnRequest,
    ProcessSpawnResponse,
    SessionInfo,
)


class ProcessSupervisorPort(ABC):
    """Port for managing supervised subprocesses."""

    @abstractmethod
    async def health_check(self) -> HealthResponse:
        """Check supervisor health."""
        ...

    @abstractmethod
    async def spawn(self, request: ProcessSpawnRequest) -> ProcessSpawnResponse:
        """Spawn a new managed process."""
        ...

    @abstractmethod
    async def list_processes(self, session_id: Optional[str] = None) -> List[ProcessInfo]:
        """List all managed processes, optionally filtered by session."""
        ...

    @abstractmethod
    async def get_process(self, pid: int) -> Optional[ProcessInfo]:
        """Get process info by PID."""
        ...

    @abstractmethod
    async def get_logs(self, pid: int, max_lines: Optional[int] = None) -> Optional[ProcessLogsResponse]:
        """Get rolling stdout/stderr logs for a process."""
        ...

    @abstractmethod
    async def terminate(self, pid: int, force: bool = False) -> bool:
        """Terminate a managed process by PID. Returns True if process was found and terminated."""
        ...

    @abstractmethod
    async def reap_session(self, session_id: str, force: bool = False) -> int:
        """Terminate all processes for a session. Returns count reaped."""
        ...

    @abstractmethod
    async def reap_all(self, force: bool = False) -> int:
        """Terminate all managed processes. Returns count reaped."""
        ...

    @abstractmethod
    async def get_session_info(self, session_id: str) -> Optional[SessionInfo]:
        """Get session metadata."""
        ...

    @abstractmethod
    async def cleanup_exited(self, max_age_seconds: float = 3600) -> int:
        """Remove exited process handles older than max_age_seconds. Returns count removed."""
        ...