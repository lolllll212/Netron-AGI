"""Port for MCP (Model Context Protocol) client connections.

NEXUS can connect to third-party MCP servers (Filesystem, GitHub, Slack,
PostgreSQL, etc.) to extend its tool catalog beyond built-in handlers. The
client speaks the standard MCP JSON-RPC 2.0 protocol over stdio or HTTP/SSE.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MCPClient(ABC):
    """Client for connecting to third-party MCP servers."""

    @abstractmethod
    async def list_tools(self) -> list[dict[str, Any]]:
        """Return the list of tools offered by the connected MCP server.

        Each entry is an MCP tool definition with ``name``, ``description``,
        and ``inputSchema`` fields.
        """

    @abstractmethod
    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Call one tool on the connected MCP server.

        Returns the tool's structured result. Raises ``MCPError`` on protocol
        or transport failures.
        """

    @abstractmethod
    async def close(self) -> None:
        """Close the transport connection to the MCP server."""


class MCPError(Exception):
    """Raised when an MCP client operation fails."""
