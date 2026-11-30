"""Official MCP v2 server. The SDK is imported only when constructing a server."""

import json

from .tools import GovernanceTools


def create_server(repo_path, **kwargs):
    try:
        from mcp import MCPError
        from mcp.server import MCPServer
    except ImportError as exc:
        raise ImportError("MCP v2 requires: pip install 'early-agi[mcp]'") from exc
    tools = GovernanceTools(repo_path, **kwargs)
    mcp = MCPServer("netron-agi")

    def call(fn, *args):
        try:
            return fn(*args)
        except (ValueError, OSError, KeyError) as exc:
            raise MCPError(-32602, str(exc)[:500]) from exc

    @mcp.tool()
    def netron_scan_entanglement(repo_path: str, backend: str = "bounded_chi", chi_max: int = 4) -> dict:
        """Measure coupling entropy and truncation."""
        return call(tools.scan, repo_path, backend, chi_max)

    @mcp.tool()
    def netron_verify_gates(
        repo_path: str,
        gates: list[str] = ["syntax_valid", "tests_passing"],  # noqa: B006
        timeout_s: float = 30,
    ) -> dict:
        """Verify gates; return minimal constraints."""
        return call(tools.verify, repo_path, gates, timeout_s)

    @mcp.tool()
    def netron_snapshot(
        repo_path: str, label: str, user_id: str | None = None, run_id: str | None = None
    ) -> dict:
        """Checkpoint the scoped workspace."""
        return call(tools.snapshot, repo_path, label, user_id, run_id)

    @mcp.tool()
    def netron_rollback(repo_path: str, state_hash: str) -> dict:
        """Restore a verified workspace checkpoint."""
        return call(tools.rollback, repo_path, state_hash)

    @mcp.tool()
    def netron_recall_memory(
        repo_path: str, query_motif: str | None = None, latest_only: bool = True
    ) -> dict:
        """Recall active guidance and reflex confidence."""
        return call(tools.recall, repo_path, query_motif, latest_only)

    @mcp.tool()
    def netron_run_gauge(source_or_path: str, repo_path: str, allow_writes: bool = False) -> dict:
        """Execute Gauge; default to read-only probe."""
        return call(tools.run_gauge, source_or_path, repo_path, allow_writes)

    @mcp.resource("netron://sink/recent")
    def recent() -> str:
        """Latest twenty scoped receipts."""
        return json.dumps(tools.recent(), sort_keys=True)

    @mcp.resource("netron://mera/rules")
    def rules() -> str:
        """Active guidance rules."""
        return json.dumps(tools.recall(str(tools.workspace.root))["rules"], sort_keys=True)

    return mcp
