"""Official v2 in-memory transport, never a subprocess or socket."""

import asyncio
import json

import pytest

pytest.importorskip("mcp.server.mcpserver")
from early_agi.mcp.server import create_server
from mcp import Client, MCPError


def decoded(result):
    assert not result.is_error, result
    return json.loads(result.content[0].text)


def test_exact_surface_and_read_only_resources(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")

    async def run():
        async with Client(create_server(tmp_path)) as client:
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == {
                "netron_" + n
                for n in (
                    "scan_entanglement",
                    "verify_gates",
                    "snapshot",
                    "rollback",
                    "recall_memory",
                    "run_gauge",
                )
            }
            assert len(json.dumps([t.model_dump(mode="json") for t in tools])) < 12000
            resources = (await client.list_resources()).resources
            assert {str(r.uri) for r in resources} == {"netron://sink/recent", "netron://mera/rules"}
            scan = decoded(await client.call_tool("netron_scan_entanglement", {"repo_path": str(tmp_path)}))
            assert "spectral_entropy_bits" in scan and "truncation_error" in scan
            result = decoded(
                await client.call_tool(
                    "netron_verify_gates", {"repo_path": str(tmp_path), "gates": ["syntax_valid"]}
                )
            )
            assert result["passed"]
            memory = decoded(await client.call_tool("netron_recall_memory", {"repo_path": str(tmp_path)}))
            assert memory == {"rules": [], "reflexes": []}
            assert (await client.read_resource("netron://mera/rules")).contents
            with pytest.raises(MCPError):
                await client.call_tool(
                    "netron_snapshot", {"repo_path": str(tmp_path.parent), "label": "outside"}
                )

    asyncio.run(run())


def test_scoped_snapshot_and_approved_rollback(tmp_path):
    target = tmp_path / "a.py"
    target.write_text("x = 1\n")

    async def run():
        async with Client(create_server(tmp_path, user_id="alice", allow_writes=True)) as client:
            result = decoded(
                await client.call_tool(
                    "netron_snapshot",
                    {"repo_path": str(tmp_path), "label": "before", "user_id": "alice", "run_id": "run"},
                )
            )
            target.write_text("x = 2\n")
            (tmp_path / "new.py").write_text("new = True")
            restored = decoded(
                await client.call_tool(
                    "netron_rollback", {"repo_path": str(tmp_path), "state_hash": result["state_hash"]}
                )
            )
            assert restored["restored"]
            assert target.read_text() == "x = 1\n"
            assert not (tmp_path / "new.py").exists()
            assert (await client.read_resource("netron://sink/recent")).contents
        async with Client(create_server(tmp_path, user_id="bob", allow_writes=True)) as client:
            with pytest.raises(MCPError):
                await client.call_tool(
                    "netron_rollback", {"repo_path": str(tmp_path), "state_hash": result["state_hash"]}
                )
        async with Client(create_server(tmp_path, user_id="alice")) as client:
            with pytest.raises(MCPError):
                await client.call_tool(
                    "netron_rollback", {"repo_path": str(tmp_path), "state_hash": result["state_hash"]}
                )

    asyncio.run(run())


def test_minimal_gate_failures_and_gauge_cannot_write_by_default(tmp_path):
    (tmp_path / "a.py").write_text("def broken(:\n")

    async def run():
        async with Client(create_server(tmp_path)) as client:
            result = decoded(
                await client.call_tool(
                    "netron_verify_gates", {"repo_path": str(tmp_path), "gates": ["syntax_valid"]}
                )
            )
            assert not result["passed"]
            assert len(json.dumps(result)) < 1500
            with pytest.raises(MCPError):
                await client.call_tool(
                    "netron_run_gauge",
                    {"repo_path": str(tmp_path), "source_or_path": "missing.gauge", "allow_writes": True},
                )

    asyncio.run(run())


def test_gauge_read_only_executes_on_copy(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    source = """scale L0 -> L1
manifold patches : PatchSpace { scope in repo.ast.modules }
gate syntax_valid(p) : ast_check(p.files) == true
govern eta_min = 0.25, chi_max = 4 {
    evolve patches under [syntax_valid]
    r = collapse(patches) -> sink
}
"""

    async def run():
        async with Client(create_server(tmp_path)) as client:
            result = decoded(
                await client.call_tool(
                    "netron_run_gauge", {"repo_path": str(tmp_path), "source_or_path": source}
                )
            )
            assert result["mode"] == "EPISTEMIC_PROBE"
            assert result["status"] == "halted", result

    asyncio.run(run())
    assert (tmp_path / "a.py").read_text() == "x = 1\n"


def test_long_lived_sequential_calls_are_compact_and_release_leases():
    import sqlite3
    from contextlib import closing
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root / "sample_mod.py"
        target.write_text('MARKER = "' + "private-source-marker" * 1000 + '"\n')

        async def run():
            async with Client(create_server(root, allow_writes=True)) as client:
                for index in range(3):
                    snap = decoded(
                        await client.call_tool("netron_snapshot", {"repo_path": tmp, "label": str(index)})
                    )
                    for tool, extra in (
                        ("scan_entanglement", {}),
                        ("verify_gates", {"gates": ["syntax_valid"]}),
                        ("recall_memory", {}),
                    ):
                        result = decoded(
                            await client.call_tool("netron_" + tool, {"repo_path": tmp, **extra})
                        )
                        text = json.dumps(result)
                        assert len(text) < 12000 and "private-source-marker" not in text
                    decoded(
                        await client.call_tool(
                            "netron_rollback", {"repo_path": tmp, "state_hash": snap["state_hash"]}
                        )
                    )
                    # Every call has ended its SQLite transaction/bridge lease.
                    with closing(
                        sqlite3.connect(root / ".netron" / "sink.sqlite3", isolation_level=None, timeout=0)
                    ) as connection:
                        connection.execute("BEGIN EXCLUSIVE")
                        try:
                            connection.execute("SELECT COUNT(*) FROM states").fetchone()
                        finally:
                            connection.execute("ROLLBACK")

                    with closing(
                        sqlite3.connect(
                            root / ".netron" / "workspace-lock.sqlite3", isolation_level=None, timeout=0
                        )
                    ) as lease:
                        lease.execute("BEGIN IMMEDIATE")
                        try:
                            lease.execute("SELECT COUNT(*) FROM lease").fetchone()
                        finally:
                            lease.execute("ROLLBACK")

        asyncio.run(run())
    assert not Path(tmp).exists()
