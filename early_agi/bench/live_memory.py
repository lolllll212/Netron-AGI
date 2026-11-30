"""Live-only WAL receipts and structural guidance; no fixture repair oracle."""

from __future__ import annotations

from early_agi.core.cold_sink import ColdSink, SinkScope
from early_agi.core.coupling import RepoScanner
from early_agi.memory.mera_graph import MeraGraph


def structural_signature(graph, root):
    repo = RepoScanner(root).scan()
    return graph.encode_signature(
        repo.coupling().matrix,
        num_modules=len(repo.modules),
        num_imports=sum(len(m.imports) for m in repo.modules.values()),
        num_functions=sum(len(m.functions) for m in repo.modules.values()),
        num_gates=2,
    )


def archive_race(path, *, run_id, branches, winner, trigger):
    """Append immutable branch records, close every lease, retain loser lineage."""
    with (
        ColdSink(path, scope=SinkScope(run_id=run_id)) as sink,
        MeraGraph(sink, str(path) + ".mera.sqlite3") as graph,
    ):
        parent = sink.put("live_race_start", {"run_id": run_id, "trigger": trigger})
        hashes, leases = [], []
        try:
            for index, branch in enumerate(branches):
                leases.append(sink.open_branch_lease(run_id=run_id, parent_hash=parent, branch_id=str(index)))
                digest = graph.put_node(
                    "live_race_branch",
                    {
                        **branch,
                        "run_id": run_id,
                        "branch_id": str(index),
                        "status": "winner" if index == winner else "pruned",
                    },
                    scale=0,
                    parent_hash=parent,
                    eta_cog=branch["eta_cog"],
                    scope=SinkScope(run_id=run_id, branch_id=str(index)),
                )
                hashes.append(digest)
            if winner is not None:
                sink.claim_winner(
                    leases[winner], winner_hash=hashes[winner], eta_cog=branches[winner]["eta_cog"]
                )
                graph.record_race_lineage(hashes[winner], [h for i, h in enumerate(hashes) if i != winner])
                sink.prune_losers(run_id, parent, winner_lease_id=leases[winner])
            else:
                for digest in hashes:
                    graph.link(digest, parent, "PRUNED")
        finally:
            # Even all-fail / partially archived batches cannot leave ACTIVE leases.
            sink._conn.execute(
                "UPDATE branch_leases SET status='PRUNED' WHERE run_id=? AND status='ACTIVE'", (run_id,)
            )
        return {
            "run_id": run_id,
            "parent_hash": parent,
            "branch_hashes": hashes,
            "winner_hash": hashes[winner] if winner is not None else None,
            "sink_path": str(path),
            "mera_path": str(path) + ".mera.sqlite3",
        }
