"""Live-only WAL receipts and structural guidance; no fixture repair oracle."""

from __future__ import annotations

from early_agi.core.cold_sink import ColdSink, SinkScope
from early_agi.memory.mera_graph import MeraGraph


def structural_signature(graph, root):
    """Name-free AST shapes of production sources, with no constant baseline.

    Fixed signed feature hashing needs no fitted corpus/fixture identities.
    Whole-repository and per-module shape channels preserve exact alpha-pairs,
    while genuinely isomorphic repositories deliberately remain indistinguishable.
    Tests, filenames, literal strings and exact numeric magnitudes are excluded.
    """
    import ast
    import hashlib
    import json
    import os
    from pathlib import Path

    import numpy as np

    from early_agi.core.adaptation.signatures import StructuralSignature

    indexed_sources = {}
    if os.environ.get("NETRON_REPOSEARCH") == "1":
        from early_agi.search import index_repo
        from early_agi.search.engine import snapshot

        index_repo(root, incremental=True)
        indexed_sources = {name: entry["source"] for name, entry in snapshot(root).items()}

    class Shape(ast.NodeTransformer):
        def __init__(self):
            self.names = {}

        def symbol(self, name):
            return self.names.setdefault(name, f"s{len(self.names)}")

        def generic_visit(self, node):
            # Drop docstrings, whose wording is not structural evidence.
            if hasattr(node, "body") and isinstance(node.body, list):
                node.body = [
                    item
                    for item in node.body
                    if not (
                        isinstance(item, ast.Expr)
                        and isinstance(item.value, ast.Constant)
                        and isinstance(item.value.value, str)
                    )
                ]
            for field in ("id", "name", "arg", "attr", "asname"):
                value = getattr(node, field, None)
                if isinstance(value, str):
                    setattr(node, field, self.symbol(value))
            if isinstance(node, ast.ImportFrom):
                node.module = "module" if node.module else None
            if isinstance(node, ast.alias):
                # Import spelling and package paths cannot identify a fixture.
                node.name = "import"
            if isinstance(node, ast.Constant):
                value = node.value
                if isinstance(value, str):
                    node.value = "string"
                elif type(value) in (int, float):
                    node.value = 0 if value == 0 else 1 if value == 1 else 2
            return super().generic_visit(node)

    shapes = []
    root = Path(root)
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts
        if (
            path.is_symlink()
            or any(
                part.startswith(".") or part in {"tests", "__pycache__", "node_modules", "venv"}
                for part in parts
            )
            or path.name == "conftest.py"
            or path.name.startswith("test_")
            or path.name.endswith("_test.py")
        ):
            continue
        source = indexed_sources.get(path.relative_to(root).as_posix())
        tree = Shape().visit(ast.parse(source if source is not None else path.read_text(encoding="utf-8")))
        # Empty __init__ modules are boilerplate, not a shared baseline signal.
        if tree.body:
            shapes.append(ast.dump(tree, annotate_fields=True, include_attributes=False))
    shapes.sort()
    vector = np.zeros(2048, dtype=np.float64)

    def add(channel, value, weight):
        digest = hashlib.sha256((channel + value).encode()).digest()
        index = int.from_bytes(digest[:4], "big") % vector.size
        vector[index] += weight * (1 if digest[4] & 1 else -1)

    add("repo:", json.dumps(shapes, separators=(",", ":")), 3.0)
    for shape in shapes:
        add("module:", shape, 1.0 / max(1, len(shapes)) ** 0.5)
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return StructuralSignature(spectrum=tuple(float(v) for v in vector), motif_ratios=())


def mera_path(path):
    from pathlib import Path

    return Path(str(Path(path).with_suffix("")) + ".mera.sqlite3")


def archive_race(path, *, run_id, branches, winner, trigger):
    """Append immutable branch records, close every lease, retain loser lineage."""
    with (
        ColdSink(path, scope=SinkScope(run_id=run_id)) as sink,
        MeraGraph(sink, mera_path(path)) as graph,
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
            "mera_path": str(mera_path(path)),
        }
