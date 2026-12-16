"""Explicit offline maintenance. No router, model, or network is constructed."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from early_agi.core.adaptation.signatures import StructuralSignature
from early_agi.core.cold_sink import ColdSink, SinkScope, canonical_json
from early_agi.gauge.synthesizer import Synthesizer
from early_agi.memory.mera_graph import MeraGraph
from early_agi.memory.reflex import ReflexLibrary
from early_agi.operators.registry import OperatorRegistry


def graph_path(sink_path, user_id=None, agent_id=None):
    """Separate indexes prevent scoped recall from exposing another tenant."""
    scope = hashlib.sha256(canonical_json([user_id, agent_id]).encode()).hexdigest()[:16]
    return f"{sink_path}.mera-{scope}.sqlite3"


def supersede_node(graph, old_id, new_id, *, reason):
    graph.supersede(old_id, new_id)
    graph.sink.put("supersession", {"old": old_id, "new": new_id, "reason": reason}, scope=graph.sink.scope)


def _verified(payload):
    gates = payload.get("gates", {})
    return (
        payload.get("completed", payload.get("success", False)) is True
        and isinstance(gates, dict)
        and bool(gates)
        and all(v is True or v == "pass" for v in gates.values())
    )


def consolidate(sink_path, *, user_id=None, agent_id=None, min_eta=0.15, min_support=2):
    """Process scoped commit observations once; all promotions are content addressed."""
    if min_support < 2:
        raise ValueError("min_support must be at least two")
    path = str(Path(sink_path).resolve())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    scope = SinkScope(user_id=user_id, agent_id=agent_id)
    report = dict(
        scanned_records=0,
        promoted_rules=0,
        superseded_rules=0,
        decayed_reflexes=0,
        retired_reflexes=0,
        pruned_operators=0,
        promoted_operators=0,
        wal_checkpointed=False,
        llm_tokens=0,
    )
    # A separate maintenance lock serializes passes across processes, without
    # holding a write transaction on the append-only episode store during replay.
    with closing(sqlite3.connect(graph_path(path, user_id, agent_id) + ".cursor", timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY, cursor INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS episodes (hash TEXT PRIMARY KEY, payload TEXT, eta REAL)")
        db.commit()
        db.execute("BEGIN IMMEDIATE")
        cursor = db.execute("SELECT cursor FROM progress WHERE id=1").fetchone()
        cursor = cursor[0] if cursor else 0
        with (
            ColdSink(path, scope=scope) as sink,
            MeraGraph(sink, graph_path(path, user_id, agent_id)) as graph,
        ):
            # Rebuild missing scoped indexes from append-only memory nodes. This
            # permits consolidation of memory written by a previous process.
            for record in sink.records(kinds=("rule", "reflex", "operator_chain_reflex"), scope=scope):
                graph._conn.execute(
                    "INSERT OR IGNORE INTO nodes VALUES (?,?,?,?,?,?,?,?)",
                    (
                        record.hash,
                        record.scale,
                        record.kind,
                        canonical_json(record.payload),
                        record.parent_hash,
                        record.eta_cog,
                        1.0,
                        record.created_at,
                    ),
                )
            for record in sink.records(kinds=("supersession",), scope=scope):
                graph.supersede(record.payload["old"], record.payload["new"])
            high = sink._conn.execute("SELECT COALESCE(MAX(id),0) FROM state_commits").fetchone()[0]
            sql = "SELECT id, hash, eta_cog FROM state_commits WHERE id > ? AND id <= ?"
            args = [cursor, high]
            for key, value in scope.as_dict().items():
                sql += f" AND {key} = ?"
                args.append(value)
            rows = sink._conn.execute(sql + " ORDER BY id", args).fetchall()
            new_chains = False
            for _, digest, eta in rows:
                record = sink.get(digest)
                payload = dict(record.payload) if isinstance(record.payload, dict) else {}
                new_chains = new_chains or record.kind == "gauge_op_chain"
                if record.kind in {"uv_state", "gauge_collapse"}:
                    gates = payload.get("gates", {})
                    all_green = (
                        isinstance(gates, dict)
                        and bool(gates)
                        and all(v is True or v == "pass" for v in gates.values())
                    )
                    # Native green crystallizations (and preflight-probed green completions) are completed.
                    payload["completed"] = (
                        payload.get("directive") == "CRYSTALLIZE"
                        or payload.get("governor_directive") == "CRYSTALLIZE"
                        or (payload.get("directive") == "EPISTEMIC_PROBE" and all_green)
                    )
                if record.kind not in {"trajectory", "uv_state", "gauge_collapse", "verified_patch"}:
                    continue
                if not _verified(payload) or eta is None or not math.isfinite(eta) or eta < min_eta:
                    continue
                state = payload.get("state")
                state = state if isinstance(state, dict) else {}
                signature = payload.get("structural_signature", state.get("structural_signature"))
                if not signature:
                    # Native records do not retain the coupling matrix. Use the
                    # graph's existing topology-count encoder, never pretend to
                    # reconstruct its original SVD or rescan today's workspace.
                    shape = payload.get("coupling_shape", [1])
                    structural = graph._default_signature(
                        {"num_modules": shape[0], "num_gates": len(payload["gates"])}
                    )
                    signature = structural.as_dict()
                    payload["signature_origin"] = "topology_counts"
                try:
                    structural = StructuralSignature.from_payload(signature)
                    if (
                        not structural.spectrum
                        or not structural.motif_ratios
                        or not all(math.isfinite(v) for v in structural.to_vector())
                    ):
                        continue
                except (AttributeError, ValueError, TypeError):
                    continue
                payload["structural_signature"] = structural.as_dict()
                inserted = db.execute(
                    "INSERT OR IGNORE INTO episodes VALUES (?,?,?)", (digest, canonical_json(payload), eta)
                ).rowcount
                report["scanned_records"] += inserted
            groups = defaultdict(list)
            for digest, raw, eta in db.execute("SELECT hash,payload,eta FROM episodes ORDER BY hash"):
                payload = json.loads(raw)
                groups[canonical_json(payload["structural_signature"])].append((digest, payload, eta))
            for signature, episodes in sorted(groups.items()):
                if len(episodes) < min_support:
                    continue
                best = max(episodes, key=lambda e: (e[2], e[0]))
                for scale in (1, 2):
                    if scale == 2 and len(episodes) < 2 * min_support:
                        continue
                    payload = {
                        "structural_signature": json.loads(signature),
                        "support": len(episodes),
                        "guidance": best[1].get("guidance", "probe; lock tests; verify before commit"),
                        "sources": sorted(e[0] for e in episodes),
                        "scope": scope.as_dict(),
                    }
                    old = [
                        n
                        for n in graph.rules(scale=scale)
                        if canonical_json(n["payload"]["structural_signature"]) == signature
                    ]
                    same = next(
                        (n for n in old if all(n["payload"].get(k) == v for k, v in payload.items())), None
                    )
                    digest = (
                        same["hash"]
                        if same
                        else graph.put_node("rule", payload, scale=scale, eta_cog=best[2], scope=scope)
                    )
                    if not any(n["hash"] == digest for n in old):
                        report["promoted_rules"] += 1
                    for node in old:
                        if node["hash"] != digest:
                            supersede_node(
                                graph, node["hash"], digest, reason="new verified support or higher eta"
                            )
                            report["superseded_rules"] += 1
            library = ReflexLibrary(graph)
            outcomes = sink.records(kinds=("reflex_outcome",), oldest_first=False, limit=1, scope=scope)
            if outcomes:
                library.decay.restore(outcomes[0].payload)
            for reflex in library.reflexes():
                # ReflexLibrary already computes continuous recency/surprise decay.
                payload = {
                    "reflex": reflex.hash,
                    "confidence": round(reflex.confidence, 6),
                    "retired": reflex.confidence < library.confidence_threshold,
                }
                previous = sink.records(kinds=("reflex_decay",), scope=scope)
                if not any(r.payload == payload for r in previous):
                    sink.put("reflex_decay", payload, scope=scope)
                    report["decayed_reflexes"] += 1
                    report["retired_reflexes"] += int(payload["retired"])
            # Only replay when new observations arrived. Replay uses sampled sink
            # episodes and the existing isolated synthesizer; no LLM is supplied.
            if report["scanned_records"] or new_chains:
                prior_operators = {n["hash"] for n in graph.nodes(kind="operator_chain_reflex")}
                synthesis = Synthesizer(sink=sink, registry=OperatorRegistry(), reflex_library=library)
                fused = synthesis.compile_hot_chains(min_support=min_support)
                report["promoted_operators"] = len(
                    {n["hash"] for n in graph.nodes(kind="operator_chain_reflex")} - prior_operators
                )
                report["pruned_operators"] = len(fused.get("skipped", []))
            db.execute("INSERT OR REPLACE INTO progress VALUES (1,?)", (high,))
            db.commit()
            checkpoint = sink._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            graph_checkpoint = graph._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            report["wal_checkpointed"] = checkpoint[0] == graph_checkpoint[0] == 0
    return report


def export_latest_quotient(sink_path, *, user_id=None, agent_id=None, node_hash=None, key, kid):
    """Detached-sign the newest promoted L2 quotient without executing it."""

    from early_agi.a2a.signing import sign_artifact
    from early_agi.memory.ast_schema import export_quotient_agent

    scope = SinkScope(user_id=user_id, agent_id=agent_id)
    path = str(Path(sink_path).resolve())
    with (
        ColdSink(path, scope=scope) as sink,
        MeraGraph(sink, graph_path(path, user_id, agent_id)) as graph,
    ):
        candidates = [
            (node, schema)
            for node, schema in graph.ast_schemas()
            if node["scale"] >= 2
            and schema.proof is not None
            and (node_hash is None or node["hash"] == node_hash)
        ]
        if not candidates:
            raise ValueError("no promoted L2 proof-carrying schema is available for quotient export")
        _node, schema = candidates[0]
        artifact = export_quotient_agent(schema)
        return sign_artifact(artifact, key=key, kid=kid)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sink", required=True)
    parser.add_argument("--user-id")
    parser.add_argument("--agent-id")
    parser.add_argument("--watch-interval", type=float)
    parser.add_argument("--export-quotient", action="store_true")
    parser.add_argument("--node", help="optional quotient node hash")
    parser.add_argument("--key", help="HMAC key (or NETRON_QUOTIENT_KEY)")
    parser.add_argument("--kid", default="netron-local")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.export_quotient:
        import os

        key_text = args.key or os.environ.get("NETRON_QUOTIENT_KEY", "")
        if not key_text:
            parser.error("--export-quotient requires --key or NETRON_QUOTIENT_KEY")
        package = export_latest_quotient(
            args.sink,
            user_id=args.user_id,
            agent_id=args.agent_id,
            node_hash=args.node,
            key=key_text.encode("utf-8"),
            kid=args.kid,
        )
        encoded = json.dumps(package, sort_keys=True) + "\n"
        if args.output:
            args.output.write_text(encoded, encoding="utf-8")
        else:
            print(encoded, end="", flush=True)
        return 0
    if args.watch_interval is not None and args.watch_interval <= 0:
        parser.error("--watch-interval must be positive")
    try:
        while True:
            print(
                json.dumps(
                    consolidate(args.sink, user_id=args.user_id, agent_id=args.agent_id), sort_keys=True
                ),
                flush=True,
            )
            if args.watch_interval is None:
                return 0
            time.sleep(args.watch_interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
