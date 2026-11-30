"""Six small governance operations, independent of the MCP transport."""

from __future__ import annotations

import base64
import json
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from early_agi.backends import get_backend
from early_agi.bridge.workspace import Workspace
from early_agi.config import Settings
from early_agi.core.cold_sink import ColdSink
from early_agi.core.consolidator import graph_path
from early_agi.core.coupling import RepoScanner
from early_agi.gauge.vm import GaugeVM
from early_agi.memory.mera_graph import MeraGraph
from early_agi.memory.reflex import ReflexLibrary
from early_agi.operators.registry import build_default_registry


class GovernanceTools:
    def __init__(self, repo_path, *, sink_path=None, user_id=None, agent_id=None, allow_writes=False):
        self.workspace = Workspace(repo_path, sink_path=sink_path, user_id=user_id, agent_id=agent_id)
        self.allow_writes = allow_writes

    def workspace_for(self, repo_path):
        if Path(repo_path).resolve() != self.workspace.root:
            raise ValueError("repo_path must match the locally configured workspace")
        return self.workspace

    def scan(self, repo_path, backend="bounded_chi", chi_max=4):
        workspace = self.workspace_for(repo_path)
        if not 1 <= chi_max <= 64:
            raise ValueError("chi_max must be in [1,64]")
        graph = RepoScanner(workspace.root).scan()
        coupling = graph.coupling()
        report = get_backend(backend).measure_entanglement(coupling.matrix, chi_max=chi_max)
        pairs = sorted(
            [(name, target, count) for name, edges in graph.edges.items() for target, count in edges.items()],
            key=lambda p: (-p[2], p[0], p[1]),
        )[:10]
        return {**report.as_dict(), "high_coupling_pairs": pairs}

    def verify(self, repo_path, gates=None, timeout_s=30):
        return self.workspace_for(repo_path).verify(gates, timeout_s)

    def snapshot(self, repo_path, label, user_id=None, run_id=None):
        workspace = self.workspace_for(repo_path)
        if user_id is not None and user_id != workspace.scope.user_id:
            raise ValueError("user_id must match locally configured scope")
        return {"state_hash": workspace.snapshot(label, run_id=run_id)}

    def rollback(self, repo_path, state_hash):
        if not self.allow_writes:
            raise PermissionError("rollback requires server --allow-writes")
        return self.workspace_for(repo_path).rollback(state_hash)

    def recall(self, repo_path, query_motif=None, latest_only=True):
        workspace = self.workspace_for(repo_path)
        with (
            ColdSink(workspace.sink_path, scope=workspace.scope) as sink,
            MeraGraph(
                sink, graph_path(workspace.sink_path, workspace.scope.user_id, workspace.scope.agent_id)
            ) as graph,
        ):
            rules = graph.rules(latest_only=latest_only)
            reflexes = [r.as_dict() for r in ReflexLibrary(graph).reflexes()]
            if query_motif:
                rules = [n for n in rules if query_motif in json.dumps(n["payload"], sort_keys=True)]
                reflexes = [r for r in reflexes if query_motif in json.dumps(r, sort_keys=True)]
            # Guidance only: never serialize raw learned patches or source files.
            summaries = [
                {
                    "hash": n["hash"],
                    "payload": {
                        k: v
                        for k, v in n["payload"].items()
                        if k in {"rule", "strategy_hint", "support", "pattern", "confidence"}
                    },
                }
                for n in rules[:20]
            ]
            return _compact({"rules": summaries, "reflexes": reflexes[:20]})

    def run_gauge(self, source_or_path, repo_path, allow_writes=False):
        workspace = self.workspace_for(repo_path)
        if allow_writes and not self.allow_writes:
            raise PermissionError("write execution requires server --allow-writes")
        source = source_or_path
        if "\n" not in source_or_path and source_or_path.endswith(".gauge"):
            source = workspace.path(source_or_path).read_text()
        # Gauge always executes on a disposable copy. Only a separately verified
        # diff can cross back to the primary workspace, even for approved writes.
        with tempfile.TemporaryDirectory(prefix="netron-gauge-") as tmp:
            workspace.copy_to(tmp)
            registry = build_default_registry(tmp, allow_shell=False)
            if not allow_writes:
                registry.isolate_writes(reason="EPISTEMIC_PROBE bridge read-only policy")
            with ExitStack() as stack:
                sink = stack.enter_context(
                    ColdSink(workspace.sink_path, scope=replace(workspace.scope, run_id=uuid4().hex))
                )
                vm = GaugeVM(
                    tmp,
                    registry=registry,
                    sink=sink,
                    settings=Settings(
                        mera_path=graph_path(
                            workspace.sink_path, workspace.scope.user_id, workspace.scope.agent_id
                        )
                    ),
                )
                stack.callback(vm.graph.close)
                result = vm.run(source).as_dict()
                result["receipt"] = sink.put(
                    "gauge_bridge_execution",
                    {
                        "gates": result.get("gates", {}),
                        "status": result.get("status"),
                        "violations": result.get("violations", [])[:10],
                        "mode": "approved" if allow_writes else "EPISTEMIC_PROBE",
                    },
                )
                if not allow_writes:
                    result["mode"] = "EPISTEMIC_PROBE"
                    return _gauge_summary(result)
                if (
                    result.get("violations")
                    or result.get("status") == "error"
                    or any(v != "pass" for v in result.get("gates", {}).values())
                ):
                    return {"status": "failed", "constraints": result.get("violations", [])[:10]}
                staged = Workspace(tmp)
                before, after = workspace.files(), staged.files()
                edits = {
                    name: base64.b64decode(after[name]["data"]).decode() if name in after else None
                    for name in before.keys() | after.keys()
                    if before.get(name) != after.get(name)
                }
                return workspace.apply_patch(edits, allow_writes=True) if edits else _gauge_summary(result)

    def recent(self):
        with ColdSink(self.workspace.sink_path, scope=self.workspace.scope) as sink:
            clause, parameters = sink._scope_filter(self.workspace.scope)
            rows = sink._conn.execute(
                "SELECT id,hash,created_at,user_id,agent_id,run_id FROM state_commits WHERE 1=1"
                + clause
                + " ORDER BY id DESC LIMIT 20",
                parameters,
            ).fetchall()
            return [
                dict(
                    zip(
                        ("commit_id", "state_hash", "created_at", "user_id", "agent_id", "run_id"),
                        row,
                        strict=True,
                    )
                )
                for row in rows
            ]


def _compact(value):
    """Bound nested tool metadata independently of workspace/source size."""
    if isinstance(value, dict):
        return {str(k)[:100]: _compact(v) for k, v in list(value.items())[:20]}
    if isinstance(value, (list, tuple)):
        return [_compact(v) for v in value[:20]]
    return value[:500] if isinstance(value, str) else value


def _gauge_summary(result):
    return _compact(
        {
            key: result[key]
            for key in ("status", "ok", "backend", "mode", "receipt", "gates", "violations", "governor")
            if key in result
        }
    )
