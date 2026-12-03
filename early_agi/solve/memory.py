"""Durable untrusted proposal memory and Gauge-compatible ColdSink traces."""

import ast
import hashlib
import uuid
from pathlib import Path

from ..core.cold_sink import ColdSink, SinkScope
from ..memory.mera_graph import MeraGraph


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def signatures(sources):
    return {
        name: sha(ast.dump(ast.parse(text), include_attributes=False))
        for name, text in sources.items()
        if name.endswith(".py")
    }


class SolveMemory:
    def __init__(self, root):
        state = Path(root) / ".netron"
        if state.is_symlink():
            raise ValueError("unsafe runtime directory")
        state.mkdir(exist_ok=True)
        for name in ("sink.sqlite3", "mera.sqlite3"):
            if (state / name).is_symlink():
                raise ValueError("unsafe memory symlink")
        self.run_id = "solve-" + uuid.uuid4().hex
        self.sink = ColdSink(state / "sink.sqlite3", scope=SinkScope(run_id=self.run_id))
        self.graph = MeraGraph(self.sink, state / "mera.sqlite3")

    def event(self, directive, **details):
        self.sink.put("solve_event", {"directive": directive, **details})

    def recall(self, prompt, sources):
        shape = signatures(sources)
        for node in reversed(self.graph.nodes(kind="solve_candidate")):
            payload = node["payload"]
            if (
                payload.get("prompt_hash") == sha(prompt)
                and payload.get("signatures") == shape
                and payload.get("trusted") is False
                and payload.get("candidate") is True
            ):
                return payload.get("hunks", [])
        return []

    def record(self, prompt, before, after, result):
        if not result.success or result.verification_mode != "pytest_full":
            return
        hunks = [
            {"path": name, "search_block": before[name], "replace_block": after[name]}
            for name in before
            if before[name] != after[name] and before[name]
        ]
        self.graph.put_node(
            "solve_candidate",
            {
                "prompt": prompt,
                "prompt_hash": sha(prompt),
                "signatures": signatures(before),
                "contract_provenance": result.contract_provenance,
                "contract_hashes": result.contract_hashes,
                "contract_hash": sha(str(sorted(result.contract_hashes.items()))),
                "diff_hash": sha(result.diff),
                "verification_mode": result.verification_mode,
                "cost_status": result.cost_status,
                "run_id": self.run_id,
                "trusted": False,
                "candidate": True,
                "hunks": hunks,
            },
            scale=0,
        )

    def close(self):
        self.graph.close()
        self.sink.close()
