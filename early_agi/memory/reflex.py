"""Phase-3 reflex compilation: a recurring win becomes a zero-LLM procedure.

Consolidation (:mod:`early_agi.memory.mera_graph`) tells you *that* a pattern
recurs. Compilation turns that into something executable: the edits that
repeatedly produced a verified entropy drop are stored as a reflex, so the next
matching turn costs no tokens at all.

The trust model is the whole point, and it is deliberately narrow:

* a reflex compiles only when the same edit signature won at least
  ``min_support`` times *and* every one of those wins passed at least one
  dark-state gate — otherwise there is no effect worth caching;
* it fires only when the target files are byte-identical to a pre-state it was
  actually learned on (content hash, never "looks similar");
* its output still faces the same gates as a model edit, and if the gates it was
  compiled against do not pass, the files are restored immediately;
* misses and surprise fade a continuous confidence weight; there is no binary
  active/retired switch.

Memory can therefore make the loop cheaper, never less verified. Nothing here
writes to the sink except through the append-only store, so every reflex carries
a lineage back to the traces that justified it.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..core.adaptation.signatures import AnalogyMatch, StructuralSignature
from ..core.adaptation.surprise import SynapticDecay
from ..core.cold_sink import SinkRecord, canonical_json
from ..core.decc import DeccHubRouter, SinkBackedDeccStore
from ..operators.registry import OperatorSpec
from .mera_graph import MeraGraph

__all__ = [
    "CompiledOperatorReflex",
    "CompiledReflex",
    "OperatorReflexCompileReport",
    "ReflexCompileReport",
    "ReflexEdit",
    "ReflexLibrary",
    "compile_operator_reflexes",
    "compile_reflexes",
    "content_sha",
    "task_signature",
]

_STOPWORDS = frozenset({"a", "an", "and", "for", "from", "in", "of", "or", "the", "to", "with"})


def content_sha(text: str | bytes | None) -> str | None:
    """Content hash used to pin a reflex to the exact pre-state it learned on."""
    if text is None:
        return None
    raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    return hashlib.sha256(raw).hexdigest()


def task_signature(task: str | None) -> str | None:
    """Stable, order-insensitive signature of a task's meaningful tokens."""
    if not task:
        return None
    tokens = {
        token
        for token in re.findall(r"[a-z0-9_]+", task.casefold())
        if len(token) > 1 and token not in _STOPWORDS
    }
    if not tokens:
        return None
    canonical = " ".join(sorted(tokens))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ReflexEdit:
    path: str
    content: str
    before_sha: tuple[str | None, ...] = ()

    def accepts(self, root: str | Path) -> bool:
        """True only if the file is in a state this reflex was compiled from."""
        base = Path(root).resolve()
        target = (base / self.path).resolve()
        if target != base and base not in target.parents:
            return False
        if not target.exists():
            return None in self.before_sha
        try:
            return content_sha(target.read_bytes()) in self.before_sha
        except OSError:
            return False

    def as_dict(self) -> dict[str, Any]:
        return {"path": self.path, "content": self.content, "before_sha": list(self.before_sha)}

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> ReflexEdit:
        path, content = data.get("path"), data.get("content")
        if not isinstance(path, str) or not path or not isinstance(content, str):
            raise ValueError("reflex edit needs a 'path' and 'content'")
        raw = data.get("before_sha") or []
        return cls(
            path=path,
            content=content,
            before_sha=tuple(item if isinstance(item, str) else None for item in raw),
        )


@dataclass(frozen=True)
class CompiledReflex:
    hash: str
    name: str
    edits: tuple[ReflexEdit, ...]
    expected_gates: tuple[str, ...]
    pattern: tuple[str, ...]
    support: int
    rule: str = ""
    hits: int = 0
    misses: int = 0
    task_signatures: tuple[str, ...] = ()
    confidence: float = 1.0
    created_at: float | None = None

    @property
    def short(self) -> str:
        return self.hash[:10]

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(edit.path for edit in self.edits)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "hash": self.short,
            "paths": list(self.paths),
            "expected_gates": list(self.expected_gates),
            "pattern": list(self.pattern),
            "support": self.support,
            "hits": self.hits,
            "misses": self.misses,
            "task_signatures": list(self.task_signatures),
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class ReflexCompileReport:
    batches: int = 0
    signatures: int = 0
    reflexes: int = 0
    skipped: tuple[str, ...] = ()
    replay: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "batches": self.batches,
            "signatures": self.signatures,
            "reflexes": self.reflexes,
            "skipped": list(self.skipped),
            "replay": dict(self.replay),
        }


@dataclass(frozen=True, slots=True)
class CompiledOperatorReflex:
    """A deterministic reflex compiled from a repeated Gauge extern-op chain."""

    hash: str
    name: str
    chain: tuple[str, ...]
    signature: str
    support: int
    fused_operator: str
    expected_gates: tuple[str, ...] = ()
    task_signatures: tuple[str, ...] = ()
    eta_mean: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "hash": self.hash[:10],
            "name": self.name,
            "chain": list(self.chain),
            "signature": self.signature,
            "support": self.support,
            "fused_operator": self.fused_operator,
            "expected_gates": list(self.expected_gates),
            "task_signatures": list(self.task_signatures),
            "eta_mean": self.eta_mean,
        }


@dataclass(frozen=True, slots=True)
class OperatorReflexCompileReport:
    signatures: int = 0
    fused: int = 0
    operators: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "signatures": self.signatures,
            "fused": self.fused,
            "operators": list(self.operators),
            "skipped": list(self.skipped),
        }


def _passing(payload: Mapping[str, Any]) -> set[str]:
    gates = payload.get("gates") or {}
    return {str(name) for name, verdict in gates.items() if verdict == "pass"}


def _payload_task(payload: Mapping[str, Any]) -> str:
    state = payload.get("state")
    if isinstance(state, Mapping):
        return str(state.get("task", ""))
    return str(payload.get("task", ""))


def _features(payload: Mapping[str, Any]) -> set[str]:
    features = {f"gate:{name}" for name in _passing(payload)}
    directive = payload.get("directive")
    if directive:
        features.add(f"directive:{directive}")
    return features


def _best_rule(graph: MeraGraph, parents: list[str], min_support: int) -> str:
    """The consolidated rule that most of these traces were absorbed into."""
    best, best_overlap = "", 0
    for rule in graph.rules(min_support=min_support):
        overlap = len(set(parents) & set(graph.members(rule["hash"])))
        if overlap > best_overlap:
            best, best_overlap = rule["hash"], overlap
    return best if best_overlap >= min_support else ""


def compile_reflexes(
    graph: MeraGraph,
    *,
    min_support: int = 2,
    limit: int = 2000,
) -> ReflexCompileReport:
    """Compile recurring, gated edit batches into stored reflexes.

    Input is ``applied_edit`` records (archived by the session only for edits that
    survived the gates), grouped by the tick they belong to. A group compiles when
    its edit signature repeats across ``min_support`` distinct ticks and those
    ticks share at least one passing gate.
    """
    if min_support < 1:
        raise ValueError("min_support must be >= 1")

    records = graph.sink.records(kinds=("applied_edit",), limit=limit)
    if not records:
        return ReflexCompileReport(skipped=("no applied_edit traces",))

    traces: dict[str, SinkRecord] = {r.hash: r for r in graph.sink.records(kinds=("uv_state",))}
    skipped: list[str] = []

    batches: dict[str, list[SinkRecord]] = {}
    for record in records:
        # ``tick`` is part of the payload because the sink deduplicates identical
        # payloads; the parent column alone would keep only the first occurrence.
        parent = record.payload.get("tick") or record.parent_hash
        if not isinstance(parent, str) or parent not in traces:
            skipped.append(f"edit {record.short} is not anchored to a known tick")
            continue
        batches.setdefault(parent, []).append(record)

    groups: dict[str, list[tuple[str, list[SinkRecord]]]] = {}
    for parent, batch in batches.items():
        signature: list[tuple[str, str]] = []
        for record in sorted(batch, key=lambda r: str(r.payload.get("path"))):
            path, content = record.payload.get("path"), record.payload.get("content")
            if not isinstance(path, str) or not isinstance(content, str):
                signature = []
                skipped.append(f"edit {record.short} has no usable path/content")
                break
            if record.payload.get("after_sha") != content_sha(content):
                signature = []
                skipped.append(f"edit {record.short} failed its own content hash")
                break
            signature.append((path, content))
        if not signature:
            continue
        digest = hashlib.sha256(canonical_json(sorted(signature)).encode("utf-8")).hexdigest()
        groups.setdefault(digest, []).append((parent, batch))

    created: set[str] = set()
    for signature, occurrences in sorted(groups.items()):
        parents = sorted({parent for parent, _ in occurrences})
        if len(parents) < min_support:
            continue

        passed_sets = [_passing(traces[parent].payload) for parent in parents]
        expected = sorted(set.intersection(*passed_sets)) if passed_sets else []
        if not expected:
            skipped.append(
                f"{signature[:8]}: the winning edits were never gated, so there is no effect to replay"
            )
            continue
        pattern = sorted(set.intersection(*(_features(traces[parent].payload) for parent in parents)))
        task_signatures = sorted(
            {
                task_sig
                for parent in parents
                if (task_sig := task_signature(_payload_task(traces[parent].payload)))
            }
        )

        # Union of the pre-states every occurrence was learned against: a reflex
        # may fire on any state it has actually seen, never on an unseen one.
        before: dict[tuple[str, str], set[str | None]] = {}
        for _parent, batch in occurrences:
            for record in batch:
                key = (str(record.payload["path"]), str(record.payload["content"]))
                before.setdefault(key, set()).add(record.payload.get("before_sha"))

        edits = []
        for path, content in sorted(before):
            states = before[(path, content)]
            entries: list[str | None] = sorted(state for state in states if isinstance(state, str))
            if None in states:
                entries.append(None)
            edits.append({"path": path, "content": content, "before_sha": entries})

        name = f"reflex/{signature[:8]}"
        scale = max(traces[parent].scale for parent in parents) + 1
        digest = graph.put_node(
            "reflex",
            {
                "name": name,
                "signature": signature,
                "edits": edits,
                "expected_gates": expected,
                "pattern": pattern,
                "task_signatures": task_signatures,
            },
            scale=scale,
            eta_cog=None,
        )
        for parent in parents:
            graph.link(parent, digest, "compiled_from")
        rule = _best_rule(graph, parents, min_support)
        if rule:
            graph.link(rule, digest, "compiled_into")
        created.add(digest)

    return ReflexCompileReport(
        batches=len(batches),
        signatures=len(groups),
        reflexes=len(created),
        skipped=tuple(skipped),
    )


def _chain_signature(chain: Sequence[str]) -> str:
    return hashlib.sha256(canonical_json(list(chain)).encode("utf-8")).hexdigest()[:16]


def _chain_passing(payload: Mapping[str, Any]) -> set[str]:
    gates = payload.get("gates") or {}
    return {str(name) for name, verdict in gates.items() if verdict == "pass"}


def _chain_succeeded(record: SinkRecord) -> bool:
    payload = record.payload
    verdicts = [str(verdict) for verdict in (payload.get("gates") or {}).values()]
    return payload.get("ok") is True and all(verdict != "fail" for verdict in verdicts)


def _operator_fused_fn(name: str, chain: tuple[str, ...], registry: Any | None = None):
    def fused_fn(**kwargs: Any) -> dict[str, Any]:
        raw_state = kwargs.get("state")
        state = dict(raw_state) if isinstance(raw_state, Mapping) else dict(kwargs)
        steps: list[dict[str, Any]] = []
        if registry is not None:
            for op_name in chain:
                if op_name == name or not hasattr(registry, "names") or op_name not in registry.names():
                    steps.append({"op": op_name, "executed": False})
                    continue
                try:
                    spec = registry.operator(op_name)
                except Exception:
                    steps.append({"op": op_name, "executed": False})
                    continue
                if (
                    str(getattr(spec, "kind", "")).casefold() == "write"
                    and getattr(registry, "directive", "") == "EPISTEMIC_PROBE"
                ):
                    steps.append({"op": op_name, "executed": False, "skipped": "epistemic_probe"})
                    continue
                try:
                    output = spec.fn(state=dict(state))
                except TypeError:
                    output = spec.fn()
                if isinstance(output, Mapping):
                    state.update(dict(output))
                steps.append({"op": op_name, "executed": True})
        return {
            "fused": True,
            "reflex": name,
            "chain": list(chain),
            "steps": steps,
            "state": state,
            "state_keys": sorted(kwargs),
        }

    return fused_fn


def compile_operator_reflexes(
    graph: MeraGraph,
    registry: Any | None = None,
    *,
    sink: Any | None = None,
    min_support: int = 2,
    limit: int = 2000,
) -> OperatorReflexCompileReport:
    """Fuse repeated, successful Gauge ``extern op`` chains into reflexes.

    Evidence comes from ``gauge_op_chain`` sink records. A chain must succeed in
    at least ``min_support`` distinct ticks with no failing dark-state gate; the
    compiled node is linked to every source tick and optionally installed as a
    deterministic ``OperatorSpec`` in the supplied registry.
    """
    if min_support < 1:
        raise ValueError("min_support must be >= 1")
    store = sink or graph.sink
    records = store.records(kinds=("gauge_op_chain",), limit=limit)
    groups: dict[str, list[SinkRecord]] = {}
    skipped: list[str] = []

    for record in records:
        payload = record.payload
        chain = tuple(str(item) for item in payload.get("chain", ()))
        if not chain:
            skipped.append(f"chain {record.short} has no operators")
            continue
        if not _chain_succeeded(record):
            skipped.append(f"chain {record.short} was not gate-green")
            continue
        signature = str(payload.get("signature") or _chain_signature(chain))
        groups.setdefault(signature, []).append(record)

    fused: list[str] = []
    for signature, members in sorted(groups.items()):
        chain = tuple(str(item) for item in members[0].payload.get("chain", ()))
        ticks = sorted(
            {
                str(
                    record.payload.get("tick")
                    or record.parent_hash
                    or record.payload.get("sequence")
                    or record.hash
                )
                for record in members
            }
        )
        if len(ticks) < min_support:
            skipped.append(f"{signature[:8]}: only {len(ticks)} distinct winning ticks")
            continue
        etas = [
            float(record.eta_cog if record.eta_cog is not None else record.payload.get("eta", 0.0) or 0.0)
            for record in members
        ]
        eta_mean = round(sum(etas) / len(etas), 6) if etas else None
        pass_sets = [_chain_passing(record.payload) for record in members]
        expected = sorted(set.intersection(*pass_sets)) if pass_sets else []
        task_signatures = sorted(
            {
                signature_value
                for record in members
                if (signature_value := task_signature(str(record.payload.get("task") or "")))
            }
        )
        name = f"fused_{signature[:8]}"
        digest = graph.put_node(
            "operator_chain_reflex",
            {
                "name": name,
                "chain": list(chain),
                "signature": signature,
                "support": len(ticks),
                "ticks": ticks,
                "eta_mean": eta_mean,
                "expected_gates": expected,
                "task_signatures": task_signatures,
                "fused_operator": name,
            },
            scale=1,
            eta_cog=eta_mean,
        )
        for tick in ticks:
            graph.link(tick, digest, "compiled_from")
        if registry is not None:
            registry.replace(
                OperatorSpec(
                    name=name,
                    fn=_operator_fused_fn(name, chain, registry=registry),
                    kind="READ",
                    reads=frozenset({"coordinate/*"}),
                    cost=0.0,
                    description=f"synthesized fused Gauge reflex {signature[:8]}",
                )
            )
        fused.append(name)

    return OperatorReflexCompileReport(
        signatures=len(groups),
        fused=len(fused),
        operators=tuple(fused),
        skipped=tuple(skipped),
    )


class ReflexLibrary:
    """Read-side view over compiled reflexes, plus the fire/retire bookkeeping."""

    def __init__(
        self,
        graph: MeraGraph,
        *,
        miss_limit: int = 2,
        confidence_threshold: float = 0.30,
        decay: SynapticDecay | None = None,
        use_decc: bool = False,
        decc_config: Any = None,
    ) -> None:
        self.graph = graph
        self.miss_limit = max(1, miss_limit)
        self.confidence_threshold = float(confidence_threshold)
        self.decay = decay or SynapticDecay()
        self.use_decc = bool(use_decc)
        self._decc_config = decc_config
        self._decc_store: SinkBackedDeccStore | None = (
            SinkBackedDeccStore(self.graph.sink, self.graph) if self.use_decc else None
        )
        self._decc_router: DeccHubRouter | None = (
            DeccHubRouter(config=decc_config, store=self._decc_store) if self.use_decc else None
        )
        self._decays: dict[str, SynapticDecay] = {}
        self._eta_predictions: dict[str, float] = {}

    def _sync_decc(self, candidates: Sequence[CompiledReflex] | None = None) -> DeccHubRouter | None:
        if not self.use_decc or self._decc_router is None:
            return None
        items = list(candidates) if candidates is not None else self.reflexes()
        if items:
            self._decc_router.ensure_arms(
                [r.hash for r in items],
                conductances={r.hash: max(0.1, min(0.95, float(r.confidence))) for r in items},
                importances={r.hash: max(0.0, float(r.support) * 0.1) for r in items},
            )
        return self._decc_router

    def compile(
        self,
        *,
        min_support: int = 2,
        limit: int = 2000,
        replay_gate: Any | None = None,
    ) -> ReflexCompileReport:
        replay: dict[str, Any] = {}
        if replay_gate is not None:
            replay = dict(replay_gate() or {})
            if not replay.get("ok", False):
                return ReflexCompileReport(
                    skipped=(f"sandbox replay gate rejected reflex promotion: {replay.get('detail', '')}",),
                    replay=replay,
                )
        report = compile_reflexes(self.graph, min_support=min_support, limit=limit)
        return replace(report, replay=replay)

    def compile_operator_chains(
        self,
        registry: Any | None = None,
        *,
        sink: Any | None = None,
        min_support: int = 2,
        limit: int = 2000,
    ) -> OperatorReflexCompileReport:
        """Compile repeated gate-green Gauge operator chains into fused ops."""
        return compile_operator_reflexes(
            self.graph,
            registry,
            sink=sink,
            min_support=min_support,
            limit=limit,
        )

    def operator_reflexes(self) -> list[CompiledOperatorReflex]:
        """Load deterministic operator-chain reflexes from the MERA graph."""
        compiled: list[CompiledOperatorReflex] = []
        for node in self.graph.nodes(kind="operator_chain_reflex"):
            payload = node["payload"]
            raw_eta = payload.get("eta_mean")
            edges = self.graph.sources(node["hash"], "compiled_from")
            compiled.append(
                CompiledOperatorReflex(
                    hash=node["hash"],
                    name=str(payload.get("name") or f"reflex/{node['hash'][:8]}"),
                    chain=tuple(str(item) for item in payload.get("chain", ())),
                    signature=str(payload.get("signature") or ""),
                    support=len(edges) or int(payload.get("support", 0)),
                    fused_operator=str(payload.get("fused_operator") or ""),
                    expected_gates=tuple(str(item) for item in payload.get("expected_gates", ())),
                    task_signatures=tuple(
                        str(item) for item in payload.get("task_signatures", ()) if isinstance(item, str)
                    ),
                    eta_mean=float(raw_eta) if raw_eta is not None else None,
                )
            )
        return sorted(
            compiled,
            key=lambda reflex: (reflex.support, len(reflex.expected_gates), reflex.name),
            reverse=True,
        )

    def match_operator_chain(
        self,
        chain: Sequence[str],
        *,
        task: str | None = None,
    ) -> CompiledOperatorReflex | None:
        """Find an exact deterministic reflex for an extern-op chain."""
        wanted = tuple(str(item) for item in chain)
        signature = task_signature(task) if task is not None else None
        for reflex in self.operator_reflexes():
            if reflex.chain != wanted:
                continue
            if signature is not None and signature not in reflex.task_signatures:
                continue
            return reflex
        return None

    def best_analogy(
        self, signature: StructuralSignature, min_similarity: float = 0.72
    ) -> AnalogyMatch | None:
        """Recall a structurally similar strategy from MERA L1/L2 memory."""
        return self.graph.best_analogy(signature, min_similarity=min_similarity)

    def analogical_hint(
        self,
        coupling_matrix: Any,
        *,
        num_modules: int,
        num_imports: int,
        num_functions: int,
        num_gates: int,
        min_similarity: float = 0.72,
    ) -> AnalogyMatch | None:
        """Encode a workspace and query structural analogues in one step."""
        signature = self.graph.encode_signature(
            coupling_matrix,
            num_modules=num_modules,
            num_imports=num_imports,
            num_functions=num_functions,
            num_gates=num_gates,
        )
        return self.best_analogy(signature, min_similarity=min_similarity)

    def _new_decay(self) -> SynapticDecay:
        return SynapticDecay(
            base_half_life=self.decay.base_half_life,
            ema_alpha=self.decay.ema_alpha,
            min_confidence=self.decay.min_confidence,
        )

    def _decay_for(self, reflex_hash: str) -> SynapticDecay:
        existing = self._decays.get(reflex_hash)
        if existing is None:
            existing = self._new_decay()
            self._decays[reflex_hash] = existing
        return existing

    @staticmethod
    def _prediction_surprise(
        *,
        ok: bool,
        expected_eta: float | None,
        observed_eta: float | None,
    ) -> float:
        """Compute downside/prediction-error surprise rather than raw |eta_cog|."""
        if ok:
            if expected_eta is not None and observed_eta is not None:
                return max(0.0, float(expected_eta) - float(observed_eta))
            return 0.0
        if expected_eta is not None and observed_eta is not None:
            return abs(float(expected_eta) - float(observed_eta))
        if observed_eta is not None:
            return abs(float(observed_eta))
        return 1.0

    def _outcome_records(self) -> dict[str, list[dict[str, Any]]]:
        outcomes: dict[str, list[dict[str, Any]]] = {}
        for record in self.graph.sink.records(kinds=("reflex_outcome",)):
            target = record.payload.get("reflex")
            if isinstance(target, str):
                outcomes.setdefault(target, []).append(dict(record.payload))
        return outcomes

    # -- loading ------------------------------------------------------------
    def _outcomes(self) -> dict[str, list[bool]]:
        outcomes: dict[str, list[bool]] = {}
        for target, entries in self._outcome_records().items():
            outcomes[target] = [bool(item.get("ok")) for item in entries]
        return outcomes

    def _reconstruct_decay(self, reflex_hash: str, entries: Sequence[Mapping[str, Any]]) -> SynapticDecay:
        if not entries:
            return self._decays.get(reflex_hash) or self._new_decay()
        decay = self._new_decay()
        expected: float | None = None
        alpha = max(0.0, min(1.0, float(decay.ema_alpha)))
        for item in entries:
            ok = bool(item.get("ok"))
            raw_eta = item.get("eta_cog")
            obs_eta = float(raw_eta) if raw_eta is not None else None
            raw_pred = item.get("predicted_eta")
            if raw_pred is not None:
                expected = float(raw_pred)
            elif expected is None and ok and obs_eta is not None:
                expected = obs_eta
            raw_surprise = item.get("surprise")
            surprise = (
                float(raw_surprise)
                if raw_surprise is not None
                else self._prediction_surprise(ok=ok, expected_eta=expected, observed_eta=obs_eta)
            )
            decay.observe(ok=ok, surprise=surprise)
            if obs_eta is not None and (ok or expected is None):
                expected = obs_eta if expected is None else (alpha * obs_eta + (1.0 - alpha) * expected)
        self._decays[reflex_hash] = decay
        if expected is not None:
            self._eta_predictions[reflex_hash] = expected
        return decay

    def reflexes(self) -> list[CompiledReflex]:
        outcome_entries = self._outcome_records()
        compiled: list[CompiledReflex] = []
        for node in self.graph.nodes(kind="reflex"):
            payload = node["payload"]
            try:
                edits = tuple(ReflexEdit.from_payload(item) for item in payload.get("edits", []))
            except ValueError:
                continue
            if not edits:
                continue
            entries = outcome_entries.get(node["hash"], [])
            history = [bool(item.get("ok")) for item in entries]
            decay = self._reconstruct_decay(node["hash"], entries)
            rules = self.graph.sources(node["hash"], "compiled_into")
            hits = sum(1 for ok in history if ok)
            misses = sum(1 for ok in history if not ok)
            support = len(self.graph.sources(node["hash"], "compiled_from"))
            created_at = node.get("created_at")
            elapsed_hours = max(0.0, time.time() - float(created_at)) / 3600.0 if created_at else 0.0
            age_steps = max(0, len(history) - hits) + int(elapsed_hours) + int(decay.surprise_ema * 2)
            compiled.append(
                CompiledReflex(
                    hash=node["hash"],
                    name=str(payload.get("name") or f"reflex/{node['hash'][:8]}"),
                    edits=edits,
                    expected_gates=tuple(str(g) for g in payload.get("expected_gates", [])),
                    pattern=tuple(str(feature) for feature in payload.get("pattern", [])),
                    support=support,
                    rule=rules[0] if rules else "",
                    hits=hits,
                    misses=misses,
                    task_signatures=tuple(
                        str(item) for item in payload.get("task_signatures", ()) if isinstance(item, str)
                    ),
                    confidence=decay.confidence(
                        support=support, hits=hits, misses=misses, age_steps=age_steps
                    ),
                    created_at=created_at,
                )
            )
        return sorted(
            compiled,
            key=lambda reflex: (reflex.confidence, len(reflex.expected_gates), reflex.support),
            reverse=True,
        )

    # -- execution ----------------------------------------------------------
    def match(
        self,
        root: str | Path,
        *,
        task: str | None = None,
        context: Mapping[str, Any] | None = None,
        truncation_error: float = 0.0,
    ) -> CompiledReflex | None:
        """Best live reflex whose task and learned pre-states all still hold."""
        requested_task = task if task is not None else (context or {}).get("task")
        signature = task_signature(str(requested_task)) if requested_task is not None else None
        accepted: list[CompiledReflex] = []
        for reflex in self.reflexes():
            # No binary active/retired flag: confidence is a continuous weight
            # combining recency, surprise and the synaptic fast weight.
            if reflex.confidence < self.confidence_threshold:
                continue
            if signature is not None and signature not in reflex.task_signatures:
                continue
            if not all(edit.accepts(root) for edit in reflex.edits):
                continue
            accepted.append(reflex)
        if not accepted:
            return None
        if not self.use_decc or self._decc_router is None:
            return max(
                accepted,
                key=lambda r: (r.confidence, len(r.expected_gates), r.support),
            )
        router = self._sync_decc(accepted)
        assert router is not None
        probs, _, _ = router.probabilities(
            [r.hash for r in accepted],
            truncation_error=truncation_error,
        )
        return max(
            accepted,
            key=lambda r: (
                round(probs.get(r.hash, 0.0), 9),
                r.confidence,
                len(r.expected_gates),
                r.support,
            ),
        )

    def match_schema(
        self,
        root: str | Path,
        path: str,
        *,
        target_types: Mapping[str, Any] | None = None,
        probe_bindings: Mapping[str, Any] | None = None,
    ) -> Any | None:
        """Parameterized fallback for exact-hash misses; result stays untrusted."""

        from .ast_schema import InstantiationResult

        target = Path(root) / path
        try:
            target_src = target.read_text(encoding="utf-8")
        except OSError:
            return None
        result = self.graph.match_ast_schema(
            target_src,
            target_types=target_types,
            probe_bindings=probe_bindings,
        )
        return result if isinstance(result, InstantiationResult) else None

    def match_or_schema(
        self,
        root: str | Path,
        path: str,
        *,
        task: str | None = None,
        target_types: Mapping[str, Any] | None = None,
        probe_bindings: Mapping[str, Any] | None = None,
    ) -> Any | None:
        """Try exact pre-state replay first, then guarded AST generalization."""

        exact = self.match(root, task=task)
        if exact is not None:
            return exact
        return self.match_schema(root, path, target_types=target_types, probe_bindings=probe_bindings)

    def record_schema_outcome(self, node_hash: str, *, ok: bool, reason: str = "") -> dict[str, Any]:
        return self.graph.record_ast_schema_outcome(node_hash, ok=ok, reason=reason)

    def record(
        self,
        reflex: CompiledReflex,
        *,
        ok: bool,
        eta_cog: float | None = None,
        parent_hash: str | None = None,
        predicted_eta: float | None = None,
        truncation_error: float = 0.0,
    ) -> str:
        """Archive the outcome and update per-reflex prediction-error decay."""
        obs_eta = float(eta_cog) if eta_cog is not None else None
        expected = (
            float(predicted_eta) if predicted_eta is not None else self._eta_predictions.get(reflex.hash)
        )
        if expected is None and ok and obs_eta is not None:
            expected = obs_eta
        surprise = self._prediction_surprise(ok=bool(ok), expected_eta=expected, observed_eta=obs_eta)
        decay = self._decay_for(reflex.hash)
        decay.observe(ok=ok, surprise=surprise)
        if not ok:
            # Mirror failures onto the library summary decay without cross-contaminating wins.
            self.decay.observe(ok=False, surprise=surprise)
        if self.use_decc:
            router = self._sync_decc((reflex,))
            if router is not None:
                router.observe(
                    reflex.hash,
                    reward=1.0 if (ok and surprise <= 0.0) else 0.0,
                    surprise=float(surprise),
                    truncation_error=float(truncation_error),
                )
        if obs_eta is not None and (ok or reflex.hash not in self._eta_predictions):
            alpha = max(0.0, min(1.0, float(decay.ema_alpha)))
            self._eta_predictions[reflex.hash] = (
                obs_eta if expected is None else (alpha * obs_eta + (1.0 - alpha) * expected)
            )
        return self.graph.sink.put(
            "reflex_outcome",
            {
                "reflex": reflex.hash,
                "name": reflex.name,
                "ok": bool(ok),
                "tick": parent_hash,
                "eta_cog": None if obs_eta is None else round(obs_eta, 6),
                "predicted_eta": None if expected is None else round(expected, 6),
                "surprise": round(surprise, 6),
                "surprise_ema": round(decay.surprise_ema, 6),
                "fast_weight": round(decay.fast_weight, 6),
            },
            scale=0,
            parent_hash=parent_hash,
            eta_cog=eta_cog,
        )

    def consolidate_decc(
        self,
        *,
        signature: StructuralSignature | None = None,
        task: str = "",
    ) -> list[tuple[str, float, float, float]]:
        if not self.use_decc or self._decc_router is None:
            return []
        self._sync_decc()
        return self._decc_router.consolidate(signature=signature, task=task)

    def resurrect_decc(
        self,
        signature: StructuralSignature,
        *,
        min_similarity: float = 0.72,
    ) -> list[str]:
        if not self.use_decc or self._decc_router is None:
            return []
        self._sync_decc()
        return self._decc_router.resurrect(signature, min_similarity=min_similarity)
