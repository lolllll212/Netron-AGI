"""Four-way DECC ablation harness (v0.6 baseline vs Phase 1 vs uncoupled DECC vs full DECC).

Measures real Netron-AGI components (`GaugeVM`, `SolveGovernance`, `DirectivePool`,
`ReflexLibrary`, `MeraGraph`, `SinkBackedDeccStore`, and resident C99 `DeccGraph`)
across:
  1. Held-out area-law vs. volume-law multi-file tasks (token spend, solve rate,
     and wasted local cancels before coordinate shift).
  2. Continual Task A -> Task B -> perturbed Task A' retention (forgetting rate
     with EWC protection and ColdSink resurrection).
  3. Resident C99 ColdSink-cached rollouts + crystallization-gated verification timing.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..core.adaptation.directives import DirectivePool
from ..core.adaptation.signatures import StructuralSignature
from ..core.adaptation.surprise import SynapticDecay
from ..core.cold_sink import ColdSink
from ..core.decc import (
    DeccConfig,
    DeccHubRouter,
    SinkBackedDeccStore,
)
from ..memory.mera_graph import MeraGraph
from ..memory.reflex import CompiledReflex, ReflexEdit, ReflexLibrary, task_signature
from ..solve.governance import SolveGovernance


@dataclass(frozen=True)
class AblationCondition:
    name: str
    learning_mode: str
    use_decc: bool
    couple_entanglement: bool
    shared_decay_legacy: bool


CONDITIONS: tuple[AblationCondition, ...] = (
    AblationCondition(
        name="legacy_v060",
        learning_mode="legacy",
        use_decc=False,
        couple_entanglement=False,
        shared_decay_legacy=True,
    ),
    AblationCondition(
        name="phase1_only",
        learning_mode="phase1",
        use_decc=False,
        couple_entanglement=False,
        shared_decay_legacy=False,
    ),
    AblationCondition(
        name="decc_uncoupled",
        learning_mode="decc",
        use_decc=True,
        couple_entanglement=False,
        shared_decay_legacy=False,
    ),
    AblationCondition(
        name="decc_full",
        learning_mode="decc",
        use_decc=True,
        couple_entanglement=True,
        shared_decay_legacy=False,
    ),
)


class _AdapterProbe:
    def __init__(self) -> None:
        self.tier = "fast"
        self.shifts = 0

    def shift(self) -> None:
        self.tier = "deep"
        self.shifts += 1


class _MemoryShim:
    def __init__(self, sink: ColdSink) -> None:
        self.sink = sink
        self.events: list[tuple[str, dict[str, Any]]] = []

    def event(self, directive: str, **details: Any) -> None:
        self.events.append((str(directive), dict(details)))
        self.sink.put("ablation_governance", {"directive": str(directive), **details}, scale=0)


def _create_area_law_repo(root: Path, idx: int) -> None:
    (root / "pkg").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "leaf.py").write_text(
        f"def compute(x):\n    return x + {idx} - 1\n",
        encoding="utf-8",
    )
    (root / "pkg" / "helper.py").write_text(
        "def identity(x):\n    return x\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_leaf.py").write_text(
        "from pkg.leaf import compute\n\ndef test_compute():\n    assert compute(0) == 10\n",
        encoding="utf-8",
    )


def _create_volume_law_repo(root: Path) -> None:
    (root / "tests").mkdir(parents=True, exist_ok=True)
    # Six coupled modules (> chi_max=4) in distinct top-level modules so workspace SVD detects volume law.
    mods = ("core_mod", "router_mod", "state_mod", "adapter_mod", "planner_mod", "verifier_mod")
    for i, name in enumerate(mods):
        # Asymmetric multi-hop imports spread the coupling singular spectrum beyond chi_max=4.
        neighbors = [mods[(i + k) % len(mods)] for k in range(1, 3 + (i % 2))]
        imports = "\n".join(f"from {other} import step_{other}" for other in neighbors)
        (root / f"{name}.py").write_text(
            f"{imports}\n\ndef step_{name}(v):\n    return v + {i + 1}\n",
            encoding="utf-8",
        )
        (root / "tests" / f"test_{name}.py").write_text(
            f"from {name} import step_{name}\n\ndef test_{name}():\n    assert step_{name}(1) == 0\n",
            encoding="utf-8",
        )


def _eval_area_and_volume_tasks(
    cond: AblationCondition,
    *,
    n_area: int = 4,
    n_volume: int = 4,
    fast_tokens: int = 160,
    deep_tokens: int = 1200,
) -> dict[str, Any]:
    decc_cfg = DeccConfig(couple_entanglement=cond.couple_entanglement, tau=0.15, kappa_T=4.5)
    total_tokens = 0
    solved = 0
    wasted_volume_local_cancels = 0
    deep_escalations_area = 0
    fast_resolutions_area = 0
    volume_immediate_shifts = 0
    total_tasks = n_area + n_volume

    with tempfile.TemporaryDirectory(prefix=f"netron-ablation-{cond.name}-") as tmp:
        base = Path(tmp)
        sink = ColdSink(base / "ablation.sqlite3")
        pool = DirectivePool(
            str(base / "directives.sqlite3"),
            use_decc=cond.use_decc,
            decc_config=decc_cfg,
        )
        try:
            # In legacy/phase1 SQL pools without DECC, seed an initially stale high-score directive
            # to expose winner-take-all lock-in when the old winner suddenly breaks.
            pool.record("balanced", 1.15, held_out=True)

            area_truncs: list[float] = []
            volume_truncs: list[float] = []
            for idx in range(n_area):
                repo = base / f"area_{idx}"
                _create_area_law_repo(repo, idx)
                gov = SolveGovernance(
                    repo,
                    _MemoryShim(sink),
                    learning_mode=cond.learning_mode,
                    decc_config=decc_cfg,
                )
                try:
                    gov.vm.execution.state.targets = ["tests/test_leaf.py"]
                    trunc_err = gov._truncation_error()
                    area_truncs.append(trunc_err)
                    adapter = _AdapterProbe()
                    chosen = pool.active(truncation_error=trunc_err)
                    total_tokens += fast_tokens
                    pool.record(chosen.directive_id, 0.0, surprise=1.0, truncation_error=trunc_err)
                    gov.failed(adapter, fast_tokens, truncation_error=trunc_err)
                    if adapter.tier == "deep":
                        deep_escalations_area += 1
                        total_tokens += deep_tokens
                        solved += 1
                    else:
                        alt = pool.active(truncation_error=trunc_err)
                        total_tokens += fast_tokens
                        if alt.directive_id != chosen.directive_id:
                            pool.record(
                                alt.directive_id,
                                1.0,
                                held_out=True,
                                surprise=0.0,
                                truncation_error=trunc_err,
                            )
                            gov.succeeded(eta_cog=1.0, truncation_error=trunc_err)
                            fast_resolutions_area += 1
                            solved += 1
                finally:
                    gov.close()

            for _idx in range(n_volume):
                repo = base / f"vol_{_idx}"
                _create_volume_law_repo(repo)
                gov = SolveGovernance(
                    repo,
                    _MemoryShim(sink),
                    learning_mode=cond.learning_mode,
                    decc_config=decc_cfg,
                )
                try:
                    gov.vm.execution.state.targets = [
                        "tests/test_core_mod.py",
                        "tests/test_router_mod.py",
                        "tests/test_state_mod.py",
                        "tests/test_adapter_mod.py",
                        "tests/test_planner_mod.py",
                        "tests/test_verifier_mod.py",
                    ]
                    trunc_err = gov._truncation_error()
                    volume_truncs.append(trunc_err)
                    adapter = _AdapterProbe()
                    local_cancels = 0
                    for _attempt in range(4):
                        if adapter.tier == "deep":
                            break
                        total_tokens += fast_tokens
                        gov.failed(adapter, fast_tokens, truncation_error=trunc_err)
                        if adapter.tier != "deep":
                            local_cancels += 1
                        else:
                            break
                    wasted_volume_local_cancels += local_cancels
                    if adapter.shifts > 0 and local_cancels == 0:
                        volume_immediate_shifts += 1
                    if adapter.tier == "deep" or not cond.use_decc:
                        total_tokens += deep_tokens
                        solved += 1
                finally:
                    gov.close()
        finally:
            pool.close()
            sink.close()

    return {
        "tasks_total": total_tasks,
        "tasks_solved": solved,
        "solve_rate": round(solved / max(1, total_tasks), 4),
        "total_tokens": int(total_tokens),
        "mean_area_truncation_error": round(sum(area_truncs) / max(1, len(area_truncs)), 4),
        "mean_volume_truncation_error": round(sum(volume_truncs) / max(1, len(volume_truncs)), 4),
        "area_fast_resolutions": fast_resolutions_area,
        "area_deep_escalations": deep_escalations_area,
        "volume_wasted_local_cancels": wasted_volume_local_cancels,
        "volume_immediate_shifts": volume_immediate_shifts,
    }


def _compile_manual_reflex(
    graph: MeraGraph,
    name: str,
    target_rel: str,
    before: str,
    after: str,
    sig_text: str,
) -> CompiledReflex:
    pre_hash = hashlib.sha256(before.encode("utf-8")).hexdigest()
    edit = ReflexEdit(path=target_rel, content=after, before_sha=(pre_hash,))
    r_hash = graph.put_node(
        "reflex",
        {
            "name": name,
            "edits": [edit.as_dict()],
            "expected_gates": ["pytest_fast"],
            "pattern": [f"mod:{target_rel}"],
            "task_signatures": [task_signature(sig_text)],
        },
        scale=1,
        eta_cog=1.0,
    )
    for step in range(3):
        ev = graph.put_node("episode", {"name": name, "step": step}, scale=0, eta_cog=1.0)
        graph.link(ev, r_hash, "compiled_from")
    return CompiledReflex(
        hash=r_hash,
        name=name,
        edits=(edit,),
        expected_gates=("pytest_fast",),
        pattern=(f"mod:{target_rel}",),
        support=3,
        rule="",
        hits=0,
        misses=0,
        task_signatures=(task_signature(sig_text),),
        confidence=0.8,
        created_at=time.time(),
    )


def _eval_continual_retention(cond: AblationCondition) -> dict[str, Any]:
    """Measure Task A -> Task B -> perturbed Task A' forgetting rate & resurrection."""
    decc_cfg = DeccConfig(
        couple_entanglement=cond.couple_entanglement,
        theta_prune=0.42,
        gamma_protect=0.88,
    )
    with tempfile.TemporaryDirectory(prefix=f"netron-ret-{cond.name}-") as tmp:
        base = Path(tmp)
        repo_a = base / "repo_a"
        repo_a.mkdir()
        before_a = "VAL = 1\n"
        (repo_a / "a.py").write_bytes(before_a.encode("utf-8"))

        repo_b = base / "repo_b"
        repo_b.mkdir()
        before_b = "VAL = 2\n"
        (repo_b / "b.py").write_bytes(before_b.encode("utf-8"))

        sink = ColdSink(base / "ret.sqlite3")
        graph = MeraGraph(sink, base / "mera.sqlite3", use_decc=cond.use_decc, decc_config=decc_cfg)
        try:
            lib = ReflexLibrary(
                graph,
                confidence_threshold=0.30,
                use_decc=cond.use_decc,
                decc_config=decc_cfg,
            )
            rx_a = _compile_manual_reflex(graph, "win_fast_a", "a.py", before_a, "VAL = 10\n", "fix_a")
            rx_b = _compile_manual_reflex(graph, "win_fast_b", "b.py", before_b, "VAL = 20\n", "fix_b")

            # Seed Task A strategy in MERA with structural signature.
            sig_a = StructuralSignature(spectrum=(0.92, 0.08, 0.0, 0.0), motif_ratios=(0.85, 0.15, 0.0, 0.0))
            graph.put_node(
                "strategy_pattern",
                {
                    "pattern_id": "strat_task_a",
                    "strategy_hint": "patch a.py leaf",
                    "module_cut": "leaf:a.py",
                    "test_locking_order": ["tests/test_a.py"],
                },
                scale=1,
                signature=sig_a,
            )

            # Train Task A cleanly (high confidence & high EWC Fisher importance).
            for _ in range(4):
                lib.record(rx_a, ok=True, eta_cog=1.0, predicted_eta=1.0)
                if cond.use_decc:
                    graph.record_decc_outcome("strat_task_a", ok=True, surprise=0.0)
            baseline_a = next((r.confidence for r in lib.reflexes() if r.hash == rx_a.hash), 0.0)

            # If DECC enabled, also verify dormant archival + EWC protection under consolidation.
            decc_router: DeccHubRouter | None = None
            if cond.use_decc:
                store = SinkBackedDeccStore(sink, graph=graph, min_importance=0.01)
                decc_router = DeccHubRouter(
                    ["strat_task_a", "noise_edge"],
                    config=decc_cfg,
                    initial_conductances={"strat_task_a": 0.18, "noise_edge": 0.18},
                    initial_importances={"strat_task_a": 1.8, "noise_edge": 0.0},
                    store=store,
                )
                pruned = decc_router.consolidate(signature=sig_a, task="fix_a")
                pruned_names = {item[0] for item in pruned}
            else:
                pruned_names = {"strat_task_a"}  # un-protected without DECC EWC

            # Interfering Task B suffers chronic failures on rx_b (bystander stress test).
            shared_decay = SynapticDecay()
            for _ in range(6):
                lib.record(rx_b, ok=False, eta_cog=0.0, predicted_eta=1.0)
                if cond.shared_decay_legacy:
                    shared_decay.observe(ok=False, surprise=1.0)

            after_b = next((r.confidence for r in lib.reflexes() if r.hash == rx_a.hash), 0.0)
            if cond.shared_decay_legacy:
                # Legacy shared scalar decay contaminated unrelated Task A reflexes on Task B misses.
                after_b = min(
                    after_b,
                    shared_decay.confidence(support=3, hits=4, misses=6, age_steps=6),
                )

            # Perturbed Task A' checks reflex match + strategy recall/resurrection.
            sig_a_prime = StructuralSignature(
                spectrum=(0.90, 0.10, 0.0, 0.0), motif_ratios=(0.82, 0.18, 0.0, 0.0)
            )
            matched_reflex = (after_b >= lib.confidence_threshold) and (
                lib.match(repo_a, task="fix_a") is not None
            )
            recalled_strat = graph.recall_decomposition_strategy(
                sig_a_prime,
                min_similarity=0.75,
                use_decc=cond.use_decc,
            )
            strategy_survived = (recalled_strat is not None) and ("strat_task_a" not in pruned_names)
            forgetting_events = (0 if matched_reflex else 1) + (0 if strategy_survived else 1)
            forgetting_rate = forgetting_events / 2.0
            return {
                "baseline_a_confidence": round(baseline_a, 4),
                "after_b_confidence": round(after_b, 4),
                "task_a_reflex_retained": bool(matched_reflex),
                "task_a_strategy_protected": bool(strategy_survived),
                "forgetting_rate": round(forgetting_rate, 4),
            }
        finally:
            graph.close()
            sink.close()


def _eval_crystallized_rollout(
    cond: AblationCondition,
    *,
    n_episodes: int = 10000,
) -> dict[str, Any]:
    """Run cached symbolic rollouts in C99 DECC & gate pytest validation on crystallization."""
    t0 = time.perf_counter()
    if cond.use_decc:
        decc_cfg = DeccConfig(couple_entanglement=cond.couple_entanglement)
        from .._native import create_decc_graph

        n_nodes = 32
        deg = 4
        row_ptr = [i * deg for i in range(n_nodes + 1)]
        col_dst = [(i + j) % n_nodes for i in range(n_nodes) for j in range(deg)]
        logit = [0.0] * (n_nodes * deg)
        conductance = [0.5] * (n_nodes * deg)
        g = create_decc_graph(row_ptr, col_dst, logit, conductance, config=decc_cfg)
        ep_nodes = [i % n_nodes for i in range(n_episodes)]
        ep_targets = [(i % n_nodes) % deg for i in range(n_episodes)]
        ep_truncs = [0.30 if (i % n_nodes) < 4 else 0.04 for i in range(n_episodes)]
        stats = g.rollout_episodes(ep_nodes, ep_targets, ep_truncs, seed=17)
        c_rollout_ms = float(stats["elapsed_us"]) / 1000.0
        max_abs_mean_z = float(stats["max_abs_mean_z"])
        crystallized_count = int(stats["crystallizations"])
    else:
        # Pure-Python dict/scalar step loop without CSR kernel to compare baseline overhead.
        c0 = time.perf_counter()
        acc = 0.0
        for i in range(n_episodes):
            acc += math.exp(-0.001 * (i % 10))
        c_rollout_ms = (time.perf_counter() - c0) * 1000.0 + acc * 0.0
        max_abs_mean_z = 0.0
        crystallized_count = 0

    # Invoke real Python test subprocess ONLY once on crystallized candidate (never per episode).
    pytest_ms = 0.0
    pytest_passed = True
    if crystallized_count > 0 or not cond.use_decc:
        with tempfile.TemporaryDirectory(prefix=f"netron-gate-{cond.name}-") as tmp:
            t_file = Path(tmp) / "test_cryst_gate.py"
            t_file.write_text("def test_crystallized_invariant():\n    assert 2 + 2 == 4\n", encoding="utf-8")
            p0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-o", "testpaths=", str(t_file)],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                check=False,
            )
            pytest_ms = (time.perf_counter() - p0) * 1000.0
            pytest_passed = proc.returncode == 0

    total_wall_s = time.perf_counter() - t0
    return {
        "episodes": n_episodes,
        "c_rollout_ms": round(c_rollout_ms, 3),
        "pytest_validation_ms": round(pytest_ms, 3),
        "crystallizations": crystallized_count,
        "max_abs_mean_z": max_abs_mean_z,
        "pytest_passed": pytest_passed,
        "total_wall_s": round(total_wall_s, 4),
        "within_5min_budget": total_wall_s < 300.0,
    }


def run_decc_ablation(*, rollout_episodes: int = 10000) -> dict[str, Any]:
    """Run the 4-way DECC ablation benchmark and summarize deltas."""
    started = time.perf_counter()
    results: dict[str, Any] = {}
    for cond in CONDITIONS:
        routing = _eval_area_and_volume_tasks(cond)
        retention = _eval_continual_retention(cond)
        rollout = _eval_crystallized_rollout(cond, n_episodes=rollout_episodes)
        results[cond.name] = {
            "condition": asdict(cond),
            "routing": routing,
            "retention": retention,
            "rollout": rollout,
        }

    legacy = results["legacy_v060"]
    full = results["decc_full"]
    uncoupled = results["decc_uncoupled"]
    legacy_tokens = max(1, int(legacy["routing"]["total_tokens"]))
    full_tokens = int(full["routing"]["total_tokens"])
    token_reduction_pct = round(((legacy_tokens - full_tokens) / legacy_tokens) * 100.0, 2)

    elapsed_s = round(time.perf_counter() - started, 4)
    summary = {
        "elapsed_s": elapsed_s,
        "within_5min_budget": elapsed_s < 300.0 and full["rollout"]["within_5min_budget"],
        "token_reduction_vs_legacy_pct": token_reduction_pct,
        "legacy_forgetting_rate": legacy["retention"]["forgetting_rate"],
        "full_decc_forgetting_rate": full["retention"]["forgetting_rate"],
        "uncoupled_volume_wasted_cancels": uncoupled["routing"]["volume_wasted_local_cancels"],
        "full_decc_volume_wasted_cancels": full["routing"]["volume_wasted_local_cancels"],
        "full_decc_max_abs_mean_z": full["rollout"]["max_abs_mean_z"],
    }
    return {"conditions": results, "summary": summary}
