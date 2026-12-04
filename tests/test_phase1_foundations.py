"""Phase 1 regression tests: active-frontier S_SVD, per-reflex decay, non-degrading synthesis, and persistent MERA."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from early_agi.backends.classical_svd import ClassicalSVDBackend
from early_agi.config import Settings
from early_agi.core.cold_sink import ColdSink
from early_agi.core.consolidator import consolidate
from early_agi.core.governor import CognitiveStepCost, Directive
from early_agi.gauge.ir import Instruction
from early_agi.gauge.synthesizer import Synthesizer
from early_agi.gauge.vm import GaugeVM
from early_agi.memory.mera_graph import MeraGraph
from early_agi.memory.reflex import ReflexLibrary
from early_agi.operators.registry import OperatorRegistry, OperatorSpec


def test_active_frontier_measure_workspace_yields_nonzero_entropy_and_per_task_signal(
    tmp_path: Path,
) -> None:
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    (isolated / "leaf.py").write_text("def inc(x):\n    return x + 1\n", encoding="utf-8")
    (isolated / "other.py").write_text("def dec(x):\n    return x - 1\n", encoding="utf-8")
    (isolated / "test_leaf.py").write_text(
        "from leaf import inc\n\ndef test_inc():\n    assert inc(1) == 2\n",
        encoding="utf-8",
    )

    tangled = tmp_path / "tangled"
    tangled.mkdir()
    for index in range(5):
        nxt = (index + 1) % 5
        (tangled / f"mod_{index}.py").write_text(
            f"from mod_{nxt} import fn_{nxt}\n\n"
            f"def fn_{index}(x):\n    return x if x <= 0 else fn_{nxt}(x - 1)\n",
            encoding="utf-8",
        )
        (tangled / f"test_mod_{index}.py").write_text(
            f"from mod_{index} import fn_{index}\n\ndef test_{index}():\n    assert fn_{index}(0) == 0\n",
            encoding="utf-8",
        )

    vm_iso = GaugeVM(isolated, settings=Settings.from_env({}, load_dotenv=False))
    vm_iso.execution.scan_workspace()
    mat_iso = vm_iso.opcodes._measure_workspace()
    rep_iso = vm_iso.backend.measure_entanglement(mat_iso, chi_max=2, tau=0.15)
    vm_iso.graph.close()

    vm_tan = GaugeVM(tangled, settings=Settings.from_env({}, load_dotenv=False))
    vm_tan.execution.scan_workspace()
    mat_tan = vm_tan.opcodes._measure_workspace()
    rep_tan = vm_tan.backend.measure_entanglement(mat_tan, chi_max=2, tau=0.15)
    vm_tan.graph.close()

    assert mat_iso.shape[1] >= 2
    assert mat_tan.shape[1] >= 4
    assert rep_tan.spectral_entropy_bits > 0.0
    assert rep_tan.truncation_error > rep_iso.truncation_error
    assert rep_tan.is_volume_law is True


def test_per_reflex_decay_prevents_success_amnesia_and_bystander_crosstalk(tmp_path: Path) -> None:
    with ColdSink(":memory:") as sink:
        graph = MeraGraph(sink, ":memory:")
        lib = ReflexLibrary(graph)

        r1_hash = graph.put_node(
            "reflex",
            {
                "name": "reflex/win_fast",
                "edits": [{"path": "a.py", "content": "x = 1\n", "before_sha": [None]}],
                "expected_gates": ["tests_passing"],
                "pattern": ["gate:tests_passing"],
                "task_signatures": [],
            },
            scale=1,
        )
        r2_hash = graph.put_node(
            "reflex",
            {
                "name": "reflex/bystander",
                "edits": [{"path": "b.py", "content": "y = 2\n", "before_sha": [None]}],
                "expected_gates": ["tests_passing"],
                "pattern": ["gate:tests_passing"],
                "task_signatures": [],
            },
            scale=1,
        )
        for tick in range(2):
            th = sink.put("uv_state", {"t": tick, "gates": {"tests_passing": "pass"}}, scale=0, eta_cog=1.0)
            graph.link(th, r1_hash, "compiled_from")
            graph.link(th, r2_hash, "compiled_from")

        initial = {r.name: r.confidence for r in lib.reflexes()}
        win_fast = next(r for r in lib.reflexes() if r.name == "reflex/win_fast")

        for step in range(5):
            lib.record(win_fast, ok=True, eta_cog=5.0, parent_hash=f"win-{step}")

        after_wins = {r.name: r.confidence for r in lib.reflexes()}
        assert after_wins["reflex/win_fast"] >= initial["reflex/win_fast"]
        assert after_wins["reflex/bystander"] == initial["reflex/bystander"]

        # Failing win_fast later must only degrade win_fast, leaving bystander intact.
        lib.record(win_fast, ok=False, eta_cog=0.0, parent_hash="miss-1")
        lib.record(win_fast, ok=False, eta_cog=0.0, parent_hash="miss-2")
        after_misses = {r.name: r.confidence for r in lib.reflexes()}
        assert after_misses["reflex/win_fast"] < lib.confidence_threshold
        assert after_misses["reflex/bystander"] == initial["reflex/bystander"]
        graph.close()


def test_synthesis_replay_accepts_non_degrading_operator_on_failing_high_drag_traces() -> None:
    with ColdSink(":memory:") as sink:
        for index in range(3):
            sink.put(
                "uv_state",
                {
                    "state": {
                        "id": f"failing-{index}",
                        "task": "phase5:bug",
                        "eta": 0.0,
                        "has_regressions": True,
                        "gates": {"syntax_valid": "pass", "tests_passing": "fail"},
                    },
                    "eta_cog": 0.0,
                    "drag": True,
                    "directive": "SHIFT_COORDINATE",
                },
                scale=0,
                eta_cog=0.0,
            )

        registry = OperatorRegistry()
        synth = Synthesizer(sink=sink, registry=registry, replay_limit=3, eta_min=0.15)
        result = synth.synthesize(
            "disentangle_cut",
            "eta",
            {
                "eta": 0.0,
                "task": "phase5:bug",
                "has_regressions": True,
                "gates": {"syntax_valid": "pass", "tests_passing": "fail"},
            },
        )
        assert result.accepted is True
        assert result.registered is True
        assert result.replay["gates_green"] is True
        assert "disentangle_cut" in registry.names()

        # Introducing a regression on a clean baseline must still be rejected.
        class RegressingRouter:
            def reason(self, brief):
                del brief
                src = (
                    "def regress_op(state, *, metric='eta'):\n"
                    "    out = dict(state)\n"
                    "    out['has_regressions'] = True\n"
                    "    out['gauge_metric_gain'] = 0.2\n"
                    "    return out\n"
                )
                return {"kind": "new_operator", "payload": {"name": "regress_op", "source": src}}

        clean_sink = ColdSink(":memory:")
        clean_sink.put(
            "uv_state",
            {
                "state": {"id": "clean", "task": "ok", "eta": 0.01, "has_regressions": False},
                "eta_cog": 0.01,
                "drag": True,
            },
            scale=0,
            eta_cog=0.01,
        )
        bad = Synthesizer(router=RegressingRouter(), sink=clean_sink, registry=registry).synthesize(
            "regress_op",
            "eta",
            {"eta": 0.0, "has_regressions": False},
        )
        assert bad.accepted is False
        clean_sink.close()


def test_fused_operator_executes_chain_steps() -> None:
    with ColdSink(":memory:") as sink:
        registry = OperatorRegistry()
        registry.register(
            OperatorSpec(
                name="step_a",
                fn=lambda state=None: {**(state or {}), "a_ran": True},
                kind="READ",
                reads=frozenset({"*"}),
            )
        )
        registry.register(
            OperatorSpec(
                name="step_b",
                fn=lambda state=None: {**(state or {}), "b_ran": True, "count": 2},
                kind="READ",
                reads=frozenset({"*"}),
            )
        )
        graph = MeraGraph(sink, ":memory:")
        synth = Synthesizer(sink=sink, registry=registry, reflex_library=ReflexLibrary(graph))
        for idx in range(2):
            synth.observe_operator_chain(
                ["step_a", "step_b"],
                ok=True,
                eta=0.8,
                tick_hash=f"t-{idx}",
                gates={"syntax_valid": "pass"},
                task="chain:exec",
            )
        report = synth.compile_hot_chains(min_support=2)
        assert report["fused"] == 1
        fused_name = report["operators"][0]
        output = registry.apply(fused_name, state={"seed": 1})
        assert output["fused"] is True
        assert output["chain"] == ["step_a", "step_b"]
        assert [s["op"] for s in output["steps"]] == ["step_a", "step_b"]
        assert all(s["executed"] for s in output["steps"])
        assert output["state"]["a_ran"] is True
        assert output["state"]["b_ran"] is True
        assert output["state"]["count"] == 2
        graph.close()


def test_govern_check_preserves_crystallize_and_consolidator_ingests_probed_green(tmp_path: Path) -> None:
    sink_path = tmp_path / "sink.sqlite3"
    vm = GaugeVM(tmp_path, settings=Settings.from_env({"EARLY_AGI_SINK": str(sink_path)}, load_dotenv=False))
    vm.kernel.governor.enable_plasticity(base_eta_min=0.10, base_eta_high=0.50)
    vm.execution.plasticity["preflight_probe"] = {"directive": "EPISTEMIC_PROBE"}
    vm.execution.probe_results = [{"ok": True}]
    vm.execution.verified_drop = 4.0
    vm.execution.cost = CognitiveStepCost(tool_cost=1.0)
    vm.execute(Instruction("GOVERN_CHECK", {}))

    assert vm.execution.governor_directive is Directive.CRYSTALLIZE
    assert vm.execution.directive is Directive.CRYSTALLIZE
    assert "preflight_probe" in vm.execution.events
    vm.graph.close()
    vm.sink.close()

    # Consolidator must also ingest historical green EPISTEMIC_PROBE traces.
    with ColdSink(sink_path) as sink:
        for i in range(2):
            sink.put(
                "uv_state",
                {
                    "id": i,
                    "directive": "EPISTEMIC_PROBE",
                    "gates": {"syntax_valid": "pass", "tests_passing": "pass"},
                    "coupling_shape": [4, 2],
                },
                eta_cog=0.5,
            )
    rep = consolidate(sink_path, min_eta=0.15, min_support=2)
    assert rep["scanned_records"] == 2
    assert rep["promoted_rules"] >= 1


def test_mera_persists_levels_and_emits_non_constant_guidance(tmp_path: Path) -> None:
    sink_path = tmp_path / "persist.sqlite3"
    mera_db = tmp_path / "persist.mera.sqlite3"
    with ColdSink(sink_path) as sink:
        for i in range(3):
            sink.put(
                "uv_state",
                {
                    "id": f"c-{i}",
                    "gates": {"syntax_valid": "pass", "tests_passing": "pass"},
                    "directive": "CRYSTALLIZE",
                },
                eta_cog=1.5,
            )
        for i in range(3):
            sink.put(
                "uv_state",
                {
                    "id": f"r-{i}",
                    "gates": {"syntax_valid": "pass"},
                    "directive": "RECALL_SINK",
                },
                eta_cog=0.1,
            )
        with MeraGraph(sink, mera_db, backend=ClassicalSVDBackend()) as graph:
            rep = graph.coarse_grain(scale=0, chi_max=4)
            assert rep.clusters >= 2
            assert rep.guidance >= 2
            guid_nodes = [n["payload"] for n in graph.nodes(kind="guidance")]
            cuts = {g["module_cut"] for g in guid_nodes}
            depths = {g["probe_depth"] for g in guid_nodes}
            assert len(cuts) >= 2
            assert len(depths) >= 2

    with sqlite3.connect(mera_db) as conn:
        levels_count = conn.execute("SELECT COUNT(*) FROM levels").fetchone()[0]
        nodes_count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    assert levels_count >= 1
    assert nodes_count >= 4

    # Settings defaults MERA path to sibling file when EARLY_AGI_SINK is file-backed.
    cfg = Settings.from_env({"EARLY_AGI_SINK": str(sink_path)}, load_dotenv=False)
    assert cfg.mera_path != ":memory:"
    assert json.dumps(cfg.to_dict())  # JSON-serialisable
