"""Gauge escrow, commit gate, and on_fail recovery semantics.

Covers the three minimal grammar extensions: ``escrow(...)`` on race,
``commit_iff <expr>``, and ``on_fail { uncall; }`` — plus the checker's
hard safety invariants (spawn-depth cap, token floor, share bounds) and the
trust-boundary commit rules (PROVED commits; REFUTED/UNKNOWN route to on_fail).
"""

from types import SimpleNamespace

import pytest

from early_agi.backends.bounded_chi import BoundedChiBackend
from early_agi.bench.fixtures import builtin_fixtures
from early_agi.bench.gates import write_workspace
from early_agi.config import Settings
from early_agi.core.branch_race import RaceConfig, RaceFixtureSpec
from early_agi.core.cold_sink import ColdSink
from early_agi.gauge import ast as g
from early_agi.gauge.checker import MAX_SPAWN_DEPTH, check_program
from early_agi.gauge.compiler import compile_program
from early_agi.gauge.instruction_parts.commit import _CommitOps
from early_agi.gauge.instruction_parts.race import _RaceOps
from early_agi.gauge.ir import Instruction
from early_agi.gauge.parser import parse_program
from early_agi.gauge.span import GaugeSyntaxError
from early_agi.gauge.vm import GaugeVM
from early_agi.operators.registry import build_default_registry
from early_agi.verify import Certificate, Obligation, TrustBoundaryError, Verdict

SOURCE = """
scale L0 -> L2

manifold fix : PatchSpace {
}

gate syntax_valid(): true

extern op branch_a() deforms(none) commutes(none) after()
extern op branch_b() deforms(none) commutes(none) after()
extern op verify_disjoint_footprints() deforms(none) commutes(none) after()

govern eta_min = 0.15, chi_max = 4 {
    on frustration {
        race [branch_a, branch_b] under [syntax_valid, verify_disjoint_footprints] escrow(share=0.4, eta_floor=eta_high, max_depth=2, min_tokens=2000) -> winner
        commit_iff winner.cert
    }
    on_fail {
        uncall;
    }
    evolve fix under [syntax_valid]
    collapse(fix) -> sink
}
"""


def _statements(program: g.Program) -> list[g.Statement]:
    out: list[g.Statement] = []
    for decl in program.declarations:
        if isinstance(decl, g.GovernDecl):
            out.extend(_walk(decl.body))
    return out


def _walk(stmts):
    for stmt in stmts:
        yield stmt
        if isinstance(stmt, g.TrapHandler):
            yield from _walk(stmt.body)


# -- parser ------------------------------------------------------------------


def test_escrowed_race_parses_with_all_clauses():
    stmts = _statements(parse_program(SOURCE))
    race = next(s for s in stmts if isinstance(s, g.RaceStmt))
    assert set(race.escrow) == {"share", "eta_floor", "max_depth", "min_tokens"}
    commit = next(s for s in stmts if isinstance(s, g.CommitStmt))
    assert isinstance(commit.cert, g.MemberExpr)
    fail = next(s for s in stmts if isinstance(s, g.FailHandler))
    assert len(fail.body) == 1
    assert isinstance(fail.body[0], g.UncallStmt)
    assert fail.body[0].transform is None  # bare uncall = scope unwind


def test_optional_semicolon_terminators_parse():
    source = SOURCE.replace("uncall;", "uncall").replace("commit_iff winner.cert", "commit_iff winner.cert;")
    assert check_program(parse_program(source)).ok


def test_escrow_rejects_positional_arguments():
    source = SOURCE.replace("escrow(share=0.4,", "escrow(0.4, share=0.4,")
    with pytest.raises(GaugeSyntaxError):
        parse_program(source)


# -- checker invariants ------------------------------------------------------


def test_escrowed_race_checks_clean():
    assert check_program(parse_program(SOURCE)).ok


@pytest.mark.parametrize(
    ("old", "new", "fragment"),
    [
        ("max_depth=2", f"max_depth={MAX_SPAWN_DEPTH + 1}", "hard spawn-depth cap"),
        ("share=0.4", "share=0", "share must be a number in (0, 1]"),
        ("share=0.4", "share=1.5", "share must be a number in (0, 1]"),
        ("min_tokens=2000", "min_tokens=-5", "positive integer"),
        ("min_tokens=2000", "min_tokens=0", "positive integer"),
        ("max_depth=2, ", "", "requires explicit max_depth"),
        ("min_tokens=2000", "min_tokens=zero", "positive integer"),
        (", min_tokens=2000", "", "requires explicit min_tokens"),
        ("max_depth=2", "max_depth=zero", "positive integer"),
        ("min_tokens=2000", "budget=2000", "unknown escrow option"),
    ],
)
def test_checker_rejects_unsafe_escrow(old, new, fragment):
    source = SOURCE.replace(old, new, 1)
    report = check_program(parse_program(source))
    assert not report.ok
    assert any(fragment in issue.message for issue in report.issues)


def test_escrowed_race_requires_verification_op():
    source = SOURCE.replace("under [syntax_valid, verify_disjoint_footprints]", "under [syntax_valid]")
    report = check_program(parse_program(source))
    assert not report.ok
    assert any("verification extern op" in issue.message for issue in report.issues)


def test_commit_iff_must_reference_race_winner():
    source = SOURCE.replace("commit_iff winner.cert", "commit_iff loser.cert")
    report = check_program(parse_program(source))
    assert not report.ok
    assert any("race winner variable" in issue.message for issue in report.issues)


def test_on_fail_body_is_uncall_only():
    source = SOURCE.replace("uncall;", "evolve fix under [syntax_valid];")
    report = check_program(parse_program(source))
    assert not report.ok
    assert any("only uncall statements" in issue.message for issue in report.issues)


def test_on_fail_body_must_be_non_empty():
    source = SOURCE.replace("on_fail {\n        uncall;\n    }", "on_fail {\n    }")
    report = check_program(parse_program(source))
    assert not report.ok
    assert any("at least one uncall" in issue.message for issue in report.issues)


def test_bare_uncall_outside_on_fail_rejected():
    source = SOURCE.replace("evolve fix under [syntax_valid]", "uncall;\nevolve fix under [syntax_valid]")
    report = check_program(parse_program(source))
    assert not report.ok
    assert any("only allowed inside an on_fail body" in issue.message for issue in report.issues)


# -- compiler lowering -------------------------------------------------------


def test_escrow_and_commit_lower_with_fail_body_attached():
    ir = compile_program(SOURCE)
    ops = [child for instruction in ir.instructions() for child in instruction.body]
    race = next(i for i in ops if i.op == "RACE_BRANCHES")
    assert set(race.args["escrow"]) == {"share", "eta_floor", "max_depth", "min_tokens"}
    fail_body = race.args["fail_body"]
    assert len(fail_body) == 1
    assert fail_body[0].op == "UNCALL_TRANSFORM"
    assert fail_body[0].args["transform"] is None
    commit = next(i for i in ops if i.op == "COMMIT_GATE")
    assert isinstance(commit.args["cert"], g.MemberExpr)
    assert len(commit.args["fail_body"]) == 1


def test_public_escrow_example_checks_and_compiles():
    from pathlib import Path

    source = Path("examples/netron_escrow_race.gauge").read_text(encoding="utf-8")
    assert check_program(parse_program(source)).ok
    assert "COMMIT_GATE" in str(compile_program(source).as_dict())


# -- runtime: escrow guard refusal -------------------------------------------


def _race_runner(*, budget: int, spawn_depth: int = 0):
    runner = _RaceOps()
    execution = SimpleNamespace(
        plasticity={},
        spawn_depth=spawn_depth,
        gate_defs={"syntax_valid": object()},
        variables={},
        cost=SimpleNamespace(discarded_tokens=0, pruned_branches=0),
        run_index=1,
        traps=[],
        child_sandboxes=[],
        evaluation_context=lambda: None,
    )
    sink = SimpleNamespace(db_path=":memory:", put=lambda *a, **k: "sink-digest")
    runner.vm = SimpleNamespace(
        traps_runner=SimpleNamespace(is_due=lambda event: True),
        kernel=SimpleNamespace(governor=SimpleNamespace(recall_streak=1), last_hash="parent"),
        sink=sink,
        result=SimpleNamespace(plasticity={}, races=[]),
        trace=[],
        decc_schedule=None,
        race_config=SimpleNamespace(max_tokens_per_branch=budget),
    )
    runner.execution = execution
    return runner, execution


def test_escrow_refuses_when_token_floor_exceeds_budget():
    runner, execution = _race_runner(budget=100)
    escrow = {
        "share": g.LiteralExpr(0.4, _SPAN()),
        "min_tokens": g.LiteralExpr(5000, _SPAN()),
        "max_depth": g.LiteralExpr(2, _SPAN()),
    }
    args = {
        "branches": ("a", "b"),
        "gates": ("syntax_valid",),
        "winner": "winner",
        "escrow": escrow,
        "fail_body": (),
    }
    detail = runner._op_race_branches(args, Instruction("RACE_BRANCHES"))
    assert detail["fail"] is True
    assert "token floor" in detail["reason"]
    assert detail["sink_digest"] == "sink-digest"
    assert "race_escrow" not in execution.plasticity  # nothing was ever reserved


def test_escrow_refuses_at_hard_spawn_depth_cap():
    runner, _ = _race_runner(budget=4096, spawn_depth=MAX_SPAWN_DEPTH)
    escrow = {
        "share": g.LiteralExpr(0.4, _SPAN()),
        "min_tokens": g.LiteralExpr(10, _SPAN()),
        "max_depth": g.LiteralExpr(MAX_SPAWN_DEPTH, _SPAN()),
    }
    args = {
        "branches": ("a", "b"),
        "gates": ("syntax_valid",),
        "winner": "winner",
        "escrow": escrow,
        "fail_body": (),
    }
    detail = runner._op_race_branches(args, Instruction("RACE_BRANCHES"))
    assert detail["fail"] is True
    assert "spawn depth" in detail["reason"]


def _SPAN():
    from early_agi.gauge.span import Span

    return Span()


def _cert_expr():
    """``winner.cert`` as an AST node, for direct opcode invocation."""
    return g.MemberExpr(g.IdentExpr("winner", _SPAN()), "cert", _SPAN())


# -- runtime: commit gate -----------------------------------------------------


def _proof(status: Verdict = Verdict.PROVED) -> Certificate:
    return Certificate(
        status=status,
        obligations=(
            Obligation(
                kind="div_by_zero",
                status=status,
                subject="race:winner",
                detail="fixture certificate",
                validator="V0",
            ),
        ),
    )


def _commit_runner(cert=None, *, escrow_state=None):
    runner = _CommitOps()
    winner_record = {"hash": "h1", "run_id": "r1"}
    if cert is not None:
        winner_record["cert"] = cert
    execution = SimpleNamespace(
        race_winners={"winner": winner_record},
        plasticity={"race_escrow": escrow_state} if escrow_state else {},
        run_index=1,
        traps=[],
    )
    runner.vm = SimpleNamespace(
        execution=execution,
        result=SimpleNamespace(plasticity={}),
        sink=SimpleNamespace(db_path=":memory:", put=lambda *a, **k: "sink-digest"),
        kernel=SimpleNamespace(last_hash="parent"),
        trace=[],
        decc_schedule=None,
        execute=lambda child: None,
    )
    runner.execution = execution
    return runner, execution


def test_commit_gate_commits_proved_certificate():
    runner, _ = _commit_runner(cert=_proof().as_dict())
    detail = runner._op_commit_gate({"cert": _cert_expr()}, Instruction("COMMIT_GATE"))
    assert detail["committed"] is True
    assert detail["winner_hash"] == "h1"
    assert runner.vm.result.plasticity["commit_gate"]["committed"] is True


def test_commit_gate_refutes_to_cegis_feedback():
    runner, execution = _commit_runner(cert=_proof(Verdict.REFUTED).as_dict() | {"counterexample": "x=1"})
    with pytest.raises(TrustBoundaryError):
        runner._op_commit_gate({"cert": _cert_expr()}, Instruction("COMMIT_GATE"))
    detail = execution.plasticity["fail_path"]
    assert detail["fail"] is True
    assert detail["cegis_feedback"]["kind"] == "cegis_feedback"
    assert detail["cegis_feedback"]["counterexample"] == "x=1"
    assert "commit_gate" not in runner.vm.result.plasticity


def test_commit_gate_refuses_unknown_certificate():
    runner, execution = _commit_runner(cert=None, escrow_state={"reserved": 100, "spent": 40})
    with pytest.raises(TrustBoundaryError):
        runner._op_commit_gate({"cert": _cert_expr()}, Instruction("COMMIT_GATE"))
    detail = execution.plasticity["fail_path"]
    assert detail["fail"] is True
    assert detail["status"] == "UNKNOWN"
    assert detail["escrow_reclaimed"] == 60  # unspent share returns to the budget
    assert execution.plasticity["race_escrow"]["status"] == "reclaimed"


def test_commit_gate_refuses_missing_winner():
    runner, _ = _commit_runner(cert=None)
    runner.execution.race_winners = {}
    with pytest.raises(TrustBoundaryError):
        runner._op_commit_gate({"cert": _cert_expr()}, Instruction("COMMIT_GATE"))


# -- runtime: full VM escrowed race -------------------------------------------


def test_vm_runs_escrowed_race_and_commit_gate_refuses_without_cert(tmp_path):
    fixture = builtin_fixtures()[0]
    root = tmp_path / "workspace"
    write_workspace(fixture, root)
    settings = Settings.from_env(
        {
            "EARLY_AGI_BACKEND": "bounded_chi",
            "EARLY_AGI_TIMEOUT": "30",
            "EARLY_AGI_SINK": ":memory:",
            "EARLY_AGI_MERA": ":memory:",
            "EARLY_AGI_DIRECTIVE_DB": ":memory:",
        },
        load_dotenv=False,
    )
    config = RaceConfig(
        fixture=RaceFixtureSpec.from_fixture(fixture),
        branches=("branch_a", "branch_b"),
        executor="thread",
        mera_path=":memory:",
    )
    with ColdSink(":memory:") as sink:
        vm = GaugeVM(
            root,
            settings=settings,
            sink=sink,
            backend=BoundedChiBackend(),
            registry=build_default_registry(root),
            race_config=config,
        )
        vm.traps_runner.is_due = lambda event: True
        vm.kernel.governor.recall_streak = 1
        result = vm.run(SOURCE, name="escrow.gauge")
        assert not result.ok
        assert any("TrustBoundaryError" in violation for violation in result.violations)
        assert sink.leases(status="COMMITTED") == []
        race = result.plasticity["branch_race"]
        assert race["ok"]
        assert race["verification_ops"] == ["verify_disjoint_footprints"]
        escrow = result.plasticity["race_escrow"]
        assert escrow["reserved"] == int(0.4 * config.max_tokens_per_branch * 2)
        # The race spent its escrow; the refused commit gate then reclaimed the
        # unspent remainder (spent tokens stay spent — no rollback).
        assert escrow["spent"] > 0
        assert escrow["status"] == "reclaimed"
        assert result.plasticity["fail_path"]["escrow_reclaimed"] == escrow["reserved"] - escrow["spent"]
        # Cross-partition disjointness is unproved offline: obligation recorded
        # and the race downgraded to the serialized fallback (pillar 2).
        assert escrow["disjointness"] == {
            "verification_ops": ["verify_disjoint_footprints"],
            "status": "UNKNOWN",
            "proved": False,
            "fallback": "serialized",
        }
        assert result.plasticity["fail_path"]["status"] == "UNKNOWN"
        assert result.plasticity["fail_path"]["sink_digest"]


# -- runtime defense-in-depth: bounds are re-validated at the opcode --------


def _runtime_escrow(**overrides):
    escrow = {
        "share": g.LiteralExpr(0.5, _SPAN()),
        "max_depth": g.LiteralExpr(2, _SPAN()),
        "min_tokens": g.LiteralExpr(10, _SPAN()),
    }
    for key, value in overrides.items():
        escrow[key] = (
            value if not isinstance(value, (int, float, str, bool)) else g.LiteralExpr(value, _SPAN())
        )
    return escrow


@pytest.mark.parametrize(
    ("field", "value", "fragment"),
    [
        ("share", 0, "share must be a number in (0, 1]"),
        ("share", -0.2, "share must be a number in (0, 1]"),
        ("share", 1.5, "share must be a number in (0, 1]"),
        ("share", float("nan"), "share must be a number in (0, 1]"),
        ("share", float("inf"), "share must be a number in (0, 1]"),
        ("share", "0.4", "share must be a number in (0, 1]"),
        ("share", True, "share must be a number in (0, 1]"),
        ("max_depth", 3, "hard spawn-depth cap"),
        ("max_depth", 2.5, "positive integer"),
        ("max_depth", 0, "positive integer"),
        ("max_depth", True, "positive integer"),
        ("max_depth", "2", "positive integer"),
        ("min_tokens", 0, "positive integer"),
        ("min_tokens", -1, "positive integer"),
        ("min_tokens", 1.5, "positive integer"),
        ("min_tokens", True, "positive integer"),
        ("min_tokens", "2000", "positive integer"),
    ],
)
def test_runtime_escrow_guard_revalidates_bounds(field, value, fragment):
    runner, execution = _race_runner(budget=4096)
    config = SimpleNamespace(max_tokens_per_branch=4096, partition_paths=(), read_only_paths=())
    reason = runner._escrow_guard(_runtime_escrow(**{field: value}), config, 2, ())
    assert reason is not None
    assert fragment in reason
    assert "race_escrow" not in execution.plasticity
    assert execution.spawn_depth == 0


def test_runtime_escrow_guard_revalidates_dynamic_values():
    runner, execution = _race_runner(budget=4096)
    dynamic = {"dyn_share": 2.0, "dyn_depth": 3.0, "dyn_floor": 10}
    execution.evaluation_context = lambda: SimpleNamespace(lookup=dynamic.__getitem__)
    escrow = {
        "share": g.IdentExpr("dyn_share", _SPAN()),
        "max_depth": g.IdentExpr("dyn_depth", _SPAN()),
        "min_tokens": g.IdentExpr("dyn_floor", _SPAN()),
    }
    config = SimpleNamespace(max_tokens_per_branch=4096, partition_paths=(), read_only_paths=())
    reason = runner._escrow_guard(escrow, config, 2, ())
    assert reason is not None
    assert "share must be a number in (0, 1]" in reason
    dynamic["dyn_share"] = 0.5
    reason = runner._escrow_guard(escrow, config, 2, ())
    assert reason is not None
    assert "hard spawn-depth cap" in reason


def test_runtime_escrow_guard_accepts_valid_dynamic_values():
    runner, execution = _race_runner(budget=4096)
    dynamic = {"dyn_share": 0.25, "dyn_depth": 2, "dyn_floor": 10}
    execution.evaluation_context = lambda: SimpleNamespace(lookup=dynamic.__getitem__)
    escrow = {
        "share": g.IdentExpr("dyn_share", _SPAN()),
        "max_depth": g.IdentExpr("dyn_depth", _SPAN()),
        "min_tokens": g.IdentExpr("dyn_floor", _SPAN()),
    }
    config = SimpleNamespace(max_tokens_per_branch=4096, partition_paths=(), read_only_paths=())
    assert runner._escrow_guard(escrow, config, 2, ()) is None
    state = execution.plasticity["race_escrow"]
    assert state["share"] == 0.25
    assert state["reserved"] == int(0.25 * 4096 * 2)
    assert execution.spawn_depth == 1


def test_race_failure_drops_registered_child_worktrees(tmp_path, monkeypatch):
    import early_agi.gauge.instruction_parts.race as race_module
    from early_agi.core.race_parts.sandbox import sandbox_destination

    fixture = builtin_fixtures()[0]
    config = RaceConfig(
        fixture=RaceFixtureSpec.from_fixture(fixture),
        branches=("branch_a", "branch_b"),
        executor="thread",
        mera_path=":memory:",
    )
    runner, execution = _race_runner(budget=config.max_tokens_per_branch)
    execution.child_sandboxes = []
    runner.vm.root = tmp_path
    runner.vm.race_config = config
    runner.vm.sink = SimpleNamespace(db_path=":memory:", put=lambda *a, **k: "failure-digest")
    runner.vm.result = SimpleNamespace(plasticity={}, races=[])
    leaks = []

    def fake_race(**kwargs):
        parent = kwargs["sandbox_parent"]
        for branch in kwargs["branches"]:
            destination = sandbox_destination(parent, kwargs["run_id"], branch)
            destination.mkdir(parents=True)
            (destination / "stale.txt").write_text("leaked", encoding="utf-8")
            leaks.append(destination)
        raise RuntimeError("worker crashed")

    monkeypatch.setattr(race_module, "run_branch_race", fake_race)
    args = {
        "branches": ("branch_a", "branch_b"),
        "gates": ("syntax_valid", "verify_disjoint_footprints"),
        "winner": "winner",
        "escrow": _runtime_escrow(share=0.4),
        "fail_body": (),
    }
    detail = runner._op_race_branches(args, Instruction("RACE_BRANCHES"))
    assert detail["fail"] is True
    assert "worker crashed" in detail["reason"]
    assert detail["worktrees_dropped"] == 2
    assert len(leaks) == 2
    assert all(not leak.exists() for leak in leaks)
    assert not leaks[0].parent.exists()  # Gauge-owned sandbox root removed
    assert execution.child_sandboxes == []
    assert execution.spawn_depth == 0  # released exactly once by the fail path


def test_fail_path_escrow_settlement_is_idempotent():
    reclaims: list[dict] = []

    def reclaim(**kwargs):
        reclaims.append(kwargs)
        return {
            "tokens": max(0, kwargs["reserved_tokens"] - kwargs["spent_tokens"]),
            "tool_cost": max(0.0, kwargs["reserved_tool_cost"] - kwargs["spent_tool_cost"]),
            "status": "reclaimed",
        }

    runner, execution = _commit_runner(
        cert=None,
        escrow_state={
            "reserved": 100,
            "spent": 25,
            "tool_reserved": 10.0,
            "tool_spent": 4.0,
            "governor_settled": False,
        },
    )
    execution.spawn_depth = 1
    runner.vm.kernel = SimpleNamespace(governor=SimpleNamespace(reclaim_escrow=reclaim), last_hash="parent")
    first = runner._run_fail_path({}, reason="first failure")
    second = runner._run_fail_path({}, reason="second failure")
    assert len(reclaims) == 1
    assert first["escrow_reclaimed"] == 75
    assert first["escrow_already_settled"] is False
    assert second["escrow_already_settled"] is True
    assert execution.spawn_depth == 0
    state = execution.plasticity["race_escrow"]
    assert state["governor_settled"] is True
    assert state["status"] == "reclaimed"


def test_winner_settlement_is_idempotent_and_preserves_governor_outcome():
    calls: list[dict] = []

    def settle(**kwargs):
        calls.append(kwargs)
        return {"tokens": 10, "tool_cost": 0.0, "status": "spent"}

    runner = _RaceOps()
    execution = SimpleNamespace(
        plasticity={
            "race_escrow": {
                "reserved": 100,
                "spent": 0,
                "tool_reserved": 0.0,
                "tool_spent": 0.0,
                "governor_settled": False,
            }
        },
        spawn_depth=1,
    )
    runner.execution = execution
    runner.vm = SimpleNamespace(kernel=SimpleNamespace(governor=SimpleNamespace(settle_escrow=settle)))
    runner._settle_escrow(spent=25, tool_spent=1.0)
    runner._settle_escrow(spent=25, tool_spent=1.0)
    assert len(calls) == 1
    assert execution.spawn_depth == 0
    state = execution.plasticity["race_escrow"]
    assert state["status"] == "spent"
    assert state["governor"]["tokens"] == 10


def test_commit_gate_requires_valid_certificate_digest():
    tampered = _proof().as_dict()
    tampered["metadata"] = {"tampered": True}
    runner, _ = _commit_runner(cert=tampered)
    with pytest.raises(TrustBoundaryError):
        runner._op_commit_gate({"cert": _cert_expr()}, Instruction("COMMIT_GATE"))
    assert "commit_gate" not in runner.vm.result.plasticity


def test_commit_gate_refuses_proved_certificate_without_obligations():
    runner, _ = _commit_runner(cert=Certificate(status=Verdict.PROVED).as_dict())
    with pytest.raises(TrustBoundaryError):
        runner._op_commit_gate({"cert": _cert_expr()}, Instruction("COMMIT_GATE"))
    assert "commit_gate" not in runner.vm.result.plasticity
