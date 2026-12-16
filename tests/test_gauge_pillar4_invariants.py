"""Pillar-4 trust, escrow, and transactional-finalizer invariants."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from early_agi.bench.contracts import FileEdit
from early_agi.core.governor import ThermodynamicGovernor
from early_agi.gauge import ast as g
from early_agi.gauge.instruction_parts.commit import _CommitOps
from early_agi.gauge.instruction_parts.race import _RaceOps
from early_agi.gauge.ir import Instruction
from early_agi.gauge.span import Span
from early_agi.verify import Certificate, Obligation, TrustBoundaryError, Verdict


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


def _cert_expr() -> g.MemberExpr:
    return g.MemberExpr(g.IdentExpr("winner", Span()), "cert", Span())


def test_parent_token_and_tool_escrow_never_exceeds_budget() -> None:
    governor = ThermodynamicGovernor(token_budget=1000, tool_budget=20.0)
    governor.reserve_escrow(600, 12.0)
    assert governor.token_remaining == 400
    assert governor.tool_remaining == 8.0
    with pytest.raises(ValueError, match="parent budget"):
        governor.reserve_escrow(500)

    settled = governor.settle_escrow(
        reserved_tokens=600,
        spent_tokens=250,
        reserved_tool_cost=12.0,
        spent_tool_cost=5.0,
    )
    assert settled["tokens"] == 350
    assert settled["tool_cost"] == 7.0
    assert governor.token_remaining == 750
    assert governor.tool_remaining == 15.0

    governor.reserve_escrow(400, 5.0)
    reclaimed = governor.reclaim_escrow(
        reserved_tokens=400,
        spent_tokens=50,
        reserved_tool_cost=5.0,
        spent_tool_cost=1.0,
    )
    assert reclaimed["tokens"] == 350
    assert reclaimed["tool_cost"] == 4.0
    assert governor.token_remaining == 700
    assert governor.tool_remaining == 14.0
    assert governor.token_spent + governor.token_escrow <= governor.token_budget
    assert governor.tool_spent + governor.tool_escrow <= governor.tool_budget


def test_overspend_is_refused_without_corrupting_parent_accounting() -> None:
    governor = ThermodynamicGovernor(token_budget=100)
    governor.reserve_escrow(100)
    with pytest.raises(ValueError, match="exceeds its escrow"):
        governor.settle_escrow(reserved_tokens=100, spent_tokens=101)
    assert governor.token_escrow == 100
    assert governor.token_spent == 0
    governor.reclaim_escrow(reserved_tokens=100)
    assert governor.token_remaining == 100


def test_runtime_escrow_requires_depth_and_positive_token_floor() -> None:
    runner = _RaceOps()
    runner.execution = SimpleNamespace(
        evaluation_context=lambda: None,
        spawn_depth=0,
        plasticity={},
    )
    runner.vm = SimpleNamespace(kernel=SimpleNamespace(governor=ThermodynamicGovernor(token_budget=1000)))
    config = SimpleNamespace(max_tokens_per_branch=100, max_tool_cost_per_branch=2.0)
    base = {
        "share": g.LiteralExpr(0.5, Span()),
        "max_depth": g.LiteralExpr(2, Span()),
        "min_tokens": g.LiteralExpr(10, Span()),
    }
    assert "min_tokens" in runner._escrow_guard(
        {key: value for key, value in base.items() if key != "min_tokens"}, config, 2, ()
    )
    assert "max_depth" in runner._escrow_guard(
        {key: value for key, value in base.items() if key != "max_depth"}, config, 2, ()
    )
    zero = dict(base, min_tokens=g.LiteralExpr(0, Span()))
    assert "positive" in runner._escrow_guard(zero, config, 2, ())


def test_fail_path_order_unwind_cleanup_reclaim_then_wal_and_decc(tmp_path) -> None:
    events: list[str] = []
    child = tmp_path / "child"
    child.mkdir()
    (child / "artifact.txt").write_text("sandbox", encoding="utf-8")

    def reclaim(**kwargs):
        # Cleanup must already have happened before the parent is credited.
        assert not child.exists()
        events.append("reclaim")
        assert kwargs["reserved_tokens"] == 100
        assert kwargs["spent_tokens"] == 25
        return {"tokens": 75, "tool_cost": 6.0, "status": "reclaimed"}

    sink = SimpleNamespace(
        put=lambda *args, **kwargs: events.append("sink") or "failure-digest",
    )
    schedule = SimpleNamespace(cancel_edge=lambda **kwargs: events.append("decc") or 1)
    trace: list[dict] = []

    def execute(_child):
        events.append("uncall")
        trace.append({"unwound": 3})

    execution = SimpleNamespace(
        child_sandboxes=[{"source": tmp_path, "destination": child, "mode": "temp_copy"}],
        plasticity={
            "race_escrow": {
                "reserved": 100,
                "spent": 25,
                "tool_reserved": 10.0,
                "tool_spent": 4.0,
                "governor_settled": False,
            }
        },
        spawn_depth=1,
        race_winners={},
        run_index=1,
        traps=[],
    )
    runner = _CommitOps()
    runner.execution = execution
    runner.vm = SimpleNamespace(
        root=tmp_path,
        execution=execution,
        trace=trace,
        execute=execute,
        sink=sink,
        kernel=SimpleNamespace(governor=SimpleNamespace(reclaim_escrow=reclaim), last_hash="parent"),
        result=SimpleNamespace(plasticity={}),
        decc_schedule=schedule,
    )
    detail = runner._run_fail_path(
        {"fail_body": (Instruction("UNCALL_TRANSFORM", {"transform": None}),)},
        reason="forced failure",
    )
    assert events == ["uncall", "reclaim", "sink", "decc"]
    assert detail["unwound"] == 3
    assert detail["worktrees_dropped"] == 1
    assert detail["escrow_reclaimed"] == 75
    assert detail["tool_escrow_reclaimed"] == 6.0
    assert detail["sink_digest"] == "failure-digest"
    assert detail["decc_edges_cancelled"] == 1
    assert execution.spawn_depth == 0
    assert execution.child_sandboxes == []


def test_commit_gate_applies_and_claims_only_after_can_commit(tmp_path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    target = root / "mod.py"
    target.write_text("VALUE = 0\n", encoding="utf-8")
    claims: list[dict] = []

    class Sink:
        def put(self, *args, **kwargs):
            return "failure-digest"

        def claim_winner(self, lease_id, **kwargs):
            claims.append({"lease_id": lease_id, **kwargs})

        def prune_losers(self, *args, **kwargs):
            return 0

    edit = FileEdit("mod.py", "VALUE = 1\n")

    def runner_for(cert):
        record = {
            "hash": "winner-hash",
            "run_id": "race-1",
            "parent_hash": "parent",
            "lease_id": "lease-1",
            "eta_cog": 2.0,
            "edits": (edit,),
            "allowed_paths": ("mod.py",),
            "cert": cert,
        }
        execution = SimpleNamespace(
            race_winners={"winner": record},
            plasticity={},
            child_sandboxes=[],
            run_index=1,
            traps=[],
            scan_workspace=lambda: None,
        )
        runner = _CommitOps()
        runner.execution = execution
        runner.vm = SimpleNamespace(
            root=root,
            execution=execution,
            result=SimpleNamespace(plasticity={}),
            sink=Sink(),
            kernel=SimpleNamespace(last_hash="parent", governor=None),
            trace=[],
            decc_schedule=None,
        )
        return runner

    passed = runner_for(_proof())
    detail = passed._op_commit_gate({"cert": _cert_expr()}, Instruction("COMMIT_GATE"))
    assert detail["committed"] is True
    assert detail["applied_files"] == ["mod.py"]
    assert target.read_text(encoding="utf-8") == "VALUE = 1\n"
    assert len(claims) == 1

    target.write_text("VALUE = 0\n", encoding="utf-8")
    failed = runner_for(None)
    with pytest.raises(TrustBoundaryError):
        failed._op_commit_gate({"cert": _cert_expr()}, Instruction("COMMIT_GATE"))
    assert target.read_text(encoding="utf-8") == "VALUE = 0\n"
    assert len(claims) == 1
