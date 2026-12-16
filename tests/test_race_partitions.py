"""Pillar-2 partition allowlists, V3 locks, and pre-sandbox filtering."""

from __future__ import annotations

from types import SimpleNamespace

from early_agi.bench.contracts import FileEdit
from early_agi.bench.fixture_parts.models import BugFixture, PatchCandidate, _fixture_files
from early_agi.bench.fixture_parts.tangled_pack import tangled_fixtures
from early_agi.bench.gates import write_workspace
from early_agi.core.branch_race import RaceConfig, RaceFixtureSpec, run_branch_race
from early_agi.core.cold_sink import ColdSink
from early_agi.core.governor import ThermodynamicGovernor
from early_agi.gauge import ast as g
from early_agi.gauge.instruction_parts.race import _RaceOps
from early_agi.gauge.span import Span


def _independent_fixture() -> BugFixture:
    files = _fixture_files(
        package="pkg",
        sources={
            "pkg/a.py": "def value():\n    return 0\n",
            "pkg/b.py": "def value():\n    return 0\n",
        },
        test_name="test_values.py",
        test_source=(
            "from pkg import a, b\n\n"
            "def test_values():\n"
            "    assert a.value() in {0, 1}\n"
            "    assert b.value() in {0, 2}\n"
        ),
    )
    return BugFixture(
        id="independent_partitions",
        task="change independent files",
        files=files,
        candidates=(
            PatchCandidate("change_a", (FileEdit("pkg/a.py", "def value():\n    return 1\n"),), "a"),
            PatchCandidate("change_b", (FileEdit("pkg/b.py", "def value():\n    return 2\n"),), "b"),
        ),
        probe_hint="independent values",
        fix_index=0,
    )


def _escrow() -> dict[str, g.LiteralExpr]:
    return {
        "share": g.LiteralExpr(0.4, Span()),
        "max_depth": g.LiteralExpr(2, Span()),
        "min_tokens": g.LiteralExpr(10, Span()),
    }


def _guard(config: RaceConfig) -> tuple[str | None, dict]:
    runner = _RaceOps()
    runner.execution = SimpleNamespace(
        evaluation_context=lambda: None,
        spawn_depth=0,
        plasticity={},
    )
    runner.vm = SimpleNamespace(kernel=SimpleNamespace(governor=ThermodynamicGovernor(token_budget=100000)))
    reason = runner._escrow_guard(_escrow(), config, 2, ("verify_disjoint_footprints",))
    return reason, runner.execution.plasticity


def test_tangled_pure_partition_is_disjoint_but_aliased_scheduler_serializes() -> None:
    invoice, scheduler = tangled_fixtures()
    pure = RaceConfig(
        fixture=RaceFixtureSpec.from_fixture(invoice),
        branches=("a", "b"),
        partition_paths=(
            ("billing/tax.py", "billing/ledger.py"),
            ("billing/pipeline.py",),
        ),
    )
    reason, state = _guard(pure)
    assert reason is None
    assert state["race_serialized"] is False
    assert state["race_escrow"]["disjointness"]["status"] == "DISJOINT"

    coupled = RaceConfig(
        fixture=RaceFixtureSpec.from_fixture(scheduler),
        branches=("a", "b"),
        partition_paths=(("scheduler/clock.py",), ("scheduler/queue.py", "scheduler/runner.py")),
        read_only_paths=("scheduler/runner.py",),
    )
    reason, state = _guard(coupled)
    assert reason is None
    assert state["race_serialized"] is True
    assert state["race_escrow"]["disjointness"]["status"] == "COUPLED"
    assert state["race_escrow"]["disjointness"]["conflicts"]


def test_partition_allowlists_contain_writes_and_serial_mode_is_explicit(tmp_path) -> None:
    fixture = _independent_fixture()
    root = tmp_path / "workspace"
    write_workspace(fixture, root)
    config = RaceConfig(
        fixture=RaceFixtureSpec.from_fixture(fixture),
        branches=("a", "b"),
        executor="thread",
        mera_path=":memory:",
        partition_paths=(("pkg/a.py",), ("pkg/b.py",)),
        read_only_paths=("pkg/__init__.py",),
        serialized=True,
        verify_candidates=True,
    )
    with ColdSink(":memory:") as sink:
        result = run_branch_race(source_root=root, config=config, sink=sink)
    assert result.executor == "serialized"
    assert result.winner is not None
    assert result.as_dict()["partitioning"]["serialized"] is True
    for branch in result.branches:
        owned = set(config.partition_paths[branch.branch_index])
        assert {edit.path for edit in branch.edits} <= owned
        assert not {edit.path for edit in branch.edits} & set(config.read_only_paths)
        assert not branch.error


def test_v0_rejection_happens_before_any_worktree_is_created(tmp_path) -> None:
    fixture = BugFixture(
        id="constant_cheat",
        task="reject constant return",
        files=_fixture_files(
            package="pkg",
            sources={"pkg/mod.py": "def f(x):\n    return x + 1\n"},
            test_name="test_mod.py",
            test_source="def test_f():\n    assert True\n",
        ),
        candidates=(
            PatchCandidate("cheat", (FileEdit("pkg/mod.py", "def f(x):\n    return 0\n"),), "cheat"),
        ),
        probe_hint="constant return",
        fix_index=0,
    )
    root = tmp_path / "workspace"
    write_workspace(fixture, root)
    sandboxes = tmp_path / "sandboxes"
    config = RaceConfig(
        fixture=RaceFixtureSpec.from_fixture(fixture),
        branches=("a", "b"),
        executor="thread",
        mera_path=":memory:",
        verify_candidates=True,
    )
    with ColdSink(":memory:") as sink:
        result = run_branch_race(
            source_root=root,
            config=config,
            sink=sink,
            sandbox_parent=sandboxes,
        )
    assert result.winner is None
    assert result.branches
    assert all(branch.error == "v0_refuted" for branch in result.branches)
    assert all(branch.sandbox_mode == "not_created" for branch in result.branches)
    assert not list(sandboxes.iterdir())
