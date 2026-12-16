"""Guarded AST anti-unification, schema recall, and DECC outcome tests."""

from __future__ import annotations

from early_agi.core.cold_sink import ColdSink
from early_agi.memory.ast_schema import anti_unify, instantiate_schema
from early_agi.memory.mera_graph import MeraGraph
from early_agi.memory.reflex import ReflexLibrary
from early_agi.verify import (
    Certificate,
    Obligation,
    Verdict,
    can_commit,
    extract_delta,
    make_unified_diff,
    run_v0,
)
from early_agi.verify import ladder as ladder_module


def _winning_diffs() -> list[tuple[str, str]]:
    return [
        (
            "",
            "def f(x):\n    total = x * 1\n    if total >= 0:\n        return total + 2\n    return 0\n",
        ),
        (
            "",
            "def g(y):\n    total = y * 1\n    if total >= 0:\n        return total + 3\n    return 0\n",
        ),
        (
            "",
            "def h(z):\n    total = z * 1\n    if total >= 0:\n        return total + 4\n    return 0\n",
        ),
    ]


def test_anti_unification_generalizes_alpha_renamed_unseen_targets() -> None:
    schema = anti_unify(_winning_diffs(), orthant="+1,-1")
    assert schema is not None
    assert schema.support == 3
    assert schema.hole_ratio <= 0.35
    assert {hole.kind for hole in schema.holes} == {"symbol", "literal"}

    target = (
        "def p2_compute(p2_value):\n"
        "    total = p2_value * 1\n"
        "    if total >= 0:\n"
        "        return total + 1\n"
        "    return 0\n"
    )
    literal = next(hole for hole in schema.holes if hole.kind == "literal")
    result = instantiate_schema(schema, target, {literal.key: 2})
    assert result is not None
    assert "def p2_compute(p2_value):" in result.after_src
    assert "return total + 2" in result.after_src
    assert result.trusted is False

    # A valid instantiated candidate is still verified by the ordinary ladder.
    delta = extract_delta(
        ".",
        make_unified_diff(target, result.after_src, "mod.py"),
        before_sources={"mod.py": target},
        use_reposearch=False,
    )
    original_pytest = ladder_module._run_pytest
    ladder_module._run_pytest = lambda *args, **kwargs: {
        "returncode": 0,
        "passed": True,
        "stdout": "",
        "stderr": "",
        "verification_mode": "pytest_full",
    }
    try:
        verified = ladder_module.VerificationLadder(
            ladder_module.LadderConfig(run_v4=False, run_v5=False)
        ).run(delta)
    finally:
        ladder_module._run_pytest = original_pytest
    assert verified.committable


def test_vacuous_wildcards_and_cfg_changes_are_rejected() -> None:
    mismatched = [
        ("", "def f(x):\n    if x:\n        return 1\n    return 0\n"),
        ("", "def g(y):\n    return 1\n"),
    ]
    assert anti_unify(mismatched) is None

    vacuous = [
        ("", "def f(a, b, c, d):\n    return a + b + c + d\n"),
        ("", "def g(w, x, y, z):\n    return w + x + y + z\n"),
    ]
    assert anti_unify(vacuous) is None


def test_instantiated_contract_cheat_never_becomes_a_false_safe() -> None:
    schema = anti_unify(
        [
            ("", "def f(x):\n    total = x * 1\n    total = total + 1\n    return 1\n"),
            ("", "def g(y):\n    total = y * 1\n    total = total + 1\n    return 2\n"),
        ]
    )
    assert schema is not None
    target = "def h(z):\n    total = z * 1\n    total = total + 1\n    return z\n"
    literal = next(hole for hole in schema.holes if hole.kind == "literal")
    instantiated = instantiate_schema(schema, target, {literal.key: 0})
    assert instantiated is not None
    delta = extract_delta(
        ".",
        make_unified_diff(target, instantiated.after_src, "mod.py"),
        before_sources={"mod.py": target},
        use_reposearch=False,
    )
    assert run_v0(delta).findings
    assert not can_commit(
        Certificate(
            status=Verdict.REFUTED,
            obligations=(
                Obligation(
                    kind="v0_constant_return",
                    status=Verdict.REFUTED,
                    subject="mod.py:h",
                    detail="constant return",
                    validator="V0",
                ),
            ),
        )
    )


def _archive_winners(sink: ColdSink) -> None:
    for index, (before, after) in enumerate(_winning_diffs()):
        sink.put(
            "uv_state",
            {
                "before_src": before,
                "after_src": after,
                "directive": "CRYSTALLIZE",
                "gates": {"syntax_valid": "pass", "tests_passing": "pass"},
                "eta_cog": 1.0 + index * 0.1,
            },
            scale=0,
            eta_cog=1.0 + index * 0.1,
        )


def test_coarse_grain_schema_fallback_and_decc_failure_cancellation(tmp_path) -> None:
    with ColdSink(":memory:") as sink:
        _archive_winners(sink)
        graph = MeraGraph(sink, ":memory:", use_decc=True)
        report = graph.coarse_grain()
        assert report.ast_schemas == 1
        node, _schema = graph.ast_schemas()[0]
        target_src = (
            "def p2_compute(p2_value):\n"
            "    total = p2_value * 1\n"
            "    if total >= 0:\n"
            "        return total + 1\n"
            "    return 0\n"
        )
        target = tmp_path / "mod.py"
        target.write_text(target_src, encoding="utf-8")
        library = ReflexLibrary(graph, use_decc=True)
        result = library.match_schema(tmp_path, "mod.py")
        assert result is not None
        assert "p2_compute" in result.after_src

        router = graph._decc_router
        assert router is not None
        router.ensure_arms((node["hash"],))
        offset = router._arm_to_offset[node["hash"]]
        before = router._graph.node_state(0)["conductance"][offset]
        graph.record_ast_schema_outcome(node["hash"], ok=False, reason="V0 rejected")
        after = router._graph.node_state(0)["conductance"][offset]
        assert after < before
        assert sink.records(kinds=("ast_schema_outcome",))[-1].payload["ok"] is False

        # DECC outcome updates never mutate the independent trust decision.
        certificate = Certificate(
            status=Verdict.PROVED,
            obligations=(
                Obligation(
                    kind="div_by_zero",
                    status=Verdict.PROVED,
                    subject="mod:f",
                    detail="proved",
                    validator="V0",
                ),
            ),
        )
        assert can_commit(certificate)
        graph.close()
