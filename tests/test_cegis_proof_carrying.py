"""CEGIS feedback and proof-carrying schema promotion tests."""

from __future__ import annotations

import pytest

from early_agi.core.adaptation.constraints import (
    ContractContradiction,
    counterexamples_from_failure,
)
from early_agi.core.cold_sink import ColdSink
from early_agi.gauge.synthesizer import Synthesizer
from early_agi.llm.router import RouterError, ScriptedRouter
from early_agi.memory.ast_schema import anti_unify, verify_node_assumptions
from early_agi.memory.mera_graph import MeraGraph
from early_agi.memory.reflex import ReflexLibrary
from early_agi.verify import (
    Certificate,
    HmacSigner,
    Obligation,
    Verdict,
    sign_certificate,
    verify_signed_certificate,
)
from early_agi.verify.certificate import Verdict as _Verdict
from early_agi.verify.smt_v2 import SMTCheck
from early_agi.verify.witness_v4 import WitnessVerifier


def _sat_check() -> SMTCheck:
    return SMTCheck(
        kind="div_by_zero",
        line=2,
        expression="10 / x",
        verdict=_Verdict.REFUTED,
        reason="satisfiable violation path",
        model="[x_i = 0]",
    )


def _certificate() -> Certificate:
    return Certificate(
        status=Verdict.PROVED,
        obligations=(
            Obligation(
                kind="div_by_zero",
                status=Verdict.PROVED,
                subject="schema:f",
                detail="locally verified",
                validator="V0",
            ),
        ),
    )


def test_sat_model_and_v4_witness_become_bounded_hard_constraints() -> None:
    sat = counterexamples_from_failure(_sat_check())
    assert len(sat) == 1
    assert sat[0].is_sat_model
    assert "x_i = 0" in sat[0].constraint

    before = "def f(x):\n    if x == 0:\n        return 0\n    return 10 // x\n"
    after = "def f(x):\n    return 10 // x\n"
    search = WitnessVerifier(iterations=2, batch=8, timeout=20).search(after, before_source=before)
    assert search.witness is not None
    witness_examples = counterexamples_from_failure(search.witness)
    assert len(witness_examples) == 1
    assert witness_examples[0].kind == "witness_trace"
    assert witness_examples[0].model["exception"] == "ZeroDivisionError"

    router = ScriptedRouter(
        executions=[
            {"edits": [{"path": "mod.py", "content": "def f(x):\n    return 10 // x\n"}]},
            {
                "edits": [
                    {
                        "path": "mod.py",
                        "content": "def f(x):\n    if x == 0:\n        return 0\n    return 10 // x\n",
                    }
                ]
            },
        ]
    )
    proposals = iter([_sat_check(), None])
    result = router.execute_cegis({"files": ["mod.py"]}, lambda _proposal: next(proposals))
    assert "if x == 0:" in result.edits[0].content
    assert router.cegis_session.rounds == 1
    assert any("x_i = 0" in item for item in router.briefs[-1]["hard_constraints"])

    prepared = router._with_hard_constraints({"counterexamples": (search.witness,)})
    assert any("ZeroDivisionError" in item for item in prepared["hard_constraints"])


def test_repeated_counterexample_stops_cleanly() -> None:
    router = ScriptedRouter(executions=[{"edits": []}, {"edits": []}])
    with pytest.raises(RouterError, match=r"repeated counterexample|exhausted"):
        router.execute_cegis({}, lambda _proposal: _sat_check())
    assert router.cegis_session.rounds == 1
    assert len(router.calls) == 2


def test_unsat_core_is_not_a_sat_counterexample() -> None:
    contradiction = ContractContradiction(("assume x > 0", "assume x < 0"))
    assert contradiction.as_dict()["kind"] == "unsat_core"
    assert counterexamples_from_failure({"kind": "unsat_core", "unsat_core": contradiction.core}) == ()
    assert counterexamples_from_failure(_sat_check())[0].kind == "sat_model"


def test_signed_proof_promotion_and_stale_assumption_rejection() -> None:
    schema = anti_unify(
        [
            ("", "def f(x):\n    return len([x]) + 1\n"),
            ("", "def g(y):\n    return len([y]) + 2\n"),
        ]
    )
    assert schema is not None
    signer = HmacSigner("pillar-3-test")
    signed = sign_certificate(_certificate(), signer)
    certificate = verify_signed_certificate(signed, signer)
    assert certificate is not None

    assumptions = ("pure_builtin:len", "signature:f/1", "precondition:x > 0")
    with ColdSink(":memory:") as sink:
        graph = MeraGraph(sink, ":memory:")
        library = ReflexLibrary(graph)
        synthesizer = Synthesizer(sink=sink, reflex_library=library)
        synthesizer.promote_schema(
            schema,
            certificate,
            predicate="can_commit",
            assumptions=assumptions,
            eta_cog_gain=0.25,
            regression_bounds={"min_eta_gain": 0.1},
        )
        promotions = sink.records(kinds=("ast_schema_promotion",))
        assert len(promotions) == 1
        proof = promotions[0].payload["proof"]
        assert proof["cert_digest"] == certificate.digest
        assert proof["proof_hash"]
        assert proof["eta_cog_gain"] == 0.25

        target = "def f(x):\n    return len([x]) + 1\n"
        assert verify_node_assumptions(schema, target, {"x": 1})
        assert graph.match_ast_schema(target, target_types={"x": 1}) is not None
        assert graph.match_ast_schema(target, target_types={"x": 0}) is None
        assert graph.last_schema_rejections
        assert "precondition" in graph.last_schema_rejections[0]["reasons"][0]

        stale = "def f(x, y):\n    return len([x, y]) + 1\n"
        assert graph.match_ast_schema(stale, target_types={"x": 1}) is None
        graph.close()
