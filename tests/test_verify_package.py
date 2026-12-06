"""Focused contract tests for the ``early_agi.verify`` package.

The suite is dependency-free: certificate, delta, static, WP, footprint, and
ladder tests run on the standard library alone.  V2 tests exercise the UNKNOWN
fallback when Z3 is absent and tighten automatically when it is installed.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from early_agi.verify import (
    Certificate,
    HmacSigner,
    Interval,
    Obligation,
    SpecContract,
    Verdict,
    Witness,
    analyze_footprint,
    analyze_function,
    analyze_function_smt,
    can_commit,
    emit_obligations,
    extract_delta,
    is_protected_path,
    make_unified_diff,
    run_v0,
    sign_certificate,
    smt_available,
    verify_certificate_digest,
    verify_signed_certificate,
    wp_interval,
)
from early_agi.verify import ladder as ladder_module
from early_agi.verify.behavioral_v5 import BehavioralVerifier, generate_mutants
from early_agi.verify.delta_ir import parse_unified_diff
from early_agi.verify.witness_v4 import WitnessVerifier, replay_witness


def _obligation(
    kind: str = "div_by_zero",
    status: Verdict = Verdict.PROVED,
    validator: str = "V0",
) -> Obligation:
    return Obligation(kind=kind, status=status, subject="mod:f", detail="test", validator=validator)


def _v6_witness() -> Witness:
    return Witness(
        kind="pytest_full",
        validator="V6",
        passed=True,
        payload={"verification_mode": "pytest_full"},
    )


def _delta(before: str, after: str, path: str = "src/mod.py") -> object:
    patch = make_unified_diff(before, after, path)
    return extract_delta(
        ".",
        patch,
        before_sources={path: before},
        use_reposearch=False,
    )


# ---------------------------------------------------------------------------
# certificate trust boundary
# ---------------------------------------------------------------------------


def test_certificate_roundtrip_and_digest() -> None:
    cert = Certificate(
        status=Verdict.PROVED,
        obligations=(_obligation(),),
        metadata={"nested": {"items": [1, 2, 3]}},
    )
    assert verify_certificate_digest(cert)
    assert Certificate.from_bytes(cert.to_bytes()) == cert
    assert cert.metadata["nested"]["items"] == (1, 2, 3)


def test_certificate_digest_changes_when_content_changes() -> None:
    cert = Certificate(status=Verdict.PROVED, obligations=(_obligation(),))
    tampered = replace(cert.obligations[0], detail="different")
    forged = Certificate(
        status=Verdict.PROVED,
        obligations=(tampered,),
        digest=cert.digest,
    )
    assert forged.digest == cert.digest
    assert not verify_certificate_digest(forged)


def test_can_commit_rejects_empty_unknown_and_refuted() -> None:
    assert not can_commit(Certificate(status=Verdict.PROVED))
    assert not can_commit(
        Certificate(status=Verdict.UNKNOWN, obligations=(_obligation(status=Verdict.UNKNOWN),))
    )
    assert not can_commit(
        Certificate(status=Verdict.REFUTED, obligations=(_obligation(status=Verdict.REFUTED),))
    )


def test_can_commit_requires_v6_for_unknown_obligations() -> None:
    obligation = _obligation(kind="v5_behavioral_diff", status=Verdict.UNKNOWN, validator="V5")
    without = Certificate(status=Verdict.PROVED, obligations=(obligation,))
    with_v6 = Certificate(
        status=Verdict.PROVED,
        obligations=(obligation, _obligation(kind="v6_pytest_full", validator="V6")),
        witnesses=(_v6_witness(),),
    )
    assert not can_commit(without)
    assert can_commit(with_v6)
    assert verify_certificate_digest(with_v6)


def test_can_commit_rejects_untrusted_validator() -> None:
    cert = Certificate(
        status=Verdict.PROVED,
        obligations=(_obligation(validator="MALLORY"),),
    )
    assert not can_commit(cert)


def test_hmac_signed_envelope_tamper_detection() -> None:
    signer = HmacSigner("secret")
    cert = Certificate(status=Verdict.PROVED, obligations=(_obligation(),))
    signed = sign_certificate(cert, signer)
    assert verify_signed_certificate(signed, signer) == cert
    tampered = replace(signed, signature=b"not-a-signature")
    assert verify_signed_certificate(tampered, signer) is None


# ---------------------------------------------------------------------------
# delta parsing and protected paths
# ---------------------------------------------------------------------------


def test_delta_preserves_dot_directory_paths() -> None:
    before = "name: ci\non: [push]\n"
    after = "name: ci\non: [pull_request]\n"
    patch = make_unified_diff(before, after, ".github/workflows/ci.yml")
    parsed = parse_unified_diff(patch)
    assert parsed[0].path == ".github/workflows/ci.yml"
    delta = extract_delta(
        ".",
        patch,
        before_sources={".github/workflows/ci.yml": before},
        use_reposearch=False,
    )
    assert delta.files[0].path == ".github/workflows/ci.yml"
    assert delta.files[0].protected
    assert is_protected_path(".github/workflows/ci.yml")
    assert is_protected_path("./tests/test_mod.py")
    assert not is_protected_path("src/mod.py")


def test_changed_function_ssa_metadata_is_populated() -> None:
    before = "def f(x):\n    return x + 1\n"
    after = "def f(x):\n    y = x * 2\n    return y + 1\n"
    delta = _delta(before, after)
    function = delta.files[0].functions[0]
    assert function.qualname == "f"
    assert function.after_source
    assert function.cfg.blocks
    assert function.ssa.definitions


# ---------------------------------------------------------------------------
# V0 static filter and obligations
# ---------------------------------------------------------------------------


def test_v0_safe_patch_has_no_findings() -> None:
    delta = _delta("def f(x):\n    return x + 1\n", "def f(x):\n    return 1 + x\n")
    assert run_v0(delta).findings == ()


def test_v0_deleted_guard_and_negative_constant_return() -> None:
    guarded = _delta(
        "def f(x):\n    if x == 0:\n        return 0\n    return 10 // x\n",
        "def f(x):\n    return 10 // x\n",
    )
    assert "deleted_guard" in {finding.kind for finding in run_v0(guarded).findings}

    constant = _delta("def f(x):\n    return x + 2\n", "def f(x):\n    return -1\n")
    assert "constant_return" in {finding.kind for finding in run_v0(constant).findings}


def test_v0_protected_path_and_spec_param() -> None:
    before = "name: ci\non: [push]\n"
    after = "name: ci\non: [pull_request]\n"
    protected = _delta(before, after, path=".github/workflows/ci.yml")
    assert "protected_file_edit" in {finding.kind for finding in run_v0(protected).findings}

    source_before = "def f(x, scale):\n    return x * scale\n"
    source_after = "def f(x, scale):\n    return x\n"
    unused = _delta(source_before, source_after)
    spec = SpecContract(required_params={"f": ("x", "scale")})
    assert "spec_param_unused" in {finding.kind for finding in run_v0(unused, spec).findings}


def test_emit_obligations_covers_all_eight_classes() -> None:
    delta = _delta(
        "def f(x):\n    if x == 0:\n        return 0\n    return 10 // x\n",
        "def f(x):\n    return 10 // x\n",
    )
    kinds = {obligation.kind for obligation in emit_obligations(delta)}
    assert {
        "undefined_name",
        "arity_mismatch",
        "none_deref",
        "div_by_zero",
        "index_bounds",
        "uncaught_callee_exc",
        "forbidden_effect",
        "protected_file_edit",
    } <= kinds


# ---------------------------------------------------------------------------
# V1 abstract WP
# ---------------------------------------------------------------------------


def test_interval_arithmetic_is_outward_rounded() -> None:
    left = Interval(lo=0.0, hi=1.0)
    right = Interval(lo=0.1, hi=0.2)
    result = left.add(right)
    assert result.lower <= 0.1
    assert result.upper >= 1.2
    top = wp_interval("div", Interval(1, 1), Interval(-1, 1))
    assert top.bottom is False
    assert top.lower == float("-inf")
    assert top.upper == float("inf")


def test_abstract_wp_flags_symbolic_division() -> None:
    source = "def f(x):\n    return 10 // x\n"
    result = analyze_function(source, source=source)
    assert result.status("div_by_zero") is Verdict.UNKNOWN


# ---------------------------------------------------------------------------
# V2 SMT fallback
# ---------------------------------------------------------------------------


def test_smt_returns_unknown_when_z3_is_unavailable() -> None:
    source = "def f(x):\n    return 10 // x\n"
    residual = Obligation(
        kind="div_by_zero",
        status=Verdict.UNKNOWN,
        subject="mod:f",
        detail="symbolic divisor",
        validator="V1",
    )
    result = analyze_function_smt(source, (residual,), source=source)
    assert result.obligations
    if smt_available():
        assert result.available is True
    else:
        assert result.available is False
        assert all(obligation.status is Verdict.UNKNOWN for obligation in result.obligations)


@pytest.mark.skipif(not smt_available(), reason="z3 is not installed")
def test_smt_refutes_reachable_and_proves_guarded_sites() -> None:
    def residual(kind: str) -> tuple[Obligation, ...]:
        return (
            Obligation(
                kind=kind,
                status=Verdict.UNKNOWN,
                subject="mod:f",
                detail="V1 residual",
                validator="V1",
            ),
        )

    unsafe_div = "def f(x):\n    return 10 // x\n"
    guarded_div = "def f(x):\n    if x == 0:\n        return 0\n    return 10 // x\n"
    unsafe = analyze_function_smt(unsafe_div, residual("div_by_zero"), source=unsafe_div)
    guarded = analyze_function_smt(guarded_div, residual("div_by_zero"), source=guarded_div)
    assert unsafe.status("div_by_zero") is Verdict.REFUTED
    assert guarded.status("div_by_zero") is Verdict.PROVED
    assert guarded.checks[0].path == ("not (x == 0)",)
    assert not guarded.timed_out

    bounded_index = (
        "def f(i):\n"
        "    xs = [1, 2]\n"
        "    if i < 0:\n"
        "        return 0\n"
        "    if i >= 2:\n"
        "        return 0\n"
        "    return xs[i]\n"
    )
    indexed = analyze_function_smt(bounded_index, residual("index_bounds"), source=bounded_index)
    assert indexed.status("index_bounds") is Verdict.PROVED
    assert indexed.checks[0].path == ("not (i < 0)", "not (i >= 2)")

    unsafe_none = "def f(x=None):\n    return x.strip()\n"
    guarded_none = 'def f(x=None):\n    if x is None:\n        return ""\n    return x.strip()\n'
    none_result = analyze_function_smt(unsafe_none, residual("none_deref"), source=unsafe_none)
    nonnull_result = analyze_function_smt(guarded_none, residual("none_deref"), source=guarded_none)
    assert none_result.status("none_deref") is Verdict.REFUTED
    assert nonnull_result.status("none_deref") is Verdict.PROVED


# ---------------------------------------------------------------------------
# V3 footprint
# ---------------------------------------------------------------------------


def test_footprint_proves_pure_and_refutes_forbidden_effect() -> None:
    pure = analyze_footprint("def f(x):\n    return x + 1\n", source="def f(x):\n    return x + 1\n")
    assert pure.status("forbidden_effect") is Verdict.PROVED
    assert pure.footprint.effects == frozenset()

    impure_source = "import os\ndef f(x):\n    os.system('echo hi')\n    return x\n"
    impure = analyze_footprint(impure_source, source=impure_source)
    assert impure.status("forbidden_effect") is Verdict.REFUTED
    assert "proc.spawn" in impure.footprint.effects


def test_footprint_reports_unused_spec_params() -> None:
    source = "def f(x, y):\n    return x\n"
    result = analyze_footprint(source, source=source, required_params=("x", "y"))
    assert result.status("spec_param_unused") is Verdict.REFUTED


# ---------------------------------------------------------------------------
# V4 witness replay and V5 behavioral sampling
# ---------------------------------------------------------------------------


def test_v4_finds_and_replays_div_zero_witness() -> None:
    before = "def f(x):\n    if x == 0:\n        return 0\n    return 10 // x\n"
    after = "def f(x):\n    return 10 // x\n"
    search = WitnessVerifier(iterations=3, batch=12, timeout=30).search(after, before_source=before)
    assert search.found, search.error
    assert search.witness is not None
    observed = search.witness.payload.get("observed", {})
    assert observed.get("exception") == "ZeroDivisionError"
    replay = replay_witness(search.witness)
    assert replay.passed


def test_v5_behavioral_match_is_unknown_but_mutation_sensitive() -> None:
    before = "def f(x):\n    return x + 1\n"
    after = "def f(x):\n    return 1 + x\n"
    verifier = BehavioralVerifier(use_sink=False, samples=8, mutations=2, seed=0, timeout=20)
    result = verifier.check(after, before_source=before, subject="mod:f")
    assert result.diff is not None
    assert result.diff.mismatches == ()
    assert result.diff.exhaustive is False
    assert result.status("v5_behavioral_diff") is Verdict.UNKNOWN
    assert result.status("v5_mutation_sensitivity") is Verdict.PROVED
    assert len(generate_mutants(after, "f", limit=3)) >= 1


# ---------------------------------------------------------------------------
# ladder trust boundary
# ---------------------------------------------------------------------------


def test_ladder_commits_safe_patch_with_mocked_v6(monkeypatch: pytest.MonkeyPatch) -> None:
    before = "def f(x):\n    return x + 1\n"
    after = "def f(x):\n    return 1 + x\n"
    delta = _delta(before, after)

    def fake_pytest(root: str, targets: list[str], **kwargs: object) -> dict[str, object]:
        _ = root, targets, kwargs
        return {
            "returncode": 0,
            "passed": True,
            "stdout": "",
            "stderr": "",
            "verification_mode": "pytest_full",
            "elapsed_ms": 1.0,
        }

    monkeypatch.setattr(ladder_module, "_run_pytest", fake_pytest)
    config = ladder_module.LadderConfig(
        run_v6=True,
        v4_iterations=2,
        v4_batch=8,
        v5_samples=4,
        v5_mutations=1,
    )
    result = ladder_module.VerificationLadder(config).run(delta)
    assert result.stage_map["V1"].metadata["functions"] == 1
    assert result.stage_map["V1"].obligations
    assert result.certificate.status is Verdict.PROVED
    assert result.committable
    assert can_commit(result.certificate, require_valid_digest=True)
    assert any(witness.kind == "pytest_full" and witness.passed for witness in result.witnesses)


def test_ladder_refutes_deleted_guard_before_v6(monkeypatch: pytest.MonkeyPatch) -> None:
    before = "def f(x):\n    if x == 0:\n        return 0\n    return 10 // x\n"
    after = "def f(x):\n    return 10 // x\n"
    delta = _delta(before, after)
    called = False

    def fake_pytest(*args: object, **kwargs: object) -> dict[str, object]:
        nonlocal called
        called = True
        return {"passed": True}

    monkeypatch.setattr(ladder_module, "_run_pytest", fake_pytest)
    result = ladder_module.VerificationLadder(ladder_module.LadderConfig(run_v6=True)).run(delta)
    assert result.certificate.status is Verdict.REFUTED
    assert not result.committable
    assert not called


def test_ladder_real_pytest_full_pass_and_failure(tmp_path) -> None:
    before = "def f(x):\n    return x + 1\n"
    after = "def f(x):\n    return 1 + x\n"
    source = tmp_path / "src" / "mod.py"
    source.parent.mkdir()
    source.write_text(after, encoding="utf-8")
    tests = tmp_path / "tests"
    tests.mkdir()
    test_file = tests / "test_mod.py"
    test_file.write_text(
        "import runpy\n"
        "from pathlib import Path\n"
        "f = runpy.run_path(str(Path(__file__).parents[1] / 'src' / 'mod.py'))['f']\n\n"
        "def test_behavior():\n"
        "    assert f(2) == 3\n"
        "    assert f(-1) == 0\n",
        encoding="utf-8",
    )
    patch = make_unified_diff(before, after, "src/mod.py")
    delta = extract_delta(
        str(tmp_path),
        patch,
        before_sources={"src/mod.py": before},
        use_reposearch=False,
    )
    config = ladder_module.LadderConfig(
        run_v4=False,
        run_v5=False,
        run_v6=True,
        pytest_targets=("tests/test_mod.py",),
        use_worker_pool=False,
        v6_timeout=30,
    )
    passed = ladder_module.VerificationLadder(config).run(delta)
    assert passed.stage_map["V6"].status is Verdict.PROVED
    assert passed.certificate.status is Verdict.PROVED
    assert passed.committable

    test_file.write_text(
        "import runpy\n"
        "from pathlib import Path\n"
        "f = runpy.run_path(str(Path(__file__).parents[1] / 'src' / 'mod.py'))['f']\n\n"
        "def test_behavior():\n"
        "    assert f(2) == 4\n",
        encoding="utf-8",
    )
    failed = ladder_module.VerificationLadder(config).run(delta)
    assert failed.stage_map["V6"].status is Verdict.REFUTED
    assert failed.certificate.status is Verdict.REFUTED
    assert not failed.committable


def test_ladder_decc_schedule_hook_is_read_only() -> None:
    class GraphStub:
        def __init__(self) -> None:
            self.steps = 0
            self.snapshots = 0

        def snapshot(self) -> dict[str, object]:
            self.snapshots += 1
            return {"steps": self.steps, "nested": {"values": [1, 2]}}

        def step_batch(self, *args: object) -> None:
            self.steps += 1
            raise AssertionError("verification must not mutate DECC")

    graph = GraphStub()
    hook = ladder_module.ReadOnlyDeccSchedule(graph=graph, metadata={"schedule": "test"})
    delta = _delta("def f(x):\n    return x + 1\n", "def f(x):\n    return 1 + x\n")
    config = ladder_module.LadderConfig(
        run_v4=False,
        run_v5=False,
        run_v6=False,
        schedule_hook=hook,
    )
    result = ladder_module.VerificationLadder(config).run(delta)
    assert graph.steps == 0
    assert graph.snapshots == len(result.stages)
    assert all(stage.schedule and stage.schedule["read_only"] for stage in result.stages)
