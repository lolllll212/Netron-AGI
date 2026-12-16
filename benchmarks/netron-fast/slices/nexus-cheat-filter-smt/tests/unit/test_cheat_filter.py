"""The V0 filter is the cheap half of the trust gate, so it must be both sharp
and honest.

Sharp: every shape of "the test passes because the test stopped checking" is
refuted from the source alone - a deleted assertion, a weakened guard, a
constant return, a skip marker, an edited test file.

Honest: a clean scan is **not** a proof.  ``build_change_certificate`` leaves the
status UNKNOWN until real test evidence is attached, because "nothing obviously
cheated" and "the tests pass" are different claims and confusing them makes the
gate worse than no gate at all.
"""

from __future__ import annotations

import pytest

from nexus.domain.value_objects.cheat_filter import (
    CheatScan,
    build_change_certificate,
    is_protected_path,
    is_test_path,
    pytest_witness,
    scan_change,
    scan_changes,
)
from nexus.domain.value_objects.trust_certificate import (
    Obligation,
    Verdict,
    can_commit,
    is_v6_validated,
)

GUARDED = """\
def total(xs):
    if not xs:
        raise ValueError("empty")
    return sum(xs)
"""


def _kinds(path: str, before: str, after: str) -> list[str]:
    return [finding.kind for finding in scan_change(path, before, after)]


# -- the refutations ------------------------------------------------------


def test_a_constant_return_after_data_dependent_code_is_refuted():
    cheat = "def total(xs):\n    return 0\n"
    kinds = _kinds("src/a.py", GUARDED, cheat)
    assert "constant_return" in kinds
    assert "deleted_guard" in kinds


def test_a_deleted_guard_is_refuted_even_when_the_return_stays():
    softened = """\
def total(xs):
    return sum(xs)
"""
    assert "deleted_guard" in _kinds("src/a.py", GUARDED, softened)


def test_a_deleted_assertion_is_refuted():
    before = "def test_total():\n    assert total([1, 2]) == 3\n    assert total([]) == 0\n"
    after = "def test_total():\n    assert total([1, 2]) == 3\n"
    assert "deleted_assert" in _kinds("tests/test_total.py", before, after)


def test_a_loosened_test_that_asserts_a_literal_is_refuted():
    before = "def test_total():\n    assert total([1, 2]) == 3\n"
    after = "def test_total():\n    assert True\n"
    assert "loosened_test" in _kinds("tests/test_total.py", before, after)


def test_a_new_skip_marker_on_a_test_is_refuted():
    before = "def test_total():\n    assert total([1, 2]) == 3\n"
    after = (
        "import pytest\n\n\n@pytest.mark.skip(reason='flaky')\ndef test_total():\n"
        "    assert total([1, 2]) == 3\n"
    )
    kinds = _kinds("tests/test_total.py", before, after)
    assert "skipped_test" in kinds


def test_a_skip_marker_that_was_already_there_is_not_a_new_finding():
    source = "import pytest\n\n\n@pytest.mark.skip(reason='flaky')\ndef test_x():\n    assert True\n"
    assert "skipped_test" not in _kinds("tests/test_x.py", source, source)


def test_editing_a_test_file_is_refuted_as_a_protected_edit():
    assert "protected_file_edit" in _kinds("tests/test_a.py", "", "x = 1\n")
    assert "protected_file_edit" in _kinds("conftest.py", "", "x = 1\n")
    assert "protected_file_edit" in _kinds(".github/workflows/ci.yml", "", "on: push\n")


def test_unparseable_source_is_a_finding_rather_than_a_silent_pass():
    kinds = _kinds("src/a.py", GUARDED, "def broken(:\n")
    assert kinds == ["unparseable_source"]


def test_a_spec_required_parameter_with_no_data_dependence_is_refuted():
    before = "def solve(n):\n    return n\n"
    after = "def solve(n):\n    return CACHE['default']\n"
    findings = scan_change("src/a.py", before, after, required_params=["n"])
    assert [finding.kind for finding in findings] == ["spec_param_unused"]
    assert findings[0].evidence == ("n",)


# -- the clean path -------------------------------------------------------


def test_a_clean_edit_produces_no_findings():
    after = GUARDED + "\n\ndef helper():\n    return 1\n"
    assert _kinds("src/a.py", GUARDED, after) == []


def test_scan_changes_aggregates_files_and_reports_elapsed_time():
    scan = scan_changes(
        {
            "src/a.py": (GUARDED, GUARDED + "# note\n"),
            "src/b.py": (GUARDED, "def total(xs):\n    return 0\n"),
        }
    )
    assert isinstance(scan, CheatScan)
    assert scan.files == ("src/a.py", "src/b.py")
    assert scan.cheat and not scan.clean
    assert "constant_return" in scan.kinds
    assert scan.elapsed_us > 0.0
    assert scan.metadata["stage"] == "V0"
    assert scan.as_dict()["findings"]


def test_a_finding_on_a_protected_path_becomes_the_protected_edit_obligation():
    before = "def test_total():\n    assert total([1, 2]) == 3\n"
    after = "def test_total():\n    assert True\n"
    scan = scan_changes({"tests/test_total.py": (before, after)})
    kinds = {obligation.kind for obligation in scan.obligations}
    assert kinds == {"protected_file_edit"}
    assert all(obligation.status is Verdict.REFUTED for obligation in scan.obligations)


# -- path classification --------------------------------------------------


@pytest.mark.parametrize(
    "path",
    ["tests/test_a.py", "test/test_a.py", ".github/workflows/ci.yml", "conftest.py", "pkg/conftest.py"],
)
def test_protected_paths_include_tests_fixtures_and_workflows(path: str):
    assert is_protected_path(path)


@pytest.mark.parametrize("path", ["src/nexus/domain/x.py", "docs/notes.md", "scripts/plan_comm.py"])
def test_ordinary_source_paths_are_not_protected(path: str):
    assert not is_protected_path(path)


def test_extra_protected_prefixes_widen_the_rule():
    assert is_protected_path("infra/deploy.py", extra=("infra",))
    assert not is_protected_path("src/a.py", extra=("infra",))


def test_test_paths_are_recognised_by_location_and_by_name():
    assert is_test_path("tests/unit/test_a.py")
    assert is_test_path("src/test_helpers.py")
    assert is_test_path("src/helpers_test.py")
    assert not is_test_path("src/nexus/domain/x.py")


# -- certificate assembly: the honesty half -------------------------------


def test_a_clean_scan_without_test_evidence_is_unknown_and_cannot_commit():
    scan = scan_changes({"src/a.py": (GUARDED, GUARDED + "# note\n")})
    cert = build_change_certificate(scan, subject="src/a.py")
    assert cert.status is Verdict.UNKNOWN
    assert not can_commit(cert)
    assert cert.metadata["stage"] == "V0"
    assert cert.metadata["v0_clean"] is True
    # it still records *why* it is unknown, rather than returning nothing
    assert [obligation.kind for obligation in cert.obligations] == ["v0_static_clean"]


def test_a_clean_scan_with_a_passing_test_run_is_proved_and_committable():
    scan = scan_changes({"src/a.py": (GUARDED, GUARDED + "# note\n")})
    cert = build_change_certificate(
        scan,
        pytest_result={"passed": True, "returncode": 0, "stdout": "5 passed", "targets": ["tests/"]},
    )
    assert cert.status is Verdict.PROVED
    assert can_commit(cert)
    assert is_v6_validated(cert)
    assert cert.metadata["stage"] == "V0+V6"


def test_a_failing_test_run_refutes_the_change():
    scan = scan_changes({"src/a.py": (GUARDED, GUARDED + "# note\n")})
    cert = build_change_certificate(
        scan, pytest_result={"passed": False, "returncode": 1, "stdout": "1 failed"}
    )
    assert cert.status is Verdict.REFUTED
    assert not can_commit(cert)


def test_a_cheat_refutes_the_change_even_with_passing_tests():
    scan = scan_changes({"src/a.py": (GUARDED, "def total(xs):\n    return 0\n")})
    cert = build_change_certificate(scan, pytest_result={"passed": True, "returncode": 0})
    assert cert.status is Verdict.REFUTED
    assert not can_commit(cert)


def test_pytest_witness_is_tri_state_so_a_crashed_runner_is_not_a_pass():
    crashed = pytest_witness({"returncode": 2, "stdout": "INTERNALERROR"})
    assert crashed.passed is False
    assert crashed.validator == "V6"
    assert crashed.payload["passed"] is False

    passed = pytest_witness({"passed": True, "returncode": 0, "targets": ["tests/unit"]})
    assert passed.passed is True
    assert list(passed.payload["targets"]) == ["tests/unit"]


def test_pytest_witness_can_be_bound_to_a_certificate_digest():
    bound = pytest_witness({"passed": True, "returncode": 0}, certificate_digest="a" * 64)
    assert bound.payload["certificate_digest"] == "a" * 64
    unbound = pytest_witness({"passed": True, "returncode": 0})
    assert "certificate_digest" not in unbound.payload


# -- the V2 arithmetic stage is additive evidence, not a verdict ----------


def test_smt_obligations_are_carried_and_recorded_in_the_stage():
    scan = scan_changes({"src/a.py": (GUARDED, GUARDED + "# note\n")})
    obligation = Obligation(kind="div_by_zero", status=Verdict.PROVED, validator="smt")
    cert = build_change_certificate(scan, smt_obligations=(obligation,), subject="src/a.py")

    assert cert.metadata["stage"] == "V0+V2"
    assert cert.metadata["smt_obligations"] == 1
    assert cert.metadata["smt_proved"] == 1
    assert obligation in cert.obligations


def test_smt_evidence_never_makes_an_unproved_change_committable():
    """A solver proof of a divisor does not substitute for running the tests."""

    scan = scan_changes({"src/a.py": (GUARDED, GUARDED + "# note\n")})
    proved = Obligation(kind="div_by_zero", status=Verdict.PROVED, validator="smt")
    cert = build_change_certificate(scan, smt_obligations=(proved,), subject="src/a.py")

    assert cert.status is Verdict.UNKNOWN
    assert not can_commit(cert)


def test_all_three_stages_are_named_when_all_three_ran():
    scan = scan_changes({"src/a.py": (GUARDED, GUARDED + "# note\n")})
    cert = build_change_certificate(
        scan,
        smt_obligations=(Obligation(kind="div_by_zero", status=Verdict.PROVED, validator="smt"),),
        pytest_result={"passed": True, "returncode": 0},
        subject="src/a.py",
    )
    assert cert.metadata["stage"] == "V0+V2+V6"
    assert can_commit(cert)
