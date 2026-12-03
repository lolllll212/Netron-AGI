"""Offline scripted real-repo repairs: no fixture hints or network."""

import json

import pytest

from early_agi.solve import ScriptedRouter, solve
from early_agi.solve.contract import freeze
from early_agi.solve.guardrails import Firewall, PolicyError
from early_agi.solve.localizer import localize


def repo(tmp_path, tested=True):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    (tmp_path / "unrelated.py").write_text("def greeting():\n    return 'hello'\n")
    if tested:
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests/test_pricing.py").write_text(
            "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n"
        )
    return tmp_path


def action(replace, tokens=10):
    return {
        "tokens": tokens,
        "actions": [
            {
                "tool": "apply_hunk",
                "arguments": {
                    "path": "pricing.py",
                    "search_block": "return sum(items) + 1",
                    "replace_block": replace,
                },
            }
        ],
        "done": True,
    }


def test_localizes_without_fixture_hints(tmp_path):
    root = repo(tmp_path)
    result = localize(root, "pricing total items has an extra charge")
    assert result["editable_paths"][0] == "pricing.py"
    assert result["test_targets"] == ["tests/test_pricing.py"]


def test_localizer_ignores_build_and_packaging_directories(tmp_path):
    root = repo(tmp_path)
    ignored = (
        "build/lib/pricing.py",
        "dist/pricing.py",
        "htmlcov/pricing.py",
        "pricing.egg-info/pricing.py",
    )
    for relative in ignored:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def total(items):\n    return sum(items) + 99\n")
    result = localize(root, "fix pricing total items extra charge")
    assert result["editable_paths"][0] == "pricing.py"
    assert all(relative not in result["editable_paths"] for relative in ignored)


def test_localizer_prioritizes_explicit_file_paths(tmp_path):
    root = repo(tmp_path)
    target = root / "tools/time_worker_pool.py"
    target.parent.mkdir()
    target.write_text("def run():\n    return 1\n")
    (root / "worker_pool.py").write_text(
        "def run():\n    # time worker pool time worker pool time worker pool\n    return 2\n"
    )
    result = localize(root, "fix tools/time_worker_pool.py; worker pool hangs")
    assert result["editable_paths"][0] == "tools/time_worker_pool.py"


def test_explicit_untested_file_does_not_select_unrelated_tests(tmp_path):
    root = repo(tmp_path)
    target = root / "tools/time_worker_pool.py"
    target.parent.mkdir()
    target.write_text("def run():\n    return 1\n")
    (root / "tests/test_live_solver.py").write_text(
        "from pricing import total\ndef test_live_solver():\n    assert total([2, 3]) == 5\n"
    )
    result = localize(root, "fix tools/time_worker_pool.py; worker pool hangs")
    assert result["editable_paths"][0] == "tools/time_worker_pool.py"
    assert result["test_targets"] == []


def test_explicit_file_selects_tests_for_direct_dependents(tmp_path):
    root = repo(tmp_path)
    target = root / "tools/time_worker_pool.py"
    target.parent.mkdir()
    target.write_text("def run():\n    return 1\n")
    (root / "tools/runner.py").write_text("from tools.time_worker_pool import run\n")
    (root / "tests/test_runner.py").write_text(
        "from tools.runner import run\ndef test_runner():\n    assert run() == 1\n"
    )
    result = localize(root, "fix tools/time_worker_pool.py; worker pool hangs")
    assert result["test_targets"] == ["tests/test_runner.py"]


def test_generic_cli_stem_does_not_match_client_tests(tmp_path):
    (tmp_path / "cli.py").write_text("def main():\n    return 0\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_client.py").write_text(
        "client = 'client'\ndef test_client():\n    assert client\n"
    )
    result = localize(tmp_path, "fix cli main")
    assert result["editable_paths"][0] == "cli.py"
    assert "tests/test_client.py" not in result["test_targets"]
    (tmp_path / "tests/test_cli.py").write_text(
        "from cli import main\ndef test_main():\n    assert main() == 0\n"
    )
    result = localize(tmp_path, "fix cli main")
    assert result["test_targets"] == ["tests/test_cli.py"]


def test_baseline_timeout_surfaces_without_second_run(tmp_path, monkeypatch):
    root = repo(tmp_path)
    calls = []

    def timed_out(*args, **kwargs):
        calls.append(args)
        return {
            "returncode": None,
            "passed": None,
            "stdout": "",
            "stderr": "pytest timed out after 1s",
            "verification_mode": "pytest_full",
        }

    monkeypatch.setattr("early_agi.solve.tools.run_pytest", timed_out)
    monkeypatch.setattr("early_agi.solve.contract.run_pytest", timed_out)
    result = solve(
        root,
        "fix pricing total",
        ScriptedRouter([action("return sum(items)")]),
        timeout_s=1,
    )
    assert not result.success
    assert "timed out" in result.error.lower()
    assert "collection" not in result.error.lower()
    assert len(calls) == 1


def test_failing_baseline_is_not_run_twice(tmp_path, monkeypatch):
    from early_agi.solve import contract as contract_module
    from early_agi.solve import tools as tools_module

    root = repo(tmp_path)
    calls = []
    real_contract, real_tools = contract_module.run_pytest, tools_module.run_pytest

    def contract_pytest(*args, **kwargs):
        calls.append("contract")
        return real_contract(*args, **kwargs)

    def tools_pytest(*args, **kwargs):
        calls.append("tools")
        return real_tools(*args, **kwargs)

    monkeypatch.setattr(contract_module, "run_pytest", contract_pytest)
    monkeypatch.setattr(tools_module, "run_pytest", tools_pytest)
    result = solve(root, "fix pricing total", ScriptedRouter([action("return sum(items)")]))
    assert result.success, result.as_dict()
    assert calls.count("tools") == 2
    assert "contract" not in calls


@pytest.mark.parametrize("apply", [False, True])
def test_failed_attempt_rolls_back_then_full_pytest_succeeds(tmp_path, apply):
    root = repo(tmp_path)
    router = ScriptedRouter(
        [
            action("return 0"),
            {"tokens": 2, "actions": [{"tool": "read_lines", "arguments": {"path": "pricing.py"}}]},
            action("return sum(items)"),
        ]
    )
    result = solve(root, "fix pricing total", router, apply=apply)
    assert result.success, result.as_dict()
    assert result.rollbacks == 1 and result.attempts == 2
    assert result.verification_mode == "pytest_full"
    assert result.contract_provenance == "existing_test"
    assert any(
        "return sum(items) + 1" in str(o.get("result"))
        for o in result.observations
        if o.get("tool") == "read_lines"
    )
    assert result.applied == apply
    assert ("+ 1" not in (root / "pricing.py").read_text()) == apply
    assert result.cost_usd is None and result.requests == 3 and result.tokens == 22


@pytest.mark.parametrize(
    "content", ["def broken(:\n", "import missing_nonexistent_module\ndef test_ok(): assert False\n"]
)
def test_invalid_reproducer_baseline_rejected(tmp_path, content):
    root = repo(tmp_path, False)
    result = solve(
        root,
        "fix pricing total",
        ScriptedRouter(
            [action("return sum(items)")], {"path": "tests/test_acceptance.py", "content": content}
        ),
    )
    assert not result.success and result.requests == 0
    assert "baseline" in result.error
    assert not (root / "tests").exists()


def test_valid_generated_reproducer_frozen_and_applied(tmp_path):
    root = repo(tmp_path, False)
    content = "from pricing import total\ndef test_acceptance():\n    assert total([2, 3]) == 5\n"
    result = solve(
        root,
        "fix pricing total",
        ScriptedRouter(
            [action("return sum(items)")], {"path": "tests/test_acceptance.py", "content": content}
        ),
        apply=True,
    )
    assert result.success, result.as_dict()
    assert result.contract_provenance == "generated_reproducer"
    assert (root / "tests/test_acceptance.py").read_text() == content
    assert "tests/test_acceptance.py" in result.contract_hashes


def test_firewall_and_frozen_hashes(tmp_path):
    root = repo(tmp_path)
    (root / ".env").write_text("SECRET=x")
    guard = Firewall(root, ["pricing.py", ".env", "tests/test_pricing.py"], frozen=["tests/test_pricing.py"])
    for path in ("../outside", ".env", "tests/test_pricing.py", ".git/config", ".netron/sink", "other.py"):
        with pytest.raises(PolicyError):
            guard.path(path, write=True)
    contract = freeze(root, ["tests/test_pricing.py"], "existing_test")
    (root / "tests/test_pricing.py").write_text("def test_cheat(): pass\n")
    with pytest.raises(PolicyError, match="changed"):
        contract.verify_frozen(root)


def test_firewall_localizes_nested_paths_portably(tmp_path):
    root = repo(tmp_path)
    (root / "pkg").mkdir()
    (root / "pkg" / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    guard = Firewall(root, ["pkg/pricing.py"])
    assert guard.path("pkg/pricing.py", write=True) == (root / "pkg" / "pricing.py").resolve()


def test_drift_aborts_apply(tmp_path):
    root = repo(tmp_path)

    class DriftRouter(ScriptedRouter):
        def next(self, context, max_tokens):
            (root / "pricing.py").write_text("# user concurrent edit\n")
            return super().next(context, max_tokens)

    result = solve(root, "fix pricing total", DriftRouter([action("return sum(items)")]), apply=True)
    assert not result.success and not result.applied and "drift" in result.error
    assert (root / "pricing.py").read_text() == "# user concurrent edit\n"


@pytest.mark.parametrize("kwargs", [{"max_tokens": 5}, {"max_requests": 1}])
def test_caps_never_promote_or_apply(tmp_path, kwargs):
    root = repo(tmp_path)
    script = (
        [action("return sum(items)")]
        if "max_tokens" in kwargs
        else [
            {"tokens": 1, "actions": [{"tool": "read_lines", "arguments": {"path": "pricing.py"}}]},
            action("return sum(items)"),
        ]
    )
    result = solve(root, "fix pricing total", ScriptedRouter(script), apply=True, **kwargs)
    assert not result.success and result.cost_usd is None
    assert "+ 1" in (root / "pricing.py").read_text()


def test_cli_timeout_flag_propagates_to_solve(tmp_path, monkeypatch):
    from early_agi import cli
    from early_agi.solve import solver as solver_module

    root = repo(tmp_path)
    script = tmp_path.parent / (tmp_path.name + "-timeout-script.json")
    script.write_text(json.dumps({"responses": [action("return sum(items)")]}))
    seen = {}

    def fake_solve(*args, **kwargs):
        seen.update(kwargs)
        return solver_module.SolveResult(success=True)

    monkeypatch.setattr(solver_module, "solve", fake_solve)
    assert (
        cli.main(
            [
                "solve",
                "--repo",
                str(root),
                "fix pricing total",
                "--script",
                str(script),
                "--timeout",
                "75",
                "--json",
            ]
        )
        == 0
    )
    assert seen["timeout_s"] == 75


def test_cli_missing_repo_fails_without_traceback(tmp_path, capsys):
    from early_agi.cli import main

    script = tmp_path.parent / (tmp_path.name + "-missing-repo-script.json")
    script.write_text(json.dumps({"responses": [action("return sum(items)")]}))
    missing = tmp_path / "missing-repo"
    assert (
        main(
            [
                "solve",
                "--repo",
                str(missing),
                "fix pricing total",
                "--script",
                str(script),
                "--json",
            ]
        )
        == 1
    )
    output = json.loads(capsys.readouterr().out)
    assert not output["success"]
    assert "existing non-symlink directory" in output["error"]
    assert output["cost_status"] == "unknown" and output["cost_usd"] is None


def test_cli_defaults_to_offline_dry_run(tmp_path, capsys):
    from early_agi.cli import main

    root = repo(tmp_path)
    script = tmp_path.parent / (tmp_path.name + "-script.json")
    script.write_text(json.dumps({"responses": [action("return sum(items)")]}))
    assert main(["solve", "--repo", str(root), "fix pricing total", "--script", str(script), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["success"] and not result["applied"]
    assert "+ 1" in (root / "pricing.py").read_text()


def test_direct_smoke_cannot_promote_failed_patch(tmp_path):
    root = repo(tmp_path)
    router = ScriptedRouter(
        [
            action("return 0") | {"done": False},
            {
                "tokens": 2,
                "actions": [
                    {
                        "tool": "run_verification",
                        "arguments": {"targets": ["tests/test_pricing.py"], "allow_direct_fast": True},
                    }
                ],
                "done": True,
            },
        ]
    )
    result = solve(root, "fix pricing total", router, max_attempts=1)
    assert not result.success and result.rollbacks == 1
    assert any(
        o.get("tool") == "final_pytest" and o["result"]["verification_mode"] == "pytest_full"
        for o in result.observations
    )


def test_hunk_test_deletion_denied_and_step_budget(tmp_path):
    root = repo(tmp_path)
    router = ScriptedRouter(
        [
            {
                "tokens": 1,
                "done": True,
                "actions": [
                    {
                        "tool": "apply_hunk",
                        "arguments": {
                            "path": "tests/test_pricing.py",
                            "search_block": "assert total([2, 3]) == 5",
                            "replace_block": "pass",
                        },
                    }
                ],
            }
        ]
    )
    result = solve(root, "fix pricing total", router, max_attempts=1)
    assert not result.success and "immutable" in result.error
    router = ScriptedRouter([action("return sum(items)") | {"done": False}])
    result = solve(root, "fix pricing total", router, max_steps=1, max_attempts=1)
    assert not result.success and "step budget" in result.error
    assert "+ 1" in (root / "pricing.py").read_text()
