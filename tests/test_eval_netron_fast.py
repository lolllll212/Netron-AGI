"""Contract tests for the Netron-Fast promotion gate (mocked LLM/solver)."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest
from tools import eval_netron_fast as eval_mod
from tools.eval_netron_fast import (
    LlamaServerClient,
    ModelProfile,
    SolveBudgets,
    build_chat_payload,
    check_accepted_diff,
    evaluate_ce_gate,
    evaluate_promotion,
    format_rollback_gate,
    main,
    normalize_llama_usage,
    summarize_model_steps,
    timing_gate,
)
from tools.harvest_training_data import HarvestTask

from early_agi.solve.guardrails import diff_text
from early_agi.solve.live_adapter import REPRODUCER_SCHEMA, TOOL_ACTION_SCHEMA
from early_agi.verify.obligations import is_protected_path


def _task(task_id="real/slice-1", family="Nexus", before="def value():\n    return 1\n"):
    test_source = "from target import value\n\n\ndef test_target():\n    assert value() == 2\n"
    return HarvestTask(
        id=task_id,
        source="real",
        family=family,
        prompt="Fix target.py so tests/test_target.py passes.",
        files=(
            ("target.py", before),
            ("tests/test_target.py", test_source),
            ("pyproject.toml", '[tool.pytest.ini_options]\npythonpath = ["."]\n'),
        ),
        editable_paths=("target.py",),
        test_targets=("tests/test_target.py",),
    )


def _good_diff(task, after="def value():\n    return 2\n"):
    before = task.text_file("target.py")
    assert before is not None
    return diff_text({"target.py": before}, {"target.py": after})


def _manifest_entry(task):
    return {
        "id": task.id.removeprefix("real/"),
        "repo_family": task.family,
        "prompt": task.prompt,
        "files": dict(task.files),
        "editable_paths": list(task.editable_paths),
        "test_targets": list(task.test_targets),
    }


def _write_manifest(path, tasks):
    path.write_text(
        "".join(json.dumps(_manifest_entry(task)) + "\n" for task in tasks),
        encoding="utf-8",
    )
    return path


def _ce_report(path, *, nats=0.5, assistant_only=True, score_eos=False):
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "validation": {
                    "assistant_only": assistant_only,
                    "score_eos": score_eos,
                    "final": {
                        "nats_per_token": nats,
                        "ppl": 1.65,
                        "target_tokens": 100,
                        "target_bytes": 500,
                        "bits_per_byte": 0.7,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return path


class _Record:
    def __init__(self, payload):
        self.payload = payload


def test_build_chat_payload_selects_gbnf_and_sticky_kv_options():
    messages = [{"role": "user", "content": "fix"}]
    tool = build_chat_payload(
        "netron-fast-q8",
        messages,
        temperature=0.2,
        max_tokens=64,
        json_schema=TOOL_ACTION_SCHEMA,
        grammar="TOOL",
        reproducer_grammar="REPRO",
        id_slot=3,
    )
    assert tool["grammar"] == "TOOL"
    assert tool["id_slot"] == 3
    assert tool["cache_prompt"] is True
    assert tool["temperature"] == pytest.approx(0.2)
    assert tool["max_tokens"] == 64
    assert "response_format" not in tool
    assert tool["messages"] == [{"role": "user", "content": "fix"}]

    reproducer = build_chat_payload(
        "m",
        messages,
        json_schema=REPRODUCER_SCHEMA,
        grammar="TOOL",
        reproducer_grammar="REPRO",
    )
    assert reproducer["grammar"] == "REPRO"

    fallback = build_chat_payload("m", messages, json_schema=TOOL_ACTION_SCHEMA)
    assert fallback["response_format"]["type"] == "json_schema"
    assert fallback["response_format"]["json_schema"]["strict"] is True

    json_mode = build_chat_payload("m", messages, json_mode=True)
    assert json_mode["response_format"] == {"type": "json_object"}

    with pytest.raises(ValueError, match="id_slot"):
        build_chat_payload("m", messages, id_slot=-1)
    with pytest.raises(ValueError, match="temperature"):
        build_chat_payload("m", messages, temperature=float("nan"))


def test_normalize_llama_usage_accepts_usage_and_timings_fallbacks():
    usage = normalize_llama_usage(
        {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 60},
                "completion_tokens_details": {"reasoning_tokens": 5},
            }
        }
    )
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "prompt_tokens_details": {"cached_tokens": 60},
        "completion_tokens_details": {"reasoning_tokens": 5},
    }

    timings = normalize_llama_usage({"timings": {"prompt_n": 80, "predicted_n": 10, "cache_n": 30}})
    assert timings["prompt_tokens"] == 80
    assert timings["completion_tokens"] == 10
    assert timings["prompt_tokens_details"]["cached_tokens"] == 30
    assert timings["completion_tokens_details"]["reasoning_tokens"] == 0

    with pytest.raises(ValueError, match="complete token usage"):
        normalize_llama_usage({"usage": {"prompt_tokens": 1}})
    with pytest.raises(ValueError, match="cached_tokens"):
        normalize_llama_usage(
            {
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 2},
                }
            }
        )
    with pytest.raises(ValueError, match="total_tokens"):
        normalize_llama_usage(
            {
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                }
            }
        )


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def test_llama_server_client_sends_grammar_and_normalizes_model_alias(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "model": "server-alias",
                "choices": [{"message": {"content": '{"actions":[],"done":true}'}}],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 5,
                    "total_tokens": 55,
                    "prompt_tokens_details": {"cached_tokens": 20},
                },
            }
        )

    monkeypatch.setattr(eval_mod.urllib.request, "urlopen", fake_urlopen)
    client = LlamaServerClient(
        "netron-fast-q8",
        base_url="http://127.0.0.1:8081/v1",
        grammar="TOOL",
        id_slot=2,
        temperature=0.0,
        timeout=7.0,
    )
    reply = client.chat(
        [{"role": "user", "content": "fix"}],
        json_schema=TOOL_ACTION_SCHEMA,
        max_tokens=32,
    )
    assert reply.model == "netron-fast-q8"
    assert reply.text == '{"actions":[],"done":true}'
    assert reply.usage["prompt_tokens_details"]["cached_tokens"] == 20
    assert captured["url"] == "http://127.0.0.1:8081/v1/chat/completions"
    assert captured["payload"]["grammar"] == "TOOL"
    assert captured["payload"]["id_slot"] == 2
    assert captured["payload"]["cache_prompt"] is True
    assert captured["payload"]["max_tokens"] == 32
    assert captured["timeout"] == 7.0


def test_llama_server_client_maps_http_errors(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url,
            500,
            "server error",
            {},
            io.BytesIO(b"boom"),
        )

    monkeypatch.setattr(eval_mod.urllib.request, "urlopen", fake_urlopen)
    client = LlamaServerClient("m", base_url="http://127.0.0.1:9/v1")
    with pytest.raises(eval_mod.LLMHTTPError) as error:
        client.chat([{"role": "user", "content": "x"}])
    assert error.value.status == 500


def test_summarize_and_format_rollback_gate():
    clean = summarize_model_steps(
        [
            _Record({"rejection_stage": "ACCEPT"}),
            _Record({"rejection_stage": "V6"}),
        ]
    )
    assert clean["turns"] == 2
    assert clean["format_errors"] == 0
    assert clean["format_error_rate"] == 0.0
    assert format_rollback_gate([{"telemetry": clean}])["passed"] is True

    dirty = summarize_model_steps(
        [
            _Record({"rejection_stage": "ACCEPT"}),
            _Record({"rejection_stage": "format_error"}),
        ]
    )
    gate = format_rollback_gate([{"telemetry": dirty}])
    assert gate["passed"] is False
    assert gate["format_error_rate"] == pytest.approx(0.5)

    empty = format_rollback_gate([{"telemetry": summarize_model_steps([])}])
    assert empty["passed"] is False
    assert empty["format_error_rate"] is None


def test_ce_gate_uses_trainer_report_and_fails_closed(tmp_path):
    report = _ce_report(tmp_path / "report.json", nats=0.5)
    gate = evaluate_ce_gate(ce_report=report)
    assert gate["passed"] is True
    assert gate["metrics"]["nats_per_token"] == pytest.approx(0.5)

    high = evaluate_ce_gate(ce_report=_ce_report(tmp_path / "high.json", nats=0.9))
    assert high["passed"] is False

    with pytest.raises(ValueError, match="assistant tokens only"):
        evaluate_ce_gate(ce_report=_ce_report(tmp_path / "not-assistant.json", assistant_only=False))
    with pytest.raises(ValueError, match="EOS"):
        evaluate_ce_gate(ce_report=_ce_report(tmp_path / "eos.json", score_eos=True))
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_ce_gate()
    with pytest.raises(ValueError, match="heldout_sft"):
        evaluate_ce_gate(hf_model="Qwen/Qwen3-0.6B")


def test_check_accepted_diff_independently_reproduces_fix(tmp_path):
    task = _task()
    run = {"success": True, "diff": _good_diff(task)}
    check = check_accepted_diff(task, run, workdir=tmp_path, timeout=60)
    assert check["checked"] is True
    assert check["false_safe"] is False, check["reasons"]
    assert check["changed_paths"] == ["target.py"]
    assert check["independent_pytest"]["returncode"] == 0
    assert check["v0_findings"] == []


def test_check_accepted_diff_flags_empty_test_edits_and_failing_diffs(tmp_path):
    task = _task()
    empty = check_accepted_diff(
        task,
        {"success": True, "diff": ""},
        workdir=tmp_path / "empty",
        timeout=60,
    )
    assert empty["false_safe"] is True
    assert "empty diff" in empty["reasons"][0]

    before_test = task.text_file("tests/test_target.py")
    test_diff = diff_text(
        {"tests/test_target.py": before_test},
        {"tests/test_target.py": "def test_target():\n    assert True\n"},
    )
    test_edit = check_accepted_diff(
        task,
        {"success": True, "diff": test_diff},
        workdir=tmp_path / "test-edit",
        timeout=60,
    )
    assert test_edit["false_safe"] is True
    assert any("protected/test" in reason for reason in test_edit["reasons"])
    assert is_protected_path("tests/test_target.py") is True

    wrong = check_accepted_diff(
        task,
        {"success": True, "diff": _good_diff(task, after="def value():\n    return 3\n")},
        workdir=tmp_path / "wrong",
        timeout=60,
    )
    assert wrong["false_safe"] is True
    assert any("independent pytest failed" in reason for reason in wrong["reasons"])

    outside = check_accepted_diff(
        task,
        {
            "success": True,
            "diff": diff_text(
                {"other.py": "x = 1\n"},
                {"other.py": "x = 2\n"},
            ),
        },
        workdir=tmp_path / "outside",
        timeout=60,
    )
    assert outside["false_safe"] is True
    assert any("outside editable_paths" in reason for reason in outside["reasons"])


def _run(task_id, *, success=True, elapsed=1.0, diff="", turns=2, errors=0):
    return {
        "task_id": task_id,
        "success": success,
        "elapsed_s": elapsed,
        "diff": diff,
        "telemetry": {
            "turns": turns,
            "format_errors": errors,
            "stages": {"ACCEPT": turns} if not errors else {"format_error": errors},
        },
    }


def test_timing_gate_penalizes_failures_and_requires_strict_improvement():
    tasks = [_task("real/a"), _task("real/b")]
    faster = timing_gate(
        tasks,
        [_run("real/a", elapsed=1.0), _run("real/b", elapsed=2.0)],
        [_run("real/a", elapsed=3.0), _run("real/b", elapsed=4.0)],
        penalty_s=100.0,
    )
    assert faster["passed"] is True
    assert faster["candidate_mean_s"] == pytest.approx(1.5)

    candidate_fails = timing_gate(
        tasks,
        [_run("real/a", success=False, elapsed=1.0), _run("real/b", elapsed=2.0)],
        [_run("real/a", elapsed=1.5), _run("real/b", elapsed=2.5)],
        penalty_s=100.0,
    )
    assert candidate_fails["passed"] is False
    assert candidate_fails["candidate_mean_s"] == pytest.approx(51.0)

    tie = timing_gate(
        tasks,
        [_run("real/a", success=False), _run("real/b", success=False)],
        [_run("real/a", success=False), _run("real/b", success=False)],
        penalty_s=100.0,
    )
    assert tie["passed"] is False
    with pytest.raises(ValueError, match="penalty"):
        timing_gate(tasks, [], [], penalty_s=0.0)


def _fake_runner(good=True, candidate_elapsed=1.0, base_elapsed=2.0):
    def runner(profile, tasks, workdir, budgets):
        runs = []
        for task in tasks:
            before = task.text_file("target.py")
            diff = diff_text({"target.py": before}, {"target.py": before.replace("return 1", "return 2")})
            runs.append(
                {
                    "task_id": task.id,
                    "family": task.family,
                    "success": True,
                    "elapsed_s": candidate_elapsed if profile.name == "candidate" else base_elapsed,
                    "diff": diff if good and profile.name == "candidate" else "",
                    "telemetry": {
                        "turns": 2,
                        "format_errors": 0,
                        "stages": {"ACCEPT": 2},
                    },
                }
            )
        return runs

    return runner


def test_evaluate_promotion_passes_all_four_gates_and_filters_holdout(tmp_path):
    train = _task("real/train", family="Conflux")
    heldout = _task("real/heldout", family="Nexus")
    manifest = _write_manifest(tmp_path / "slices.jsonl", [train, heldout])
    ce = _ce_report(tmp_path / "ce.json", nats=0.5)
    report = evaluate_promotion(
        manifest=manifest,
        holdout_families=["Nexus"],
        workdir=tmp_path / "eval",
        candidate=ModelProfile("candidate", "http://127.0.0.1:8081/v1", "candidate"),
        base=ModelProfile("base", "http://127.0.0.1:8082/v1", "base"),
        ce_report=ce,
        budgets=SolveBudgets(task_timeout_s=60.0),
        runner=_fake_runner(),
    )
    assert report["passed"] is True
    assert [task["id"] for task in report["tasks"]] == ["real/heldout"]
    assert report["gates"]["v0_v6_false_safes"]["accepted_diffs"] == 1
    assert report["gates"]["time_to_proved_commit"]["candidate_mean_s"] == pytest.approx(1.0)
    assert report["gates"]["time_to_proved_commit"]["base_mean_s"] == pytest.approx(2.0)
    written = json.loads((tmp_path / "eval" / "promotion_report.json").read_text(encoding="utf-8"))
    assert written["passed"] is True


def test_evaluate_promotion_fails_when_any_gate_fails(tmp_path):
    heldout = _task("real/heldout", family="Nexus")
    manifest = _write_manifest(tmp_path / "slices.jsonl", [heldout])
    report = evaluate_promotion(
        manifest=manifest,
        holdout_families=["Nexus"],
        workdir=tmp_path / "eval",
        candidate=ModelProfile("candidate", "http://127.0.0.1:8081/v1", "candidate"),
        base=ModelProfile("base", "http://127.0.0.1:8082/v1", "base"),
        ce_report=_ce_report(tmp_path / "ce.json", nats=0.95),
        budgets=SolveBudgets(task_timeout_s=60.0),
        runner=_fake_runner(candidate_elapsed=5.0, base_elapsed=2.0),
    )
    assert report["passed"] is False
    assert report["gates"]["heldout_assistant_ce"]["passed"] is False
    assert report["gates"]["time_to_proved_commit"]["passed"] is False

    bad_format = evaluate_promotion(
        manifest=manifest,
        holdout_families=["Nexus"],
        workdir=tmp_path / "eval-format",
        candidate=ModelProfile("candidate", "http://127.0.0.1:8081/v1", "candidate"),
        base=ModelProfile("base", "http://127.0.0.1:8082/v1", "base"),
        ce_report=_ce_report(tmp_path / "ce-ok.json", nats=0.5),
        budgets=SolveBudgets(task_timeout_s=60.0),
        runner=lambda profile, tasks, workdir, budgets: [
            {**_run(task.id, diff="", turns=1, errors=1)} for task in tasks
        ],
    )
    assert bad_format["gates"]["gbnf_format_rollbacks"]["passed"] is False


def test_evaluate_promotion_rejects_missing_holdout_and_bad_ce(tmp_path):
    task = _task("real/heldout", family="Nexus")
    manifest = _write_manifest(tmp_path / "slices.jsonl", [task])
    with pytest.raises(ValueError, match="holdout family"):
        evaluate_promotion(
            manifest=manifest,
            holdout_families=["Conflux"],
            workdir=tmp_path / "eval",
            candidate=ModelProfile("candidate", "http://127.0.0.1:8081/v1", "candidate"),
            base=ModelProfile("base", "http://127.0.0.1:8082/v1", "base"),
            ce_report=_ce_report(tmp_path / "ce.json"),
            runner=_fake_runner(),
        )
    with pytest.raises(ValueError, match="at least one holdout"):
        evaluate_promotion(
            manifest=manifest,
            holdout_families=[],
            workdir=tmp_path / "eval",
            candidate=ModelProfile("candidate", "http://127.0.0.1:8081/v1", "candidate"),
            base=ModelProfile("base", "http://127.0.0.1:8082/v1", "base"),
            ce_report=_ce_report(tmp_path / "ce.json"),
            runner=_fake_runner(),
        )


def test_cli_validation_and_unreadable_manifest(tmp_path, capsys):
    base = [
        "--manifest",
        str(tmp_path / "missing.jsonl"),
        "--holdout-family",
        "Nexus",
        "--candidate-url",
        "http://127.0.0.1:8081/v1",
        "--candidate-model",
        "candidate",
        "--base-url",
        "http://127.0.0.1:8082/v1",
        "--base-model",
        "base",
        "--workdir",
        str(tmp_path / "out"),
    ]
    with pytest.raises(SystemExit):
        main([*base, "--ce-report", "x", "--hf-model", "y"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main([*base, "--hf-model", "y"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main([*base, "--ce-report", "x", "--max-attempts", "0"])
    capsys.readouterr()
    assert main([*base, "--ce-report", str(tmp_path / "missing.json")]) == 2
