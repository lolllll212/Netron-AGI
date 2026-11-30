"""No-network regressions for live race reservations, recovery and accounting."""

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from early_agi.bench.contracts import PatchRequest
from early_agi.bench.fixtures import builtin_fixtures, hard_stall_fixtures
from early_agi.bench.live_eval import BudgetRouter, run_live_evaluation
from early_agi.bench.metrics import live_rollbacks_avoided
from early_agi.bench.runner import ABBenchmark
from early_agi.llm.client import LLMUnavailable


def response(candidate):
    edits = [{"path": e.path, "content": e.content} for e in candidate.edits]
    return io.BytesIO(
        json.dumps(
            {
                "choices": [{"message": {"content": json.dumps({"edits": edits})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            }
        ).encode()
    )


def request():
    return PatchRequest(
        fixture_id="test",
        task="repair",
        attempt=1,
        orchestrator="repair",
        files={"a.py": "x = 1"},
        test_targets=(),
        allowed_paths=("a.py",),
    )


def test_all_concurrent_timeout_leases_release_but_unknown_usage_stays_budget_charged():
    barrier = threading.Barrier(2)

    def fail(_):
        barrier.wait(timeout=5)
        exc = LLMUnavailable("worker timeout")
        exc.uncertain_usage_attempts = 1
        raise exc

    client = SimpleNamespace(
        model="mock", timeout_s=1, max_retries=2, rate_limit_retries=0, requests_sent=2, propose=fail
    )
    router = BudgetRouter(client, client, token_budget=100000, k=4, max_tokens=64)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(router.propose, request()) for _ in range(2)]
        for future in futures:
            with pytest.raises(LLMUnavailable):
                future.result(timeout=10)
    telemetry = router.telemetry()
    assert telemetry["unresolved_token_reservations"] == 0
    assert router.in_flight == 0
    assert telemetry["unknown_usage_token_upper_bound"] > 0
    assert telemetry["token_reservations"] == telemetry["unknown_usage_token_upper_bound"]
    assert telemetry["provider_usage_complete"] is False
    # Only one uncertain attempt was charged per call, not all three allowed tries.
    # fixture id/orchestrator are sanitized by BudgetRouter; inspect using the
    # same normalized message shape, not the original prompt length.
    from dataclasses import replace

    clean = replace(request(), fixture_id="task", orchestrator="repair").messages()
    unit_bound = sum(len(m["content"].encode()) for m in clean) + 64 + 512
    assert telemetry["unknown_usage_token_upper_bound"] == 2 * unit_bound


def test_read_timeout_retry_has_jitter_backoff_and_real_failed_latency(tmp_path):
    fixture = builtin_fixtures()[0]
    clock = {"now": 0.0}
    sleeps = []

    class TimedOutRead(io.BytesIO):
        def read(self, *args, **kwargs):
            clock["now"] += 180
            raise TimeoutError("read timed out")

    def sleep(delay):
        sleeps.append(delay)
        clock["now"] += delay

    with (
        patch(
            "urllib.request.urlopen", side_effect=[TimedOutRead(), response(fixture.fix_candidate)]
        ) as send,
        patch("time.perf_counter", side_effect=lambda: clock["now"]),
        patch("time.monotonic", side_effect=lambda: clock["now"]),
        patch("time.sleep", side_effect=sleep),
        patch("random.uniform", return_value=0.125),
    ):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="fast",
            deep_model="deep",
            fixtures=[fixture],
            arms=["baseline"],
            passes=1,
            k=1,
            request_retries=1,
            checkpoint_path=tmp_path / "retried.json",
        )
    assert send.call_count == 2
    assert sleeps == [0.625]
    arm = report["arms"]["baseline"]
    assert arm["tasks"][0]["success"]
    assert arm["tasks"][0]["attempts"][0]["latency_ms"] >= 180625
    assert arm["unresolved_token_reservations"] == 0
    assert arm["unknown_usage_token_upper_bound"] > 0  # first attempt's billing is unknown

    clock["now"] = 0.0
    with (
        patch("urllib.request.urlopen", return_value=TimedOutRead()),
        patch("time.perf_counter", side_effect=lambda: clock["now"]),
    ):
        failed = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="fast",
            deep_model="deep",
            fixtures=[fixture],
            arms=["baseline"],
            passes=1,
            k=1,
        )
    attempt = failed["arms"]["baseline"]["tasks"][0]["attempts"][0]
    assert attempt["latency_ms"] == 180000
    assert attempt["cost"]["latency_ms"] == 180000
    assert failed["errors"][0]["latency_ms"] == 180000
    assert failed["arms"]["baseline"]["unresolved_token_reservations"] == 0


@pytest.mark.parametrize(
    "k,success,requests,fallback", [(6, False, 6, "blocked_turn_budget"), (7, True, 7, "sequential")]
)
def test_concurrent_timeout_falls_back_sequentially_only_within_budget(k, success, requests, fallback):
    fixture = hard_stall_fixtures()[0]
    deep_calls = 0
    lock = threading.Lock()

    def http(req, **kwargs):
        nonlocal deep_calls
        model = json.loads(req.data)["model"]
        if model == "deep":
            with lock:
                deep_calls += 1
                count = deep_calls
            task = json.loads(json.loads(req.data)["messages"][-1]["content"])["task"]
            if "boundary-invariant-first" in task:
                raise TimeoutError("concurrent branch timed out")
            if count <= 2 or "Coordinate strategy" in task:
                return response(fixture.candidates[0])
            return response(fixture.fix_candidate)
        return response(fixture.candidates[0])

    with patch("urllib.request.urlopen", side_effect=http) as send, patch("time.sleep"):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="fast",
            deep_model="deep",
            fixtures=[fixture],
            arms=["netron_race"],
            passes=1,
            k=k,
        )
    arm = report["arms"]["netron_race"]
    task = arm["tasks"][0]
    assert send.call_count == arm["requests_sent"] == requests
    assert task["success"] is success
    assert arm["races"] == 1
    assert arm["unresolved_token_reservations"] == 0
    race = next(a["race"] for a in task["attempts"] if "race" in a)
    assert race["sequential_fallback"] == fallback
    assert any(b["error"] == "LLMUnavailable" for b in race["branches"])
    if success:
        assert task["attempts"][-1]["attempt"] == 7
        assert not task["attempts"][-1]["rollback"]


def test_escaped_worker_exception_also_uses_sequential_fallback():
    fixture = hard_stall_fixtures()[0]
    original = ABBenchmark._run_router_attempt

    def worker(benchmark, **kwargs):
        if (
            threading.current_thread() is not threading.main_thread()
            and "boundary-invariant-first" in kwargs["request"].task
        ):
            raise LLMUnavailable("worker raised before router")
        return original(benchmark, **kwargs)

    deep_calls = 0

    def http(req, **kwargs):
        nonlocal deep_calls
        payload = json.loads(req.data)
        task = json.loads(payload["messages"][-1]["content"])["task"]
        if payload["model"] == "deep":
            deep_calls += 1
        candidate = (
            fixture.fix_candidate
            if payload["model"] == "deep" and deep_calls > 2 and "Coordinate strategy" not in task
            else fixture.candidates[0]
        )
        return response(candidate)

    with (
        patch.object(ABBenchmark, "_run_router_attempt", worker),
        patch("urllib.request.urlopen", side_effect=http),
        patch("time.sleep"),
    ):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="fast",
            deep_model="deep",
            fixtures=[fixture],
            arms=["netron_race"],
            passes=1,
            k=7,
        )
    arm = report["arms"]["netron_race"]
    assert arm["tasks"][0]["success"]
    assert arm["requests_sent"] == 6
    assert arm["races"] == 1
    assert arm["unresolved_token_reservations"] == 0


def test_winning_race_flag_is_not_polluted_by_losing_branches():
    fixture = hard_stall_fixtures()[0]

    def http(req, **kwargs):
        task = json.loads(json.loads(req.data)["messages"][-1]["content"])["task"]
        candidate = fixture.fix_candidate if "boundary-invariant-first" in task else fixture.candidates[0]
        return response(candidate)

    with patch("urllib.request.urlopen", side_effect=http), patch("time.sleep"):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="fast",
            deep_model="deep",
            fixtures=[fixture],
            arms=["netron_race"],
            passes=1,
            k=6,
        )
    arm = report["arms"]["netron_race"]
    task = arm["tasks"][0]
    winner = next(a for a in task["attempts"] if "race" in a)
    assert winner["passed"] and not winner["rollback"]
    assert winner["pruned_branches"] == 1
    assert sum(b["rollback"] for b in winner["race"]["branches"]) == 1
    assert arm["rollbacks"] == task["rollbacks"] == 5  # four sequential failures + one loser


def test_partial_and_mismatched_arm_deltas_are_null():
    tasks = [{"task_index": i, "fixture_id": str(i), "first_seen": True} for i in range(2)]
    baseline = {
        "status": "completed",
        "completed_tasks": 2,
        "planned_tasks": 2,
        "tasks": tasks,
        "rollbacks": 4,
    }
    full = {**baseline, "rollbacks": 1}
    assert live_rollbacks_avoided(baseline, full) == 3
    assert (
        live_rollbacks_avoided(
            baseline, {**full, "status": "transport_failed", "tasks": tasks[:1], "completed_tasks": 1}
        )
        is None
    )
    assert live_rollbacks_avoided(baseline, {**full, "tasks": list(reversed(tasks))}) is None
    assert live_rollbacks_avoided(None, full) is None
