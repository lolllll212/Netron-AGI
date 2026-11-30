"""Opt-in, budgeted external-grader evaluation. Never run implicitly by pytest.

Usage: python -m early_agi.bench.live_eval --help
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
import urllib.error
import uuid
from dataclasses import replace
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Any

from ..core.cold_sink import ColdSink
from ..core.governor import CognitiveStepCost
from ..core.race_parts.racer import run_live_branch_race
from ..llm.client import LLMError, LLMUnavailable, OpenAICompatibleClient
from ..llm.pacing import RequestPacer
from ..memory.mera_graph import MeraGraph
from ..memory.reflex import ReflexLibrary
from .escalation import DeepTierStallTracker, StallTracker
from .fixtures import builtin_fixtures, hard_stall_fixtures, perturb_fixture, tangled_fixtures
from .gates import apply_edits
from .live_memory import archive_race, mera_path, structural_signature
from .live_monitor import LiveMonitor, checkpoint, stderr_progress
from .metrics import LIVE_SCORING, live_efficiency_summary, live_rollbacks_avoided, score_live_task
from .records import ArmState, AttemptExecution
from .routers import OpenAICompatiblePatchRouter
from .runner import ABBenchmark


def evaluation_pack():
    """Eight isolated multi-file tasks; candidates/hints never enter live prompts."""
    return tuple(
        {f.id: f for f in (*builtin_fixtures(), *tangled_fixtures(), *hard_stall_fixtures())}.values()
    )


class BudgetRouter:
    """Coordinator-shared token/turn reservations, including parallel requests.

    UTF-8 bytes conservatively bound input tokens for byte-based model tokenizers.
    Release active reservations in finally. Track uncertain provider consumption
    separately as a conservative budget charge, never as an in-flight lease.
    This is a local safety bound, not a dollar/billing guarantee.
    """

    offline = False
    name = "budgeted_openai_compatible"

    def __init__(self, fast, deep, *, token_budget: int, k: int, max_tokens: int, monitor=None):
        self.fast, self.deep = fast, deep
        self.monitor = monitor or LiveMonitor(api_key="")
        self.budget_exhausted = False
        self.token_budget, self.k, self.max_tokens = token_budget, k, max_tokens
        self.reserved = 0
        self.spent = 0
        self.in_flight = 0
        self.unknown_usage_upper_bound = 0
        self.turns = 0
        self._lock = threading.Lock()

    def begin_task(self):
        self.turns = 0

    def propose(self, request):
        # No fixture identity, canned hints, hidden tests, or candidate labels.
        clean = replace(
            request,
            fixture_id="task",
            files={p: text for p, text in request.files.items() if p in request.allowed_paths},
            active_constraints=(),
            orchestrator="repair",
        )
        bound = sum(len(m["content"].encode("utf-8")) for m in clean.messages()) + self.max_tokens + 512
        # Include worst-case retry reservations: failures may have consumed usage
        # even if an upstream 5xx obscures the successful provider response.
        unit_bound = bound
        bound *= 1 + max(self.fast.max_retries, self.deep.max_retries)
        with self._lock:
            if self.monitor.stopped:
                raise RuntimeError("transport circuit open; no further requests")
            if self.turns >= self.k:
                raise RuntimeError("task turn budget exhausted")
            if self.reserved + bound > self.token_budget:
                self.budget_exhausted = True
                self.monitor.emit("token_budget_exhausted", reserved=self.reserved, next_reservation=bound)
                raise RuntimeError("arm token reservation budget exhausted")
            self.turns += 1
            self.reserved += bound
            self.in_flight += bound
        client = self.deep if request.orchestrator == "reframe" else self.fast
        reply = None
        failure = None
        started = time.perf_counter()
        try:
            with self.monitor.waiting(model=client.model, timeout=client.timeout_s):
                reply = client.propose(clean)
            self.monitor.success()
            self.monitor.emit("grading_start", tokens=reply.tokens)
            if reply.raw.get("candidate_schema_error"):
                self.monitor.emit("candidate_schema_rejected", reason=reply.raw["candidate_schema_error"])
            return reply
        except BaseException as exc:
            failure = exc
            if not isinstance(exc, Exception):
                raise
            transport = isinstance(exc, (LLMUnavailable, OSError, HTTPException, urllib.error.URLError)) or (
                isinstance(exc, LLMError) and "returned HTTP" in str(exc)
            )
            self.monitor.failure(exc, transport=transport, latency_ms=(time.perf_counter() - started) * 1000)
            raise
        finally:
            # Always close the local lease, including interrupts and worker
            # timeouts. Unknown server-side consumption stays budget-charged in
            # a separate account; release is NOT evidence of zero billing.
            with self._lock:
                self.in_flight -= bound
                self.reserved -= bound
                if reply is not None:
                    self.spent += reply.tokens
                    self.reserved += reply.tokens
                    unknown = min(bound, unit_bound * int(reply.raw.get("uncertain_usage_attempts", 0)))
                else:
                    attempts = getattr(failure, "uncertain_usage_attempts", None)
                    unknown = bound if attempts is None else min(bound, unit_bound * attempts)
                self.unknown_usage_upper_bound += unknown
                self.reserved += unknown

    def telemetry(self):
        with self._lock:
            return {
                "tokens": self.spent,
                "token_reservations": self.reserved,
                "unresolved_token_reservations": self.in_flight,
                "unknown_usage_token_upper_bound": self.unknown_usage_upper_bound,
                "provider_usage_complete": self.unknown_usage_upper_bound == 0,
                "rate_limit_retries": self.fast.rate_limit_retries + self.deep.rate_limit_retries,
                "requests_sent": self.fast.requests_sent + self.deep.requests_sent,
            }


def _live_attempt(benchmark, **kwargs):
    """Keep the offline runner unchanged; errors get observed live elapsed time."""
    started = time.perf_counter()
    result = benchmark._run_router_attempt(**kwargs)
    if result.record.error:
        elapsed = (time.perf_counter() - started) * 1000
        result = replace(
            result,
            record=replace(
                result.record, latency_ms=elapsed, cost={**result.record.cost, "latency_ms": elapsed}
            ),
        )
    return result


class LiveArm(ABBenchmark):
    """Existing Gauge/reflex path, with optional stalled sandbox speculation."""

    def __init__(self, *, mode, max_workers=2, lineage_path=None, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode
        self.lineage_path = lineage_path
        if lineage_path is not None:
            # Arm-isolated, durable memory: no cross-arm/cross-evaluation leakage.
            self.reflex_graph.close()
            self.sink.close()
            self.memory_path = str(Path(lineage_path).with_suffix("")) + f".{mode}.{uuid.uuid4().hex}.sqlite3"
            self.sink = ColdSink(self.memory_path)
            self.reflex_graph = MeraGraph(self.sink, mera_path(self.memory_path), backend=self.backend)
            self.reflexes = ReflexLibrary(self.reflex_graph)
        else:
            self.memory_path = None
        self.verified_modules = ()
        self.tiers = DeepTierStallTracker()
        self.guidance = None
        self.guidance_used = False
        self.max_workers = min(2, max(1, max_workers))
        self.races = 0
        self.rollback_events = 0
        self.task_races = []
        self._task_rollback_start = 0
        self._sequential_only = False
        self.recall_streak = 0
        self.tracker = StallTracker()

    def _run_task(self, **kwargs):
        budget = self.k
        self.task_races = []
        self._task_rollback_start = self.rollback_events
        self._sequential_only = False
        self.tiers = DeepTierStallTracker()
        signature = structural_signature(self.reflex_graph, kwargs["root"])
        self.guidance_matches = (
            self.reflex_graph.rank_analogies(signature)
            if self.mode != "baseline" and not kwargs["first_seen"]
            else []
        )
        best = self.guidance_matches[0] if self.guidance_matches else None
        tied = [match for match in self.guidance_matches if best.similarity - match.similarity <= 1e-6]
        self.guidance_ambiguous = len(tied) > 1
        self.guidance = best if not self.guidance_ambiguous else None
        self.guidance_used = False
        self.verified_modules = ()
        try:
            task = super()._run_task(**kwargs)
            if task.success and kwargs["first_seen"] and self.mode != "baseline":
                self.reflex_graph.register_analogy(
                    kwargs["fixture"].id,
                    signature,
                    f"A verified repair required joint changes in {len(self.verified_modules)} modules "
                    f"({', '.join(self.verified_modules)}). Trace authoritative state and projections together; "
                    "re-derive renamed symbols and boundary values, then verify all gates.",
                    {"source_fixture": kwargs["fixture"].id, "signature_encoder": "live_ast_shape_v2"},
                )
            return task
        finally:
            self.k = budget

    def _run_reflex_attempt(self, **kwargs):
        result = super()._run_reflex_attempt(**kwargs)
        self.rollback_events += int(result.record.rollback)
        return result

    def _request(self, **kwargs):
        request = super()._request(**kwargs)
        return replace(
            request,
            orchestrator=(
                "reframe" if self.mode != "baseline" and self.tiers.escalated else request.orchestrator
            ),
            active_constraints=(),
            task=request.task
            + (
                "\nStructural memory guidance (not a patch): " + self.guidance.strategy_hint
                if self.guidance
                else ""
            ),
            files={p: text for p, text in request.files.items() if p in request.allowed_paths},
        )

    def _run_router_attempt(self, **kwargs):
        self.guidance_used = self.guidance_used or self.guidance is not None
        started = time.perf_counter()
        result = super()._run_router_attempt(**kwargs)
        if result.record.error:
            elapsed = (time.perf_counter() - started) * 1000
            result = replace(
                result,
                record=replace(
                    result.record, latency_ms=elapsed, cost={**result.record.cost, "latency_ms": elapsed}
                ),
            )
        result = replace(
            result, record=replace(result.record, attempt=max(kwargs["request"].attempt, self.router.turns))
        )
        record = result.record
        if record.passed:
            self.verified_modules = tuple(e.path for e in result.edits)
        if self.router.monitor.stopped or self.router.budget_exhausted:
            self.k = kwargs["request"].attempt
        self.router.monitor.emit("grading_complete", passed=record.passed, error=record.error or "none")
        self.rollback_events += int(record.rollback)
        deep_stalled = self.tiers.observe(record, deep=kwargs["request"].orchestrator == "reframe")
        self.recall_streak = int(self.tiers.escalated)
        remaining = self.k - self.router.turns
        if self.mode != "netron_race" or self._sequential_only or not deep_stalled or remaining < 2:
            return result
        self.races += 1
        request, fixture, root = kwargs["request"], kwargs["fixture"], kwargs["root"]
        with TemporaryDirectory(prefix="netron-live-race-") as tmp:

            def candidate(index):
                branch = Path(tmp) / str(index)
                shutil.copytree(root, branch, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
                worker = ABBenchmark(
                    router=self.router, fixtures=[fixture], k=self.k, timeout_s=self.timeout_s
                )
                try:
                    # Both candidates use the deep model and identical source,
                    # but distinct coordinate strategies; never a golden patch.
                    branch_request = replace(
                        request,
                        attempt=request.attempt + index + 1,
                        orchestrator="reframe",
                        failure_constraints=tuple(
                            dict.fromkeys(
                                c.strip()
                                for c in (*request.failure_constraints, *record.constraints)
                                if c.strip()
                            )
                        ),
                        task=request.task
                        + "\nCoordinate strategy: "
                        + (
                            "authoritative-state-first; trace mutations before projections"
                            if index == 0
                            else "boundary-invariant-first; reason backward from failing assertions"
                        ),
                    )
                    return _live_attempt(
                        worker,
                        request=branch_request,
                        arm_name="netron",
                        task_index=kwargs["task_index"],
                        fixture=fixture,
                        root=branch,
                    )
                finally:
                    worker.close()

            def timed_candidate(index):
                started = time.perf_counter()
                try:
                    return candidate(index)
                except (LLMUnavailable, TimeoutError) as exc:
                    exc.latency_ms = (time.perf_counter() - started) * 1000
                    raise

            def unavailable(exc):
                elapsed = float(getattr(exc, "latency_ms", 0))
                self.router.monitor.failure(exc, transport=True, latency_ms=elapsed)
                error = self._error_record(
                    attempt=request.attempt,
                    arm_name="netron",
                    fixture=fixture,
                    reason=type(exc).__name__,
                    rollback=False,
                )
                error = replace(error, latency_ms=elapsed, cost={**error.cost, "latency_ms": elapsed})
                return AttemptExecution(error, (), {})

            outcomes = run_live_branch_race(
                timed_candidate, branch_count=2, max_workers=self.max_workers, on_unavailable=unavailable
            )
            green = [outcome for outcome in outcomes if outcome.record.passed]
            winner = max(green, key=lambda o: (o.record.eta_cog, -o.record.tokens)) if green else result
            if green:
                apply_edits(root, winner.edits, allowed_paths=fixture.editable_paths)
                self.verified_modules = tuple(e.path for e in winner.edits)
            self.rollback_events += sum(int(o.record.rollback) for o in outcomes)
            unavailable = any(o.record.error in {"LLMUnavailable", "TimeoutError"} for o in outcomes)
            fallback = "not_needed"
            if unavailable:
                self._sequential_only = True
                fallback = (
                    "not_needed_green_winner"
                    if green
                    else "blocked_circuit"
                    if self.router.monitor.stopped
                    else "blocked_turn_budget"
                    if self.router.turns >= self.k
                    else "blocked_token_budget"
                    if self.router.budget_exhausted
                    else "sequential"
                )
                self.router.monitor.emit("race_sequential_fallback", status=fallback)
            # A failed speculative batch may have consumed all remaining turns.
            # Do not create fictitious extra attempts after that point.
            if self.router.turns >= self.k or self.router.monitor.stopped or self.router.budget_exhausted:
                self.k = request.attempt
            all_records = [record, *(o.record for o in outcomes)]
            cost = CognitiveStepCost(
                discarded_tokens=sum(r.tokens for r in all_records),
                tool_cost=sum(float(r.cost.get("tool_cost", 0)) for r in all_records),
                pruned_branches=len(outcomes) - int(bool(green)),
                latency_ms=sum(r.latency_ms for r in all_records),
            )
            combined = replace(
                winner.record,
                attempt=self.router.turns,
                cost=cost.as_dict(),
                eta_cog=winner.record.verified_drop_bits / max(1e-9, cost.weighted()) if green else 0.0,
                tokens=record.tokens + sum(o.record.tokens for o in outcomes),
                prompt_tokens=record.prompt_tokens + sum(o.record.prompt_tokens for o in outcomes),
                completion_tokens=record.completion_tokens
                + sum(o.record.completion_tokens for o in outcomes),
                rollback=False if green else any(r.rollback for r in all_records),
                latency_ms=sum(r.latency_ms for r in all_records),
            )
            branches = [
                {
                    "index": index,
                    "model": self.router.deep.model,
                    "strategy": "authoritative_state" if index == 0 else "boundary_invariant",
                    **outcome.record.as_dict(),
                    "constraints": [c.strip() for c in outcome.record.constraints if c.strip()],
                }
                for index, outcome in enumerate(outcomes)
            ]
            lineage = (
                archive_race(
                    self.lineage_path,
                    run_id=str(uuid.uuid4()),
                    branches=[
                        {**branch, "edits": [{"path": e.path, "content": e.content} for e in outcome.edits]}
                        for branch, outcome in zip(branches, outcomes, strict=True)
                    ],
                    winner=outcomes.index(winner) if green else None,
                    trigger=record.as_dict(),
                )
                if self.lineage_path
                else None
            )
            self.task_races.append(
                {
                    "attempt": combined.attempt,
                    "trigger_attempt": record.as_dict(),
                    "trigger_tier": "deep",
                    "policy": "deep_sequential_then_stall_race_v1",
                    "winner_branch": outcomes.index(winner) if green else None,
                    "pruned_branches": len(outcomes) - int(bool(green)),
                    "sequential_fallback": fallback,
                    "branches": branches,
                    "lineage": lineage,
                }
            )
            return AttemptExecution(combined, winner.edits, winner.before)

    def serialize_task(self, task):
        detail = task.as_dict()
        detail["rollbacks"] = self.rollback_events - self._task_rollback_start
        for attempt in detail["attempts"]:
            race = next((event for event in self.task_races if event["attempt"] == attempt["attempt"]), None)
            if race is not None:
                attempt["race"] = race
                attempt["pruned_branches"] = race["pruned_branches"]
        detail = score_live_task(detail)
        detail["structural_guidance"] = self.guidance.as_dict() if self.guidance_used else None
        detail["structural_guidance_ambiguous"] = self.guidance_ambiguous
        detail["structural_guidance_candidates"] = [m.as_dict() for m in self.guidance_matches]
        return detail


def run_live_evaluation(
    *,
    endpoint,
    api_key,
    model,
    deep_model,
    k=4,
    max_tokens=2048,
    token_budget=200000,
    rpm_limit=40,
    max_workers=2,
    verify_models=False,
    timeout=180,
    fixtures=None,
    task_limit=None,
    passes=2,
    arms=("baseline", "netron_plastic", "netron_race"),
    request_retries=0,
    transport_failure_limit=2,
    progress=None,
    checkpoint_path=None,
    pass2_mode="exact",
    lineage_path=None,
) -> dict[str, Any]:
    if min(k, max_tokens, token_budget, max_workers, timeout) < 1 or request_retries < 0:
        raise ValueError("budgets/timeouts must be positive and retries nonnegative")
    if passes not in (1, 2) or (task_limit is not None and task_limit < 1):
        raise ValueError("passes must be 1 or 2 and task_limit positive")
    if not arms or len(set(arms)) != len(arms) or set(arms) - {"baseline", "netron_plastic", "netron_race"}:
        raise ValueError("select distinct valid evaluation arms")
    if pass2_mode not in {"exact", "perturbed"}:
        raise ValueError("pass2_mode must be exact or perturbed")
    # Persist even when the caller does not request a ledger checkpoint.
    lineage_path = Path(
        lineage_path
        or (
            str(checkpoint_path) + ".lineage.sqlite3"
            if checkpoint_path
            else Path(mkdtemp(prefix="netron-live-lineage-")) / "sink.sqlite3"
        )
    )
    lineage_path = lineage_path.resolve()
    monitor = LiveMonitor(api_key=api_key, progress=progress, failure_limit=transport_failure_limit)
    pacer = RequestPacer(rpm_limit)
    pack = tuple(fixtures or evaluation_pack())[:task_limit]
    report = {
        "schema_version": 3,
        "evaluation_policy": "deep_sequential_then_stall_race_v1",
        "perturbation_version": "alpha_equivalent_v2" if pass2_mode == "perturbed" else None,
        "scoring": LIVE_SCORING,
        "offline": False,
        "status": "running",
        "valid_comparison": False,
        "endpoint": endpoint,
        "models": {"executor": model, "reframer": deep_model},
        "budgets": {
            "k": k,
            "max_tokens": max_tokens,
            "tokens_per_arm": token_budget,
            "rpm_limit": rpm_limit,
            "max_workers": min(2, max_workers),
            "timeout_s": timeout,
            "request_retries": request_retries,
        },
        "plan": {
            "tasks": [f.id for f in pack],
            "passes": passes,
            "pass2_mode": pass2_mode,
            "arms": list(arms),
        },
        "lineage_path": str(lineage_path.resolve()),
        "arms": {},
        "errors": monitor.errors,
    }
    active = None
    router = benchmark = None
    records = []

    def snapshot(status):
        if active is None:
            return
        first, second = records[: len(pack)], records[len(pack) :]
        report["arms"][active] = {
            **router.telemetry(),
            "status": status,
            "tasks": list(records),
            "completed_tasks": len(records),
            "planned_tasks": len(pack) * passes,
            "races": benchmark.races,
            "memory_sink_path": benchmark.memory_path,
            "memory_mera_path": str(mera_path(benchmark.memory_path)) if benchmark.memory_path else None,
            "solve_rate": sum(r["success"] for r in first) / max(1, len(first)),
            **live_efficiency_summary(records),
            "rollbacks": benchmark.rollback_events,
            "second_pass_reflex_hits": sum(r["reflex_hit"] for r in second),
            "second_pass_mode": pass2_mode,
            "exact_repeat_reflex_hits": sum(r["reflex_hit"] for r in second)
            if pass2_mode == "exact"
            else None,
            "perturbed_solve_rate": (
                sum(r["success"] for r in second) / len(second)
                if pass2_mode == "perturbed" and second
                else None
            ),
            "perturbed_guidance_tasks": (
                sum(r.get("structural_guidance") is not None for r in second)
                if pass2_mode == "perturbed"
                else None
            ),
        }

    try:
        checkpoint(checkpoint_path, report)
        if verify_models:
            monitor.emit("model_preflight_start", timeout_s=timeout)
            with monitor.waiting(model="model-discovery", timeout=timeout):
                OpenAICompatibleClient(
                    model, base_url=endpoint, api_key=api_key, pacer=pacer, timeout=timeout
                ).verify_models([model, deep_model])
            monitor.emit("model_preflight_complete")
        for mode in arms:
            active, records = mode, []
            monitor.emit("arm_start", arm=mode)

            def transport(name):
                return OpenAICompatiblePatchRouter(
                    base_url=endpoint,
                    model=name,
                    api_key=api_key,
                    timeout_s=timeout,
                    enabled=True,
                    max_tokens=max_tokens,
                    pacer=pacer,
                    max_retries=request_retries,
                    progress=monitor.emit,
                )

            router = BudgetRouter(
                transport(model),
                transport(deep_model),
                token_budget=token_budget,
                k=k,
                max_tokens=max_tokens,
                monitor=monitor,
            )
            benchmark = LiveArm(
                mode=mode,
                lineage_path=lineage_path,
                max_workers=max_workers,
                router=router,
                fixtures=pack,
                sequential_tasks=len(pack) * passes,
                k=k,
                timeout_s=timeout,
            )
            state = ArmState("plain_retry" if mode == "baseline" else "netron")
            try:
                with TemporaryDirectory(prefix="netron-live-eval-") as tmp:
                    for index in range(len(pack) * passes):
                        fixture = pack[index % len(pack)]
                        if index >= len(pack) and pass2_mode == "perturbed":
                            fixture = perturb_fixture(fixture)
                        root = Path(tmp) / str(index)
                        from .gates import write_workspace

                        write_workspace(fixture, root)
                        router.begin_task()
                        benchmark.recall_streak, benchmark.tracker = 0, StallTracker()
                        report["current_task"] = {"arm": mode, "index": index + 1, "fixture": fixture.id}
                        snapshot("running")
                        checkpoint(checkpoint_path, report)
                        monitor.emit(
                            "task_start",
                            arm=mode,
                            task=index + 1,
                            total=len(pack) * passes,
                            fixture=fixture.id,
                            pass_number=index // len(pack) + 1,
                        )
                        task = benchmark._run_task(
                            arm_name=state.name,
                            state=state,
                            task_index=index + 1,
                            fixture=replace(fixture, probe_hint=""),
                            root=root,
                            first_seen=index < len(pack),
                        )
                        detail = benchmark.serialize_task(task)
                        detail["regime"] = (
                            "cold_start"
                            if index < len(pack)
                            else "exact_repeat"
                            if pass2_mode == "exact"
                            else "perturbed_transfer_trial"
                        )
                        records.append(detail)
                        monitor.emit(
                            "task_complete", success=task.success, tokens=task.tokens, reflex=task.reflex_hit
                        )
                        status = (
                            "transport_failed"
                            if monitor.stopped
                            else "budget_exhausted"
                            if router.budget_exhausted
                            else "running"
                        )
                        snapshot(status)
                        report.pop("current_task", None)
                        checkpoint(checkpoint_path, report)
                        if monitor.stopped or router.budget_exhausted:
                            break
                if monitor.stopped:
                    report["status"] = "transport_failed"
                    break  # Do not repeat the same outage in the remaining arms.
                snapshot("budget_exhausted" if router.budget_exhausted else "completed")
            finally:
                benchmark.close()
            checkpoint(checkpoint_path, report)
        if report["status"] == "running":
            report["status"] = (
                "completed"
                if all(a["status"] == "completed" for a in report["arms"].values())
                else "budget_exhausted"
            )
    except KeyboardInterrupt:
        snapshot("interrupted")
        report["status"] = "interrupted"
        monitor.emit("interrupted", message="completed tasks preserved; in-flight usage may be unknown")
    except Exception as exc:
        monitor.failure(exc)
        snapshot("failed")
        report["status"] = "failed"
    finally:
        if benchmark is not None:
            benchmark.close()
        report["valid_comparison"] = report["status"] == "completed" and len(arms) == 3 and not monitor.errors
        baseline = report["arms"].get("baseline")
        for arm in report["arms"].values():
            arm["rollbacks_avoided"] = live_rollbacks_avoided(baseline, arm)
        checkpoint(checkpoint_path, report)
        monitor.emit("evaluation_end", status=report["status"], checkpoint=checkpoint_path)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-live", action="store_true", required=True)
    parser.add_argument(
        "--endpoint", default=os.getenv("OPENAI_BASE_URL", "https://integrate.api.nvidia.com/v1")
    )
    parser.add_argument("--api-key-env", default="NVIDIA_API_KEY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--deep-model", required=True)
    parser.add_argument("--verify-models", action="store_true")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--token-budget", type=int, default=200000)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--rpm-limit", type=float, default=40)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--task-limit", type=int)
    parser.add_argument("--pass2-mode", choices=["exact", "perturbed"], default="exact")
    parser.add_argument("--lineage-path", type=Path)
    parser.add_argument("--passes", type=int, choices=[1, 2], default=2)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=["baseline", "netron_plastic", "netron_race"],
        default=["baseline", "netron_plastic", "netron_race"],
    )
    parser.add_argument("--request-retries", type=int, default=0)
    parser.add_argument("--transport-failure-limit", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    key = os.getenv(args.api_key_env, "")
    if not key:
        parser.error(f"set {args.api_key_env} locally; never put credentials in reports")
    report = run_live_evaluation(
        endpoint=args.endpoint,
        api_key=key,
        model=args.model,
        deep_model=args.deep_model,
        k=1 if args.smoke else args.k,
        max_tokens=args.max_tokens,
        token_budget=args.token_budget,
        max_workers=args.max_workers,
        rpm_limit=args.rpm_limit,
        verify_models=args.verify_models,
        timeout=args.timeout,
        task_limit=1 if args.smoke else args.task_limit,
        passes=1 if args.smoke else args.passes,
        pass2_mode=args.pass2_mode,
        lineage_path=args.lineage_path,
        arms=["baseline"] if args.smoke else args.arms,
        request_retries=args.request_retries,
        transport_failure_limit=args.transport_failure_limit,
        progress=stderr_progress,
        checkpoint_path=args.output,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["status"] == "completed" else 130 if report["status"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
