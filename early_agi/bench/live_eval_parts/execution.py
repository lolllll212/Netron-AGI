"""Opt-in, budgeted external-grader evaluation. Never run implicitly by pytest.

Usage: python -m early_agi.bench.live_eval --help
"""

from __future__ import annotations

import shutil
import time
import uuid
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ...core.cold_sink import ColdSink
from ...core.governor import CognitiveStepCost
from ...core.race_parts.racer import run_live_branch_race
from ...llm.client import LLMUnavailable
from ...memory.mera_graph import MeraGraph
from ...memory.reflex import ReflexLibrary
from ..escalation import DeepTierStallTracker, StallTracker
from ..gates import apply_edits
from ..live_memory import archive_race, mera_path, structural_signature
from ..metrics import score_live_task
from ..records import AttemptExecution
from ..runner import ABBenchmark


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
