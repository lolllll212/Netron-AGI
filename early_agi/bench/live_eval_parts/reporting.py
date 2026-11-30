"""Opt-in, budgeted external-grader evaluation. Never run implicitly by pytest.

Usage: python -m early_agi.bench.live_eval --help
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Any

from ...llm.client import OpenAICompatibleClient
from ...llm.pacing import RequestPacer
from ..escalation import StallTracker
from ..fixtures import perturb_fixture
from ..live_memory import mera_path
from ..live_monitor import LiveMonitor, checkpoint
from ..metrics import LIVE_SCORING, live_efficiency_summary, live_rollbacks_avoided
from ..records import ArmState
from ..routers import OpenAICompatiblePatchRouter
from .execution import LiveArm
from .helpers import BudgetRouter, evaluation_pack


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
                        from ..gates import write_workspace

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
