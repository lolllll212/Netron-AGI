"""Opt-in, budgeted external-grader evaluation. Never run implicitly by pytest.

Usage: python -m early_agi.bench.live_eval --help
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..live_monitor import stderr_progress
from .reporting import run_live_evaluation


def main(argv=None, *, run=None):
    run = run or run_live_evaluation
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
    report = run(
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
