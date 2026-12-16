#!/usr/bin/env python3
"""Dry-run Track A slice manifests before spending any LLM or GPU budget.

Every manifest entry is loaded through the real-slice loader, materialized in an
isolated temporary workspace, and its declared test targets are run with the
same pytest invocation the solver uses.  A slice is valid only when the
baseline fails as expected: pytest exits 1, at least one declared test target
failed, and there was no collection, usage, internal, or no-tests result.

The holdout family is checked by loading the manifest twice: once with
``include_holdout_tasks=True`` to validate every slice, and once with the normal
holdout exclusion to prove the family really is filtered out of harvest.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.harvest_training_data import (  # noqa: E402
    HarvestTask,
    _materialize_task,
    load_real_tasks,
)

from early_agi.bench.contracts import is_safe_relative  # noqa: E402

VALIDATION_SCHEMA = 1
_FORBIDDEN_OUTPUT = {
    "collection error": re.compile(r"(?i)\bERROR collecting\b|\bERRORS\b"),
    "internal error": re.compile(r"INTERNALERROR"),
    "usage error": re.compile(r"(?m)^usage: pytest\b|unrecognized arguments:"),
    "no tests": re.compile(r"(?i)no tests ran|collected 0 items"),
}
_ERROR_COUNT = re.compile(r"(?m)(?:^|,\s*)(\d+)\s+errors?\b")
_FAILED_COUNT = re.compile(r"\b(\d+)\s+failed\b")
_FAILED_LINE = re.compile(r"(?m)^FAILED\s+(\S+)")


def _tail(value: str, limit: int = 4000) -> str:
    return (value or "")[-limit:]


def _normalize(path: str) -> str:
    return path.replace("\\", "/")


def _structural_errors(task: HarvestTask) -> list[str]:
    errors: list[str] = []
    if not task.editable_paths:
        errors.append("editable_paths must be non-empty")
    if not task.test_targets:
        errors.append("test_targets must be non-empty")
    files = task.file_map
    for label, paths in (("editable", task.editable_paths), ("test", task.test_targets)):
        for raw_path in paths:
            path = _normalize(str(raw_path))
            if not is_safe_relative(path):
                errors.append(f"{label} path is unsafe: {raw_path!r}")
                continue
            if path not in files:
                errors.append(f"{label} path is missing from workspace: {path}")
                continue
            if label == "test" and not path.endswith(".py"):
                errors.append(f"test target is not a Python file: {path}")
    return errors


def _check_pytest_result(
    returncode: int | None,
    stdout: str,
    stderr: str,
    test_targets: Sequence[str],
) -> tuple[bool, list[str], str | None]:
    """Return (valid, failed_tests, reason) for one baseline pytest run."""

    if returncode is None:
        return False, [], "pytest timed out"
    combined = f"{stdout}\n{stderr}"
    for label, pattern in _FORBIDDEN_OUTPUT.items():
        if pattern.search(combined):
            return False, [], f"{label} in pytest output"
    if returncode != 1:
        return False, [], f"pytest exit code {returncode}, expected 1 (test failures)"
    tail = "\n".join(combined.splitlines()[-25:])
    error_match = _ERROR_COUNT.search(tail)
    if error_match and int(error_match.group(1)) > 0:
        return False, [], "pytest reported setup/collection errors"
    failed_match = _FAILED_COUNT.search(tail)
    if failed_match is None or int(failed_match.group(1)) < 1:
        return False, [], "pytest exit code 1 without a failed-test summary"
    failed = [_normalize(match.group(1)) for match in _FAILED_LINE.finditer(combined)]
    targets = [_normalize(str(target)) for target in test_targets]
    reproduced = any(
        target == failed_name or failed_name.startswith(f"{target}::")
        for target in targets
        for failed_name in failed
    )
    if not reproduced:
        return False, failed, "no declared test target appears in the FAILED summary"
    return True, failed, None


def _run_slice(task: HarvestTask, workspace: Path, *, timeout: float) -> dict[str, Any]:
    started = time.perf_counter()
    command = [
        sys.executable,
        "-P",
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "-p",
        "no:debugging",
        *task.test_targets,
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        returncode = completed.returncode
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
    except subprocess.TimeoutExpired as exc:
        returncode = None
        stdout = (
            exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        )
    valid, failed, reason = _check_pytest_result(
        returncode,
        stdout,
        stderr,
        task.test_targets,
    )
    return {
        "id": task.id.removeprefix("real/"),
        "family": task.family,
        "editable_paths": list(task.editable_paths),
        "test_targets": list(task.test_targets),
        "command": command,
        "returncode": returncode,
        "valid": valid,
        "failed_tests": failed,
        "reason": reason,
        "duration_s": round(time.perf_counter() - started, 3),
        "stdout_tail": _tail(stdout),
        "stderr_tail": _tail(stderr),
    }


def _holdout_check(
    manifest: str | Path,
    all_tasks: Sequence[HarvestTask],
    holdout_families: Sequence[str],
) -> tuple[dict[str, Any], list[str]]:
    families = {str(name).strip().lower() for name in holdout_families if str(name).strip()}
    if not families:
        return {"checked": False, "ok": True}, []

    expected = {task.id.removeprefix("real/") for task in all_tasks if task.family.lower() in families}
    filtered, stats, held_out_ids = load_real_tasks(
        manifest,
        holdout_families=holdout_families,
    )
    filtered_ids = {task.id.removeprefix("real/") for task in filtered}
    all_ids = {task.id.removeprefix("real/") for task in all_tasks}
    excluded = all_ids - filtered_ids
    errors: list[str] = []
    if not expected:
        errors.append("holdout family matches no manifest entries")
    if excluded != expected:
        errors.append("holdout filtering did not exclude exactly the holdout-family entries")
    if set(held_out_ids) != expected:
        errors.append("holdout exclusion ids do not match the holdout-family entries")
    if stats.get("holdout_excluded", 0) != len(expected):
        errors.append("holdout_excluded count does not match the holdout-family entries")
    if not excluded:
        errors.append("holdout filtering excluded no tasks")
    return {
        "checked": True,
        "ok": not errors,
        "families": sorted(families),
        "all_task_count": len(all_tasks),
        "filtered_task_count": len(filtered),
        "excluded_ids": sorted(excluded),
        "expected_excluded_ids": sorted(expected),
        "stats": dict(stats),
    }, errors


def validate_manifest(
    manifest_path: str | Path,
    *,
    holdout_families: Sequence[str] = (),
    workdir: str | Path,
    report_path: str | Path | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    manifest = Path(manifest_path).resolve()
    workdir_path = Path(workdir).resolve()
    workdir_path.mkdir(parents=True, exist_ok=True)
    workspaces_root = workdir_path / "workspaces"
    workspaces_root.mkdir(parents=True, exist_ok=True)
    report = Path(report_path).resolve() if report_path else workdir_path / "validation.json"
    report.parent.mkdir(parents=True, exist_ok=True)

    all_tasks, stats, _ = load_real_tasks(
        manifest,
        holdout_families=holdout_families,
        include_holdout_tasks=True,
    )
    errors: list[str] = []
    if not all_tasks:
        errors.append("manifest contains no loadable tasks")
    if stats.get("skipped_empty"):
        errors.append(f"manifest has {stats['skipped_empty']} empty workspace(s)")
    seen_ids: set[str] = set()
    for task in all_tasks:
        if task.id in seen_ids:
            errors.append(f"duplicate task id: {task.id}")
        seen_ids.add(task.id)

    holdout, holdout_errors = _holdout_check(manifest, all_tasks, holdout_families)
    errors.extend(holdout_errors)

    slices: list[dict[str, Any]] = []
    for index, task in enumerate(all_tasks):
        structural = _structural_errors(task)
        entry: dict[str, Any] = {
            "id": task.id.removeprefix("real/"),
            "family": task.family,
            "editable_paths": list(task.editable_paths),
            "test_targets": list(task.test_targets),
        }
        if structural:
            entry.update(
                {
                    "valid": False,
                    "returncode": None,
                    "reason": "; ".join(structural),
                    "failed_tests": [],
                }
            )
            errors.extend(f"{task.id}: {message}" for message in structural)
            slices.append(entry)
            continue
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", task.id.removeprefix("real/"))[:80]
        with tempfile.TemporaryDirectory(
            prefix=f"{index:03d}-{safe_name}-",
            dir=workspaces_root,
        ) as temporary:
            workspace = Path(temporary)
            _materialize_task(task, workspace)
            result = _run_slice(task, workspace, timeout=timeout)
        entry.update(result)
        if not result["valid"]:
            errors.append(f"{task.id}: {result['reason']}")
        slices.append(entry)

    payload: dict[str, Any] = {
        "schema": VALIDATION_SCHEMA,
        "manifest": str(manifest),
        "holdout_families": sorted(
            {str(name).strip().lower() for name in holdout_families if str(name).strip()}
        ),
        "manifest_stats": dict(stats),
        "holdout_check": holdout,
        "slices": slices,
        "errors": errors,
        "valid": bool(slices) and not errors and all(item["valid"] for item in slices),
    }
    report.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    payload["_report_path"] = str(report)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", required=True, help="real-slice manifest JSONL/JSON path")
    parser.add_argument(
        "--holdout-family",
        action="append",
        default=[],
        help="repo family strictly excluded from harvest (repeatable)",
    )
    parser.add_argument(
        "--workdir",
        default=str(ROOT / "tmp-live" / "slice-validation"),
        help="report and temporary workspace directory",
    )
    parser.add_argument("--report", default=None, help="JSON report path")
    parser.add_argument("--timeout", type=float, default=180.0, help="pytest timeout per slice")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        report = validate_manifest(
            args.manifest,
            holdout_families=args.holdout_family or (),
            workdir=args.workdir,
            report_path=args.report,
            timeout=args.timeout,
        )
    except (ValueError, OSError) as exc:
        print(f"slice validation failed: {exc}", file=sys.stderr)
        return 2
    compact = {
        "report": report.get("_report_path"),
        "valid": report["valid"],
        "holdout_check": report["holdout_check"],
        "slices": [
            {
                "id": item["id"],
                "family": item["family"],
                "valid": item["valid"],
                "returncode": item["returncode"],
                "failed_tests": item["failed_tests"],
                "reason": item["reason"],
            }
            for item in report["slices"]
        ],
        "errors": report["errors"],
    }
    print(json.dumps(compact, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
