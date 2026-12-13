"""Deterministic offline solver: no provider clients or autonomous shell access."""

from __future__ import annotations

import base64
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..bridge.workspace import Workspace
from ..core.cold_sink import ColdSink
from .accounting import BudgetError
from .contract import AcceptanceContract, digest, freeze, validate_baseline
from .guardrails import Firewall, PolicyError, check_diff
from .localizer import localize
from .tools import Tools

REPRODUCER_SOURCE_LIMIT = 16000
REPRODUCER_SOURCE_FILES = 3
_TRUNCATED_SOURCE = "\n...[truncated]...\n"

# Rejection stages for MODEL_STEP telemetry
REJECTION_STAGES = frozenset(
    {
        "ACCEPT",
        "V0",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
        "hunk_error",
        "format_error",
        "duplicate_read",
        "timeout",
        "pending",
    }
)


def _bounded_reproducer_sources(localized, source_text, limit=REPRODUCER_SOURCE_LIMIT):
    """Scope reproducer context to explicit files (or top 3) under a hard cap."""
    explicit = list(localized.get("explicit_paths") or ())
    candidates = explicit or list(localized.get("editable_paths") or ())[:REPRODUCER_SOURCE_FILES]
    pending = [(name, source_text[name]) for name in candidates if name in source_text]
    sources, remaining = {}, limit
    for name, text in pending:
        if remaining <= 0:
            break
        if len(text) <= remaining:
            sources[name] = text
            remaining -= len(text)
            continue
        keep = remaining - len(_TRUNCATED_SOURCE)
        if keep > 0:
            sources[name] = text[:keep] + _TRUNCATED_SOURCE
        remaining = 0
    return sources


def _model_observations(observations, attempt_start, limit=20):
    """Bounded prompt view; the full observation log stays on SolveResult."""
    deduped, seen_reads = [], set()
    for index in range(len(observations) - 1, -1, -1):
        item = observations[index]
        if item.get("tool") == "read_lines":
            # Keep only the newest payload for a repeated window, and drop
            # rolled-back slices entirely so prompts stay small.
            key = (item.get("path"), item.get("start"), item.get("end"))
            if key in seen_reads:
                continue
            seen_reads.add(key)
            if index < attempt_start:
                continue
        deduped.append(item)
    deduped.reverse()
    window = deduped[-limit:]
    latest_error = next((item for item in reversed(deduped) if "error" in item), None)
    if latest_error is not None and latest_error not in window:
        window = [latest_error, *window[-(limit - 1) :]]
    return window


def _request_reproducer(router, context, max_tokens, rejection=None):
    """Ask for a reproducer; a rejected fast answer retries once on the deep tier."""
    if rejection is None:
        return router.synthesize_reproducer(context, max_tokens)
    try:
        return router.synthesize_reproducer(context, max_tokens, rejection=rejection)
    except TypeError as exc:
        if "rejection" not in str(exc):
            raise
        return router.synthesize_reproducer(context, max_tokens)


def _install_reproducer(root, firewall, reproducer, timeout_s):
    """Write and freeze a generated reproducer; raise PolicyError when rejected."""
    if not isinstance(reproducer, dict):
        raise PolicyError("reproducer must be an object with path and content")
    name = str(reproducer.get("path", "")).replace("\\", "/").strip()
    content = str(reproducer.get("content", ""))
    if not name.startswith("tests/test_") or not name.endswith(".py"):
        raise PolicyError(f"reproducer must be a new tests/test_*.py file (got: {name})")
    try:
        path = firewall.path(name)
    except PolicyError as exc:
        raise PolicyError(f"reproducer must be a new tests/test_*.py file (got: {name}): {exc}") from exc
    if path.exists():
        raise PolicyError(f"reproducer must be a new tests/test_*.py file (got: {name})")
    if len(content) > 16000:
        raise PolicyError(f"reproducer too large (got: {len(content)} chars)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    try:
        contract = freeze(root, [name], "generated_reproducer", timeout_s)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return name, content, contract


class ScriptedRouter:
    """Each response is a dict of bounded tool calls plus declared token usage.

    Deterministic scripts are the only built-in route; cost is unknown. A custom
    offline router may implement next(context, max_tokens) with the same schema.
    """

    def __init__(self, responses, reproducer=None):
        self.responses = iter(responses)
        self.reproducer = reproducer

    def next(self, context, max_tokens):
        return next(self.responses, {"actions": [], "tokens": 0, "done": True})


@dataclass
class SolveResult:
    success: bool = False
    applied: bool = False
    diff: str = ""
    verification_mode: str = "pytest_full"
    contract_provenance: str | None = None
    contract_hashes: dict = field(default_factory=dict)
    attempts: int = 0
    rollbacks: int = 0
    tokens: int = 0
    requests: int = 0
    cost_usd: float | None = None
    cost_status: str = "unknown"
    usage: list = field(default_factory=list)
    run_id: str | None = None
    error: str | None = None
    observations: list = field(default_factory=list)

    def as_dict(self):
        return asdict(self)


def solve(
    repo,
    prompt,
    router,
    *,
    apply=False,
    max_attempts=4,
    max_steps=8,
    max_tokens=10000,
    max_requests=32,
    max_diff_lines=200,
    timeout_s=30,
    task_timeout_s=300,
    learn=False,
    settings=None,
):
    result = SolveResult()
    for value in (max_attempts, max_steps, max_tokens, max_requests, max_diff_lines):
        if type(value) is not int or value < 1:
            raise ValueError("solver budgets must be positive integers")
    if (
        not math.isfinite(timeout_s)
        or not math.isfinite(task_timeout_s)
        or timeout_s <= 0
        or task_timeout_s <= 0
    ):
        raise ValueError("timeouts must be positive")
    workspace = Workspace(repo)
    source_snapshot = workspace.files()
    live = bool(getattr(router, "live", False))
    memory = governance = None
    if live or learn:
        from .memory import SolveMemory

        memory = SolveMemory(workspace.root)
        result.run_id = memory.run_id
    if live:
        from .governance import SolveGovernance

        governance = SolveGovernance(workspace.root, memory, settings=settings)
        # Solver task caps always override a more permissive adapter config.
        router.accounting.max_tokens = min(router.accounting.max_tokens, max_tokens)
        router.accounting.max_requests = min(router.accounting.max_requests, max_requests)
    deadline = time.monotonic() + task_timeout_s
    try:
        with (
            workspace.sandbox() as (root, _mode),
            tempfile.TemporaryDirectory(prefix="netron-solve-wal-") as receipts,
            ColdSink(Path(receipts) / "solve.sqlite3") as sink,
        ):
            localized = localize(root, prompt)
            targets = list(localized["test_targets"])
            before_tests = {
                p.relative_to(root).as_posix(): p.read_bytes()
                for p in root.rglob("*.py")
                if p.name.startswith("test_") or p.name.endswith("_test.py") or p.name == "conftest.py"
            }
            firewall = Firewall(root, localized["editable_paths"])
            baseline = {name: firewall.path(name).read_text() for name in firewall.editable}
            # Explicitly named files may sit outside the editable allowlist; they are
            # read-only context for reproducer synthesis and never enter the diff.
            source_text = dict(baseline)
            for name in localized.get("explicit_paths", ()):
                if name in source_text:
                    continue
                try:
                    target = firewall.path(name)
                    if target.is_file():
                        source_text[name] = target.read_text()
                except (PolicyError, OSError):
                    continue
            tools = Tools(firewall, baseline, max_diff_lines, timeout_s)
            pristine = Workspace(root).files()
            target_hashes = tuple((name, digest(root / name)) for name in targets)
            existing = tools.run_verification(targets) if targets else {"passed": True}
            generated = []
            generated_context = None
            if existing["passed"] is True:
                reproducer = getattr(router, "reproducer", None)
                installed = False
                rejection = None
                if reproducer is None and live:
                    reproducer_context = {
                        "prompt": prompt,
                        "localization": localized,
                        "sources": _bounded_reproducer_sources(localized, source_text),
                        "existing_tests": sorted(name for name in before_tests if name.startswith("tests/")),
                    }
                    try:
                        for tier in ("fast", "deep"):
                            candidate = _request_reproducer(router, reproducer_context, max_tokens, rejection)
                            try:
                                name, content, contract = _install_reproducer(
                                    root, firewall, candidate, timeout_s
                                )
                            except PolicyError as exc:
                                # A rejected path or a non-failing reproducer earns
                                # one deep-tier retry with the reason attached.
                                rejection = str(exc)
                                if tier == "fast":
                                    continue
                                raise PolicyError(f"reproducer rejected: {rejection}") from exc
                            reproducer = candidate
                            installed = True
                            break
                    finally:
                        pop_steps = getattr(router, "pop_reproducer_steps", None)
                        if memory and pop_steps:
                            for step in pop_steps():
                                memory.event("MODEL_STEP", reproducer=True, **step)
                if not installed:
                    if reproducer is None:
                        raise PolicyError("green/no tests: an explicit generated reproducer is required")
                    name, content, contract = _install_reproducer(root, firewall, reproducer, timeout_s)
                generated = [name]
                generated_context = {name: content[:16000]}
                targets = list(dict.fromkeys([*targets, name]))
            else:
                validate_baseline(existing, timeout_s)
                contract = freeze(
                    root,
                    targets,
                    "existing_test",
                    timeout_s,
                    result=existing,
                    hashes=target_hashes,
                )
            # Freeze every regression target too, even if not acceptance origin.
            contract = AcceptanceContract(contract.provenance, tuple((n, digest(root / n)) for n in targets))
            firewall.frozen.update(targets)
            result.contract_provenance = contract.provenance
            result.contract_hashes = dict(contract.hashes)
            attempt_snapshot = Workspace(root).files()
            if {n: v for n, v in attempt_snapshot.items() if n not in generated} != pristine:
                raise PolicyError("baseline verification modified the repository")
            baseline_context = None
            if existing.get("passed") is False:
                baseline_context = {
                    "assertion": existing.get("assertion"),
                    "constraint": existing.get("constraint"),
                    "stdout": existing.get("stdout", ""),
                    "stderr": existing.get("stderr", ""),
                }
            recalled = memory.recall(prompt, baseline) if memory else []
            replay_pending = bool(recalled)
            # Persistent turn state for append-only KV prefix (reset at attempt boundaries)
            turn_state = None
            for attempt in range(max_attempts + int(replay_pending)):
                replaying = replay_pending
                replay_pending = False
                result.attempts += 1
                attempt_observation_start = len(result.observations)
                checkpoint = sink.put("solve_checkpoint", {"attempt": attempt, "files": attempt_snapshot})
                done = False
                if governance:
                    governance.event("EXECUTE_PATCH", attempt=attempt, tier=router.tier)
                try:
                    if replaying:
                        if len(recalled) > max_steps:
                            raise PolicyError("candidate exceeds step limit")
                        for hunk in recalled:
                            replay = tools.apply_hunk(**hunk)
                            if replay.get("step_error"):
                                raise PolicyError(replay["step_error"])
                        done = True
                        if memory:
                            memory.event("RECALL_SINK", candidate=True, rollback=False)

                    consecutive_noop = 0
                    seen_read_windows = set()
                    capability_failure = False
                    turn_state = None
                    # Reset turn state at attempt boundary (after rollback)
                    if live and hasattr(router, "_build_initial_messages"):
                        # Get initial context for this attempt
                        context = {
                            "prompt": prompt,
                            "localization": localized,
                            "observations": [],
                        }
                        if baseline_context:
                            context["baseline"] = baseline_context
                        if generated_context:
                            context["generated_reproducer"] = generated_context
                        turn_state = router._build_initial_messages(context, False)
                    for step_index in range(0 if replaying else max_steps):
                        if time.monotonic() > deadline:
                            raise PolicyError("task time budget exceeded")
                        if not live and (result.requests >= max_requests or result.tokens >= max_tokens):
                            raise PolicyError("token/request budget exhausted")
                        if not live:
                            result.requests += 1
                        # Build context with current observations (append-only)
                        context = {
                            "prompt": prompt,
                            "localization": localized,
                            "observations": _model_observations(
                                result.observations, attempt_observation_start
                            ),
                        }
                        if baseline_context:
                            context["baseline"] = baseline_context
                        if generated_context:
                            context["generated_reproducer"] = generated_context
                        # For live mode with TurnState, append new observations as user messages
                        if live and turn_state is not None:
                            # Append new observations since last step as user message
                            new_obs = _model_observations(result.observations, attempt_observation_start)
                            if new_obs:
                                # Wrap in object for consistent message format
                                turn_state.append_user(
                                    json.dumps(
                                        {"observations": new_obs},
                                        default=str,
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    )
                                )
                            response = router.request_with_turn_state(turn_state, max_tokens - result.tokens)
                        else:
                            response = router.next(context, max_tokens - result.tokens)
                        # Handle both response formats (legacy and new with prefix_sha256)
                        if isinstance(response, dict):
                            prefix_sha256 = response.get("prefix_sha256", "")
                            usage = response.get("tokens", 0)
                            step_error = response.get("step_error")
                            actions = response.get("actions", [])
                            root_cause = response.get("root_cause", "")
                        else:
                            prefix_sha256 = ""
                            usage = response.get("tokens", 0) if hasattr(response, "get") else 0
                            step_error = response.get("step_error") if hasattr(response, "get") else None
                            actions = response.get("actions", []) if hasattr(response, "get") else []
                            root_cause = ""
                        if type(usage) is not int or usage < 0:
                            raise PolicyError("router must declare nonnegative token usage")
                        if not live:
                            result.tokens += usage
                        if result.tokens > max_tokens:
                            raise PolicyError("token budget exceeded")
                        if step_error is not None and not isinstance(step_error, str):
                            step_error = str(step_error)
                        # Determine rejection stage
                        rejection_stage = "pending"
                        if step_error:
                            if (
                                "duplicate_read" in str(step_error).lower()
                                or "already read" in str(step_error).lower()
                            ):
                                rejection_stage = "duplicate_read"
                            elif (
                                "format" in str(step_error).lower()
                                or "json" in str(step_error).lower()
                                or "malformed" in str(step_error).lower()
                            ):
                                rejection_stage = "format_error"
                            elif "hunk" in str(step_error).lower() or "apply" in str(step_error).lower():
                                rejection_stage = "hunk_error"
                            elif "timeout" in str(step_error).lower():
                                rejection_stage = "timeout"
                            else:
                                rejection_stage = "format_error"
                        elif actions:
                            rejection_stage = "ACCEPT"
                        # Log extended MODEL_STEP to ColdSink
                        if memory:
                            # Extract token breakdown from router accounting if available
                            prompt_tokens = cached_tokens = completion_tokens = reasoning_tokens = 0
                            if hasattr(router, "accounting") and hasattr(router.accounting, "last_usage"):
                                last_usage = router.accounting.last_usage
                                if isinstance(last_usage, dict):
                                    prompt_tokens = last_usage.get("prompt_tokens", 0)
                                    cached_tokens = last_usage.get("prompt_tokens_details", {}).get(
                                        "cached_tokens", 0
                                    )
                                    completion_tokens = last_usage.get("completion_tokens", 0)
                                    reasoning_tokens = last_usage.get("completion_tokens_details", {}).get(
                                        "reasoning_tokens", 0
                                    )
                            memory.event(
                                "MODEL_STEP",
                                tier=getattr(router, "tier", "script"),
                                tokens=usage,
                                step_error=step_error,
                                prefix_sha256=prefix_sha256,
                                root_cause=root_cause,
                                action_json=json.dumps({"actions": actions}, sort_keys=True)
                                if actions
                                else "{}",
                                prompt_tokens=prompt_tokens,
                                cached_tokens=cached_tokens,
                                completion_tokens=completion_tokens,
                                reasoning_tokens=reasoning_tokens,
                                model=getattr(router, "tier", "unknown"),
                                attempt=attempt,
                                step=step_index,
                                rejection_stage=rejection_stage,
                            )
                        problem = step_error
                        step_failed = bool(step_error)
                        if step_error:
                            # Surface the parse/schema failure to the next prompt so
                            # consecutive requests are never byte-identical.
                            result.observations.append({"step_error": step_error})
                            consecutive_noop += 1
                        elif not actions and not response.get("done"):
                            problem = "no-op step: return one tool action or set done true"
                            result.observations.append({"step_error": problem})
                            consecutive_noop += 1
                        else:
                            if not actions:
                                consecutive_noop = 0
                            for action in actions:
                                name = action.get("tool")
                                if name not in {
                                    "read_lines",
                                    "search_repo",
                                    "apply_hunk",
                                    "run_verification",
                                }:
                                    raise PolicyError("tool not allowed")
                                arguments = action.get("arguments", {})
                                if not isinstance(arguments, dict):
                                    arguments = {}
                                if name == "read_lines":
                                    read_path = arguments.get("path")
                                    read_start = arguments.get("start", 1)
                                    read_end = arguments.get("end", 100)
                                    try:
                                        read_key = (
                                            None if read_path is None else str(read_path),
                                            int(read_start),
                                            int(read_end),
                                        )
                                    except (TypeError, ValueError):
                                        read_key = (read_path, read_start, read_end)
                                    if read_key in seen_read_windows:
                                        problem = (
                                            f"already read {read_path}:{read_start}-{read_end} in this attempt; "
                                            "inspect another file or apply_hunk"
                                        )
                                        result.observations.append({"step_error": problem})
                                        step_failed = True
                                        consecutive_noop += 1
                                        continue
                                try:
                                    observation = getattr(tools, name)(**arguments)
                                except (TypeError, KeyError) as exc:
                                    if not live:
                                        raise
                                    observation = {
                                        "step_error": f"invalid tool arguments: {type(exc).__name__}"
                                    }
                                entry = {"tool": name, "result": observation}
                                if name == "read_lines" and isinstance(observation, str):
                                    entry.update(
                                        path=read_path,
                                        start=read_start,
                                        end=read_end,
                                    )
                                    seen_read_windows.add(read_key)
                                result.observations.append(entry)
                                if isinstance(observation, dict) and observation.get("step_error"):
                                    # Recoverable tool miss (for example a hunk that
                                    # does not match); feed it back but count it.
                                    problem = observation["step_error"]
                                    step_failed = True
                                    consecutive_noop += 1
                                else:
                                    consecutive_noop = 0
                        # Two failures in a row without progress abort the attempt;
                        # the rollback path escalates the Gauge coordinate.
                        if consecutive_noop >= 2:
                            capability_failure = True
                            raise PolicyError(f"two consecutive malformed/no-op steps: {problem}")
                        if response.get("done") and not step_failed:
                            done = True
                            break
                    if not done:
                        raise PolicyError("step budget exhausted")
                    contract.verify_frozen(root)
                    if any(
                        not (root / n).exists() or (root / n).read_bytes() != content
                        for n, content in before_tests.items()
                    ):
                        raise PolicyError("pre-existing test changed")
                    if time.monotonic() > deadline:
                        raise PolicyError("task time budget exceeded")
                    tools.timeout = min(timeout_s, max(0.01, deadline - time.monotonic()))
                    verification = tools.run_verification(targets)
                    result.observations.append({"tool": "final_pytest", "result": verification})
                    if memory:
                        memory.event(
                            "VERIFY",
                            gates={"tests_passing": "pass" if verification.get("passed") else "fail"},
                        )
                    contract.verify_frozen(root)
                    if (
                        verification.get("verification_mode") != "pytest_full"
                        or verification.get("passed") is not True
                    ):
                        raise PolicyError("candidate failed full pytest verification")
                    after = {name: firewall.path(name).read_text() for name in baseline}
                    # Include generated test in emitted diff and explicit apply.
                    initial = dict(baseline)
                    after.update({n: (root / n).read_text() for n in generated})
                    result.diff = check_diff(initial, after, max_diff_lines)
                    if not result.diff:
                        raise PolicyError("no-op patch")
                    result.success = True
                    break
                except (PolicyError, SyntaxError, ValueError, OSError, TypeError) as exc:
                    result.rollbacks += 1
                    result.observations.append({"error": str(exc)})
                    stored = sink.get(checkpoint).payload["files"]
                    Workspace(root)._restore(stored)
                    sink.put("solve_rollback", {"checkpoint": checkpoint})
                    result.error = str(exc)
                    if memory:
                        memory.event("ROLLBACK", rollback=True, error=str(exc))
                    if governance and not replaying:
                        governance.failed(router, result.tokens, capability_failure=capability_failure)
                    if isinstance(exc, BudgetError):
                        break
            if result.success:
                result.error = None
                if live:
                    result.cost_usd = router.accounting.cost_usd
                    result.cost_status = "known" if result.cost_usd is not None else "unknown"
                if memory:
                    memory.record(prompt, baseline, after, result)
                    memory.event("ACCEPT", gates={"tests_passing": "pass"})
                if apply:
                    # Cooperative workspace lock + full source drift check, then
                    # journaled verified file replacements with rollback on I/O error.
                    with workspace.transaction():
                        if workspace.files() != source_snapshot:
                            raise PolicyError("source drifted since snapshot")
                        current = Workspace(root).files()
                        edits = {
                            n: item
                            for n, item in current.items()
                            if item != attempt_snapshot.get(n) or n in generated
                        }
                        journal = sink.put("source_before_apply", {"files": source_snapshot})
                        try:
                            for name, item in edits.items():
                                firewall.path(name)
                                target = workspace.path(name)
                                target.parent.mkdir(parents=True, exist_ok=True)
                                fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".netron-apply-")
                                try:
                                    with os.fdopen(fd, "wb") as stream:
                                        stream.write(base64.b64decode(item["data"]))
                                    os.chmod(tmp, item["mode"])
                                    os.replace(tmp, target)
                                finally:
                                    Path(tmp).unlink(missing_ok=True)
                            result.applied = True
                        except BaseException:
                            workspace._restore(sink.get(journal).payload["files"])
                            raise
    except (PolicyError, OSError, ValueError, TypeError) as exc:
        result.success = False
        result.error = str(exc)
    finally:
        if live:
            ledger = router.accounting
            result.tokens, result.requests, result.usage = ledger.tokens, ledger.requests, ledger.usage
            result.cost_usd = ledger.cost_usd
            result.cost_status = "known" if result.cost_usd is not None else "unknown"
        if governance:
            governance.close()
        if memory:
            memory.event(
                "SOLVE_END", success=result.success, cost_status=result.cost_status, error=result.error
            )
            memory.close()
    return result


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description="Repository solver: deterministic --script offline mode or --live provider mode"
    )
    parser.add_argument("prompt")
    parser.add_argument("--repo", default=".")
    routing = parser.add_mutually_exclusive_group(required=True)
    routing.add_argument("--script", help="JSON with responses and optional reproducer")
    routing.add_argument("--live", action="store_true")
    parser.add_argument("--fast-model")
    parser.add_argument("--deep-model")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--pricing-file")
    parser.add_argument("--max-cost-usd", type=float)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    for flag, default in (("max-attempts", 4), ("max-steps", 8), ("max-tokens", 10000), ("max-requests", 32)):
        parser.add_argument("--" + flag, type=int, default=default)
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="per-verification pytest timeout in seconds"
    )
    parser.add_argument(
        "--learning-mode",
        choices=("legacy", "phase1", "decc"),
        default=None,
        help="adaptation/routing mode (default: EARLY_AGI_LEARNING_MODE / EARLY_AGI_MODE or legacy)",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    from dataclasses import replace

    from ..config import Settings
    from ..core.adaptation.directives import DirectivePool

    cli_settings = Settings.from_env(load_dotenv=True)
    if args.learning_mode is not None:
        cli_settings = replace(cli_settings, learning_mode=args.learning_mode)
        cli_settings.validate()
    directive_pool = None
    repo = Path(args.repo)
    if repo.is_symlink() or not repo.is_dir():
        print(
            json.dumps(
                {
                    "success": False,
                    "error": (
                        "repo must be an existing non-symlink directory: "
                        f"{args.repo} (pass a real --repo path)"
                    ),
                    "cost_usd": None,
                    "cost_status": "unknown",
                }
            )
        )
        return 1
    if args.live:
        from ..llm.client import OpenAICompatibleClient
        from ..llm.router import DualTierRouter
        from .accounting import Accounting
        from .live_adapter import LiveAdapter

        if not args.fast_model or not args.deep_model:
            parser.error("--live requires --fast-model and --deep-model")
        try:
            prices = json.loads(Path(args.pricing_file).read_text()) if args.pricing_file else {}
            ledger = Accounting(
                (args.fast_model, args.deep_model),
                args.max_tokens,
                args.max_requests,
                prices,
                args.max_cost_usd,
            )
            directive_pool = DirectivePool(
                cli_settings.directive_path,
                use_decc=(cli_settings.learning_mode == "decc"),
            )
            api_key = (
                os.environ.get("OPENAI_API_KEY")
                or os.environ.get("EARLY_AGI_API_KEY")
                or os.environ.get("NVIDIA_API_KEY")
                or cli_settings.api_key
                or ""
            )
            dual = DualTierRouter(
                *[
                    OpenAICompatibleClient(
                        model,
                        base_url=args.base_url,
                        api_key=api_key,
                        max_retries=0,
                    )
                    for model in (args.fast_model, args.deep_model)
                ],
                directive_pool=directive_pool,
            )
            router = LiveAdapter(dual, ledger)
        except (ValueError, OSError) as exc:
            if directive_pool is not None:
                directive_pool.close()
            print(
                json.dumps({"success": False, "error": str(exc), "cost_usd": None, "cost_status": "unknown"})
            )
            return 1
    else:
        if args.pricing_file or args.max_cost_usd is not None:
            parser.error("pricing/cost caps require --live")
        script = json.loads(Path(args.script).read_text())
        router = ScriptedRouter(script["responses"], script.get("reproducer"))
    try:
        result = solve(
            args.repo,
            args.prompt,
            router,
            apply=args.apply,
            max_attempts=args.max_attempts,
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            max_requests=args.max_requests,
            timeout_s=args.timeout,
            settings=cli_settings,
        )
    finally:
        if directive_pool is not None:
            directive_pool.close()
    print(
        json.dumps(result.as_dict(), indent=2)
        if args.json
        else f"success={result.success} applied={result.applied} cost_usd=unknown\n{result.diff}\n{result.error or ''}"
    )
    return 0 if result.success else 1
