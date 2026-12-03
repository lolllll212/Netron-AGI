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

        governance = SolveGovernance(workspace.root, memory)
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
            tools = Tools(firewall, baseline, max_diff_lines, timeout_s)
            pristine = Workspace(root).files()
            target_hashes = tuple((name, digest(root / name)) for name in targets)
            existing = tools.run_verification(targets) if targets else {"passed": True}
            generated = []
            if existing["passed"] is True:
                reproducer = getattr(router, "reproducer", None)
                if not reproducer and live:
                    reproducer = router.synthesize_reproducer(
                        {"prompt": prompt, "localization": localized, "sources": baseline}, max_tokens
                    )
                if not reproducer:
                    raise PolicyError("green/no tests: an explicit generated reproducer is required")
                name, content = reproducer["path"], reproducer["content"]
                path = firewall.path(name)
                if not name.startswith("tests/test_") or path.exists() or not name.endswith(".py"):
                    raise PolicyError("reproducer must be a new tests/test_*.py file")
                if len(content) > 16000:
                    raise PolicyError("reproducer too large")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
                generated = [name]
                # Validate the reproducer on its own, not an unrelated failure.
                contract = freeze(root, generated, "generated_reproducer", timeout_s)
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
            for attempt in range(max_attempts + int(replay_pending)):
                replaying = replay_pending
                replay_pending = False
                result.attempts += 1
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
                            memory.event("RECALL_SINK", candidate=True)

                    consecutive_noop = 0
                    for _ in range(0 if replaying else max_steps):
                        if time.monotonic() > deadline:
                            raise PolicyError("task time budget exceeded")
                        if not live and (result.requests >= max_requests or result.tokens >= max_tokens):
                            raise PolicyError("token/request budget exhausted")
                        if not live:
                            result.requests += 1
                        context = {
                            "prompt": prompt,
                            "localization": localized,
                            "observations": result.observations[-20:],
                        }
                        if baseline_context:
                            context["baseline"] = baseline_context
                        response = router.next(context, max_tokens - result.tokens)
                        usage = response.get("tokens")
                        if type(usage) is not int or usage < 0:
                            raise PolicyError("router must declare nonnegative token usage")
                        if not live:
                            result.tokens += usage
                        if result.tokens > max_tokens:
                            raise PolicyError("token budget exceeded")
                        step_error = response.get("step_error")
                        if step_error is not None and not isinstance(step_error, str):
                            step_error = str(step_error)
                        if memory:
                            memory.event(
                                "MODEL_STEP",
                                tier=getattr(router, "tier", "script"),
                                tokens=usage,
                                step_error=step_error,
                            )
                        actions = response.get("actions", [])
                        if not isinstance(actions, list) or len(actions) > 1:
                            raise PolicyError("one tool action per step required")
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
                                try:
                                    observation = getattr(tools, name)(**action.get("arguments", {}))
                                except (TypeError, KeyError) as exc:
                                    if not live:
                                        raise
                                    observation = {
                                        "step_error": f"invalid tool arguments: {type(exc).__name__}"
                                    }
                                entry = {"tool": name, "result": observation}
                                if name == "read_lines" and isinstance(observation, str):
                                    arguments = action.get("arguments", {})
                                    entry.update(
                                        path=arguments.get("path"),
                                        start=arguments.get("start", 1),
                                        end=arguments.get("end", 100),
                                    )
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
                        governance.failed(router, result.tokens)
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
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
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
            dual = DualTierRouter(
                *[
                    OpenAICompatibleClient(
                        model,
                        base_url=args.base_url,
                        api_key=os.environ.get("OPENAI_API_KEY", ""),
                        max_retries=0,
                    )
                    for model in (args.fast_model, args.deep_model)
                ]
            )
            router = LiveAdapter(dual, ledger)
        except (ValueError, OSError) as exc:
            print(
                json.dumps({"success": False, "error": str(exc), "cost_usd": None, "cost_status": "unknown"})
            )
            return 1
    else:
        if args.pricing_file or args.max_cost_usd is not None:
            parser.error("pricing/cost caps require --live")
        script = json.loads(Path(args.script).read_text())
        router = ScriptedRouter(script["responses"], script.get("reproducer"))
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
    )
    print(
        json.dumps(result.as_dict(), indent=2)
        if args.json
        else f"success={result.success} applied={result.applied} cost_usd=unknown\n{result.diff}\n{result.error or ''}"
    )
    return 0 if result.success else 1
