"""Native RACE_BRANCHES opcode handler for thermodynamic counterfactual races.

Escrowed races (``race [...] under [...] escrow(...) -> winner``) reserve a
fraction of the token budget before spawning, enforce the hard spawn-depth cap,
and honour a minimum token floor.  A refused race runs the attached ``on_fail``
body: unspent escrow is reclaimed, the failure is appended to the ColdSink (the
WAL is never rolled back), and losing DECC edges are cancelled when a schedule
graph is attached.

Verification extern ops named in ``under []`` (e.g. ``verify_disjoint_footprints``)
are recorded as obligations.  Offline racing cannot prove cross-partition
footprint disjointness yet, so unproved verification downgrades the race to the
serialized fallback and spends no escrow until the proof lands (pillar 2).
"""

from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import replace
from typing import Any, cast

from early_agi.core.branch_race import RaceConfig, run_branch_race
from early_agi.gauge.checker import MAX_SPAWN_DEPTH
from early_agi.gauge.expressions import evaluate
from early_agi.gauge.instruction_parts.commit import _FailPathOps
from early_agi.gauge.ir import Instruction
from early_agi.gauge.results import GaugeRaceOutcome

__all__ = ["_RaceOps"]


def _positive_int(value: Any, name: str) -> tuple[int | None, str | None]:
    """Runtime re-validation of an escrow integer bound (defense in depth).

    The checker rejects unsafe literals statically, but dynamically evaluated
    expressions and deserialized IR must not be able to smuggle in fractional,
    boolean, negative, or non-numeric bounds.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"escrow {name} must be a positive integer"
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        return None, f"escrow {name} must be a positive integer"
    number = int(value)
    if number < 1:
        return None, f"escrow {name} must be a positive integer"
    return number, None


class _RaceOps(_FailPathOps):
    """Fork scoped WAL branches when a volume-law/frustration trap fires."""

    def _op_race_branches(self, args: dict[str, Any], _instruction: Instruction) -> dict[str, Any]:
        branches = tuple(str(item) for item in args.get("branches", ()))
        gates = tuple(str(item) for item in args.get("gates", ()))
        winner = str(args.get("winner") or "winner")
        escrow = dict(args.get("escrow") or {})
        volume_due = bool(self.vm.traps_runner.is_due("volume_law"))
        frustration_due = bool(self.vm.traps_runner.is_due("frustration"))
        if not (volume_due or frustration_due):
            return {
                "skipped": True,
                "reason": "race requires volume_law or frustration trigger",
                "branches": list(branches),
                "gates": list(gates),
            }
        governor = self.vm.kernel.governor
        if governor.recall_streak < 1:
            return {"skipped": True, "reason": "race requires stalled progress (recall_streak >= 1)"}
        config: RaceConfig | None = getattr(self.vm, "race_config", None)
        if config is None:
            return {
                "skipped": True,
                "reason": "no offline race fixture configured",
                "branches": list(branches),
                "gates": list(gates),
            }

        # Split declared gates from verification extern ops.  Only real gates
        # reach the racer; verification ops are recorded as obligations.
        real_gates = tuple(name for name in gates if name in self.execution.gate_defs)
        verification_ops = tuple(name for name in gates if name not in self.execution.gate_defs)

        if escrow:
            violation = self._escrow_guard(escrow, config, len(branches), verification_ops)
            if violation is not None:
                return self._race_failure(args, violation)

        trigger = "volume_law" if volume_due else "frustration"
        run_id = f"gauge-race-{self.execution.run_index}-{trigger}"
        parent_hash = str(getattr(self.vm.kernel, "last_hash", "") or "")
        serialized = bool(self.execution.plasticity.pop("race_serialized", False))
        race_config = replace(
            config,
            serialized=config.serialized or serialized,
            verify_candidates=config.verify_candidates or bool(escrow),
        )
        # The parent owns the sandbox root and registers every expected child
        # worktree/copy up front, so the on_fail finalizer chain can always
        # drop leftovers even if a worker dies before its own finally runs.
        sandbox_parent = tempfile.mkdtemp(prefix="early-agi-gauge-race-")
        self._register_child_sandboxes(sandbox_parent, run_id, branches)
        try:
            try:
                result = run_branch_race(
                    source_root=self.vm.root,
                    config=race_config,
                    sink=self.vm.sink,
                    sink_path=str(self.vm.sink.db_path),
                    run_id=run_id,
                    parent_hash=parent_hash,
                    trigger=trigger,
                    branches=branches,
                    gates=real_gates or gates,
                    sandbox_parent=sandbox_parent,
                    # Escrowed winners become COMMITTED only after commit_iff
                    # validates their certificate through early_agi.verify.
                    commit_winner=not escrow,
                )
            except Exception as exc:
                if escrow:
                    return self._race_failure(args, f"race execution failed: {type(exc).__name__}: {exc}")
                raise
        finally:
            # Workers clean their own sandboxes; sweep any leftovers here too
            # and release the parent directory before control returns.
            self._drop_child_sandboxes()
            shutil.rmtree(sandbox_parent, ignore_errors=True)
        detail = result.as_dict()
        if verification_ops:
            detail["verification_ops"] = list(verification_ops)
        self.vm.result.races.append(cast(GaugeRaceOutcome, detail))
        self.execution.plasticity["branch_race"] = detail
        self.vm.result.plasticity = dict(self.execution.plasticity)
        self.execution.cost.discarded_tokens += int(result.total_tokens)
        self.execution.cost.pruned_branches += max(0, len(result.branches) - 1)

        if result.winner_hash:
            self.execution.variables[winner] = result.winner_hash
            tool_spent = sum(
                float((dict(getattr(branch, "cost", None) or {})).get("tool_cost", 0.0) or 0.0)
                for branch in result.branches
            )
            try:
                self._settle_escrow(spent=int(result.total_tokens), tool_spent=tool_spent)
            except Exception as exc:
                return self._race_failure(args, f"escrow settlement failed: {type(exc).__name__}: {exc}")
            # Winner record feeds commit_iff: certificates ride in the winning
            # branch's cost payload; absent a certificate the commit gate
            # refuses (UNKNOWN) and routes to on_fail.
            record: dict[str, Any] = {
                "hash": str(result.winner_hash),
                "run_id": str(result.run_id),
                "parent_hash": str(result.parent_hash),
            }
            if result.winner is not None:
                record.update(
                    {
                        "lease_id": str(result.winner.lease_id),
                        "eta_cog": float(result.winner.eta_cog),
                        "branch_index": int(result.winner.branch_index),
                        "edits": tuple(result.winner_edits),
                        "allowed_paths": tuple(config.fixture.editable_paths),
                    }
                )
                cost = dict(getattr(result.winner, "cost", None) or {})
                cert = cost.get("cert")
                if cert is not None:
                    record["cert"] = cert
            self.execution.race_winners[winner] = record
            return detail
        if escrow:
            return self._race_failure(args, "race produced no winner")
        return detail

    # -- escrow internals ---------------------------------------------------

    def _register_child_sandboxes(self, parent: str, run_id: str, branches: tuple[str, ...]) -> None:
        """Register expected child worktrees so the fail path can always drop them."""

        from early_agi.core.race_parts.sandbox import sandbox_destination

        sandboxes = getattr(self.execution, "child_sandboxes", None)
        if not isinstance(sandboxes, list):
            return
        source = str(self.vm.root)
        for branch in branches:
            sandboxes.append(
                {
                    "source": source,
                    "destination": str(sandbox_destination(parent, run_id, branch)),
                    "mode": "auto",
                }
            )

    def _escrow_guard(
        self,
        escrow: dict[str, Any],
        config: RaceConfig,
        branch_count: int,
        verification_ops: tuple[str, ...],
    ) -> str | None:
        """Validate escrow preconditions; return a refusal reason or None.

        On success the reserved share is recorded in plasticity for later
        settlement (spend) or reclaim (failure).
        """
        try:
            context = self.execution.evaluation_context()
            share = evaluate(escrow["share"], context) if "share" in escrow else None
            max_depth = evaluate(escrow["max_depth"], context) if "max_depth" in escrow else None
            min_tokens = evaluate(escrow["min_tokens"], context) if "min_tokens" in escrow else None
        except Exception as exc:
            return f"escrow evaluation failed: {type(exc).__name__}: {exc}"

        if max_depth is None:
            return "escrowed child spawn requires explicit max_depth"
        if min_tokens is None:
            return "escrowed child spawn requires explicit min_tokens > 0"
        if share is not None:
            if isinstance(share, bool) or not isinstance(share, (int, float)):
                return "escrow share must be a number in (0, 1]"
            share = float(share)
            if not math.isfinite(share) or not 0.0 < share <= 1.0:
                return "escrow share must be a number in (0, 1]"
        depth, depth_error = _positive_int(max_depth, "max_depth")
        if depth_error is not None:
            return depth_error
        token_floor, floor_error = _positive_int(min_tokens, "min_tokens")
        if floor_error is not None:
            return floor_error
        assert depth is not None and token_floor is not None
        # Re-validate the hard cap at runtime instead of clamping: a forged or
        # dynamically computed max_depth above the cap is refused outright.
        if depth > MAX_SPAWN_DEPTH:
            return f"escrow max_depth {depth} exceeds hard spawn-depth cap {MAX_SPAWN_DEPTH}"
        cap = depth
        if self.execution.spawn_depth >= cap:
            return (
                f"spawn depth {self.execution.spawn_depth} exceeds escrow cap {cap} "
                f"(hard cap {MAX_SPAWN_DEPTH})"
            )

        governor = self.vm.kernel.governor
        configured_budget = int(getattr(config, "max_tokens_per_branch", 0) or 0)
        budget = configured_budget
        remaining = getattr(governor, "token_remaining", None)
        if remaining is not None and configured_budget > 0:
            budget = min(budget, remaining // max(1, branch_count))
        if configured_budget > 0 and budget < token_floor:
            return f"token floor {token_floor} exceeds per-branch budget {budget}"

        tool_cap = float(getattr(config, "max_tool_cost_per_branch", 0.0) or 0.0)
        tool_remaining = getattr(governor, "tool_remaining", None)
        if tool_remaining is not None and tool_cap > 0.0:
            tool_cap = min(tool_cap, tool_remaining / max(1, branch_count))

        # Cross-partition V3 lock: every unproved/coupled pair selects the
        # serialized fallback.  Read-only cut edges are passed separately to
        # the workers' deny lists by run_branch_race.
        disjoint: dict[str, Any] = {
            "verification_ops": list(verification_ops),
            "status": "UNKNOWN",
            "proved": False,
            "fallback": "serialized" if verification_ops else None,
        }
        serialized = bool(verification_ops)
        partition_paths = tuple(getattr(config, "partition_paths", ()) or ())
        if verification_ops and partition_paths:
            from itertools import combinations

            from early_agi.verify import verify_disjoint_footprints

            file_map = config.fixture.file_map
            groups = [{"sources": {path: file_map[path] for path in owned}} for owned in partition_paths]
            verdicts = []
            if len(groups) == 1:
                serialized = False
                disjoint["status"] = "DISJOINT"
                disjoint["proved"] = True
                disjoint["fallback"] = None
            else:
                for left, right in combinations(groups, 2):
                    verdict = verify_disjoint_footprints(
                        (left, right),
                        boundary_symbols=tuple(getattr(config, "read_only_paths", ()) or ()),
                    )
                    verdicts.append(verdict.as_dict())
                serialized = any(verdict["serialized"] for verdict in verdicts)
                disjoint.update(
                    {
                        "status": "COUPLED" if serialized else "DISJOINT",
                        "proved": not serialized,
                        "fallback": "serialized" if serialized else None,
                        "pairs": verdicts,
                        "conflicts": [
                            conflict
                            for verdict in verdicts
                            for conflict in [*verdict["conflicts"], *verdict["unknown"]]
                        ],
                    }
                )
        self.execution.plasticity["race_serialized"] = serialized
        total = budget * max(1, branch_count)
        tool_total = tool_cap * max(1, branch_count)
        reserved = int(share * total) if share is not None else 0
        tool_reserved = share * tool_total if share is not None else 0.0
        reserve = getattr(governor, "reserve_escrow", None)
        if callable(reserve):
            try:
                reserve(reserved, tool_reserved)
            except Exception as exc:
                return f"escrow reservation failed: {type(exc).__name__}: {exc}"
        self.execution.spawn_depth += 1
        self.execution.plasticity["race_escrow"] = {
            "share": float(share) if share is not None else None,
            "budget": total,
            "reserved": reserved,
            "spent": 0,
            "tool_budget": tool_total,
            "tool_reserved": tool_reserved,
            "tool_spent": 0.0,
            "governor_settled": False,
            "status": "reserved",
            "disjointness": disjoint,
        }
        return None

    def _settle_escrow(self, *, spent: int, tool_spent: float = 0.0) -> None:
        escrow_state = self.execution.plasticity.get("race_escrow")
        if not isinstance(escrow_state, dict):
            return
        governor = self.vm.kernel.governor
        settle = getattr(governor, "settle_escrow", None)
        governor_outcome: dict[str, Any] | None = None
        if callable(settle) and not escrow_state.get("governor_settled"):
            governor_outcome = dict(
                settle(
                    reserved_tokens=int(escrow_state.get("reserved", 0)),
                    spent_tokens=spent,
                    reserved_tool_cost=float(escrow_state.get("tool_reserved", 0.0)),
                    spent_tool_cost=tool_spent,
                )
            )
        if not escrow_state.get("depth_released") and hasattr(self.execution, "spawn_depth"):
            self.execution.spawn_depth = max(0, int(self.execution.spawn_depth) - 1)
        self.execution.plasticity["race_escrow"] = {
            **escrow_state,
            "spent": spent,
            "tool_spent": float(tool_spent),
            "governor_settled": True,
            "governor": governor_outcome if governor_outcome is not None else escrow_state.get("governor"),
            "depth_released": True,
            "status": "spent",
        }

    def _race_failure(self, args: dict[str, Any], reason: str) -> dict[str, Any]:
        detail = self._run_fail_path(args, reason=reason)
        detail["skipped"] = False
        detail["branches_raced"] = False
        return detail
