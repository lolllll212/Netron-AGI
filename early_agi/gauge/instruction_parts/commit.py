"""Trust-boundary commit gate and transactional failure recovery.

Only ``commit_iff`` may apply winner edits or claim a winner lease in the WAL.
The branch racer may append evidence, but escrowed winners stay uncommitted
until :func:`early_agi.verify.can_commit` accepts their certificate.  UNKNOWN,
REFUTED, malformed, or untrusted certificates run ``on_fail`` and then raise
:class:`TrustBoundaryError`; they never commit.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from early_agi.gauge import ast as g
from early_agi.gauge.ir import Instruction
from early_agi.verify import Certificate, TrustBoundaryError, can_commit

__all__ = ["_CommitOps", "_FailPathOps"]


def _root_ident(expr: Any) -> str | None:
    """First identifier at the root of a member chain (``winner.cert`` -> winner)."""

    node = expr
    while isinstance(node, g.MemberExpr):
        node = node.obj
    if isinstance(node, g.IdentExpr):
        return node.name
    return None


def _certificate(value: Any) -> Certificate:
    if isinstance(value, Certificate):
        return value
    if isinstance(value, Mapping):
        try:
            return Certificate.from_dict(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise TrustBoundaryError(f"malformed winner certificate: {exc}") from exc
    raise TrustBoundaryError("winner certificate is missing")


class _FailPathOps:
    """Shared escrow-failure recovery used by race and commit opcodes."""

    def _drop_child_sandboxes(self) -> tuple[int, list[str]]:
        """Drop every registered child worktree/copy; never touch the parent."""

        from early_agi.bridge.sandbox import cleanup

        execution = self.execution
        sandboxes = tuple(getattr(execution, "child_sandboxes", ()) or ())
        dropped = 0
        errors: list[str] = []
        for item in sandboxes:
            if isinstance(item, Mapping):
                source = item.get("source", self.vm.root)
                destination = item.get("destination")
                mode = str(item.get("mode", "temp_copy"))
            else:
                source, destination, mode = item
            if destination is None:
                continue
            destination_path = Path(destination)
            if not destination_path.exists():
                continue  # worker already released it
            if mode in {"auto", ""}:
                # A git worktree checkout carries a .git file/dir; temp copies
                # exclude .git entirely.
                mode = "git_worktree" if (destination_path / ".git").exists() else "temp_copy"
            try:
                cleanup(source, destination, mode)
                dropped += 1
            except Exception as exc:  # continue with reclaim + durable evidence
                errors.append(f"{type(exc).__name__}: {exc}")
        if hasattr(execution, "child_sandboxes"):
            execution.child_sandboxes = []
        return dropped, errors

    def _cancel_decc_edges(self, reason: str) -> int:
        schedule = getattr(self.vm, "decc_schedule", None)
        cancel = getattr(schedule, "cancel_edge", None)
        if callable(cancel):
            try:
                return int(cancel(reason=reason) or 0)
            except Exception:
                return 0
        step_batch = getattr(schedule, "step_batch", None)
        if not callable(step_batch):
            return 0
        cancelled = 0
        for record in getattr(self.execution, "race_winners", {}).values():
            node = int(record.get("decc_node", 0))
            edge = int(record.get("decc_edge", record.get("branch_index", 0)))
            try:
                step_batch([node], [edge], [0.0], [1.0], [0.0])
                cancelled += 1
            except Exception:
                continue
        return cancelled

    def _run_fail_path(
        self,
        args: dict[str, Any],
        *,
        reason: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Unwind, drop sandboxes, reclaim escrow, then append failure evidence."""

        detail: dict[str, Any] = {"fail": True, "reason": reason}
        if extra:
            detail.update(extra)

        # 1. VM register/manifold inverse frames (never token or WAL rollback).
        inverse_frames = 0
        fail_ops = 0
        for child in tuple(args.get("fail_body", ())):
            if not isinstance(child, Instruction):
                continue
            before = len(self.vm.trace)
            self.vm.execute(child)
            fail_ops += 1
            for entry in self.vm.trace[before:]:
                inverse_frames = max(
                    inverse_frames,
                    int(entry.get("unwound", entry.get("inverse_frames", 0)) or 0),
                )
        detail["unwound"] = inverse_frames
        detail["fail_body_ops"] = fail_ops

        # 2. Child worktrees/copies are always released before resource reclaim.
        dropped, cleanup_errors = self._drop_child_sandboxes()
        detail["worktrees_dropped"] = dropped
        if cleanup_errors:
            detail["worktree_errors"] = cleanup_errors

        # 3. Return unspent token/tool escrow to the parent governor.  Settlement
        # is one-shot: `governor_settled` is flipped after the first release so
        # an inner failure bubbling through the fail path again (for example a
        # failed race followed by commit_iff on the missing winner) cannot
        # double-charge the parent or release spawn depth twice.
        escrow_state = self.execution.plasticity.get("race_escrow")
        if isinstance(escrow_state, dict):
            already_settled = bool(escrow_state.get("governor_settled"))
            reserved = int(escrow_state.get("reserved", 0))
            spent = int(escrow_state.get("spent", 0))
            tool_reserved = float(escrow_state.get("tool_reserved", 0.0))
            tool_spent = float(escrow_state.get("tool_spent", 0.0))
            reclaimed = max(0, reserved - spent)
            tool_reclaimed = max(0.0, tool_reserved - tool_spent)
            governor = getattr(self.vm.kernel, "governor", None)
            reclaim = getattr(governor, "reclaim_escrow", None)
            governor_outcome = escrow_state.get("governor")
            settle_ok = already_settled
            if callable(reclaim) and not already_settled:
                try:
                    governor_outcome = dict(
                        reclaim(
                            reserved_tokens=reserved,
                            spent_tokens=spent,
                            reserved_tool_cost=tool_reserved,
                            spent_tool_cost=tool_spent,
                        )
                    )
                    settle_ok = True
                except Exception as exc:
                    governor_outcome = {"error": f"{type(exc).__name__}: {exc}"}
            elif not callable(reclaim):
                settle_ok = True
            if not escrow_state.get("depth_released") and hasattr(self.execution, "spawn_depth"):
                self.execution.spawn_depth = max(0, int(self.execution.spawn_depth) - 1)
            escrow_state = {
                **escrow_state,
                "reclaimed": reclaimed,
                "tool_reclaimed": tool_reclaimed,
                "governor": governor_outcome,
                "governor_settled": settle_ok,
                "depth_released": True,
                "status": "reclaimed",
            }
            self.execution.plasticity["race_escrow"] = escrow_state
            detail["escrow_reclaimed"] = reclaimed
            detail["tool_escrow_reclaimed"] = tool_reclaimed
            detail["escrow_already_settled"] = already_settled

        # 4. Append the failure and prune uncommitted leases.  The append-only
        # WAL is deliberately never rolled back.
        try:
            digest = self.vm.sink.put(
                "gauge_race_failure",
                {
                    "reason": reason,
                    "run_index": self.execution.run_index,
                    "traps": list(self.execution.traps),
                    "escrow": self.execution.plasticity.get("race_escrow"),
                },
                parent_hash=str(getattr(self.vm.kernel, "last_hash", "") or "") or None,
            )
            detail["sink_digest"] = digest
        except Exception as exc:  # sink unavailability must not mask the failure
            detail["sink_error"] = f"{type(exc).__name__}: {exc}"
        prune = getattr(self.vm.sink, "prune_losers", None)
        pruned = 0
        if callable(prune):
            for record in getattr(self.execution, "race_winners", {}).values():
                try:
                    pruned += int(
                        prune(
                            str(record.get("run_id", "")),
                            str(record.get("parent_hash", "")),
                            winner_lease_id="",
                        )
                    )
                except Exception:
                    continue
        detail["leases_pruned"] = pruned
        detail["decc_edges_cancelled"] = self._cancel_decc_edges(reason)

        self.execution.plasticity["fail_path"] = detail
        self.vm.result.plasticity = dict(self.execution.plasticity)
        return detail


class _CommitOps(_FailPathOps):
    """The sole workspace-apply and WAL winner-commit choke point."""

    def _commit_resources(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Apply winner edits and claim its lease, restoring edits on failure."""

        edits = tuple(record.get("edits", ()) or ())
        snapshot = None
        if edits:
            from early_agi.bench.gates import apply_edits, capture_snapshot, restore_snapshot

            allowed = tuple(str(item) for item in record.get("allowed_paths", ()))
            snapshot = capture_snapshot(self.vm.root, edits, allowed_paths=allowed)
            try:
                apply_edits(self.vm.root, edits, allowed_paths=allowed)
            except Exception:
                restore_snapshot(self.vm.root, snapshot)
                raise
        try:
            lease_id = str(record.get("lease_id", ""))
            claim = getattr(self.vm.sink, "claim_winner", None)
            if lease_id and callable(claim):
                claim(
                    lease_id,
                    winner_hash=str(record.get("hash", "")),
                    eta_cog=float(record.get("eta_cog", 0.0)),
                )
        except Exception:
            if snapshot is not None:
                from early_agi.bench.gates import restore_snapshot

                restore_snapshot(self.vm.root, snapshot)
            raise
        scan = getattr(self.execution, "scan_workspace", None)
        if edits and callable(scan):
            scan()
        return {
            "lease_id": str(record.get("lease_id", "")),
            "applied_files": [str(edit.path) for edit in edits],
        }

    def _op_commit_gate(self, args: dict[str, Any], _instruction: Instruction) -> dict[str, Any]:
        root = _root_ident(args.get("cert"))
        record = self.execution.race_winners.get(root or "") if root else None
        raw_cert = (record or {}).get("cert")
        try:
            certificate = _certificate(raw_cert)
            status = certificate.status.value
            # This is the only decision that can authorize workspace or WAL
            # winner commits.  Digest validity is mandatory at this boundary.
            if not can_commit(certificate, require_valid_digest=True):
                raise TrustBoundaryError(f"winner certificate is not committable: {status}")
            assert record is not None
            committed = self._commit_resources(record)
        except Exception as exc:
            status = "UNKNOWN"
            if isinstance(raw_cert, Certificate):
                status = raw_cert.status.value
            elif isinstance(raw_cert, Mapping):
                status = str(raw_cert.get("status", "UNKNOWN"))
            feedback = None
            if status == "REFUTED":
                feedback = {
                    "kind": "cegis_feedback",
                    "winner": root,
                    "counterexample": raw_cert.get("counterexample")
                    if isinstance(raw_cert, Mapping)
                    else None,
                }
            reason = str(exc) if isinstance(exc, TrustBoundaryError) else f"winner commit failed: {exc}"
            self._run_fail_path(
                args,
                reason=reason,
                extra={"status": status, "cegis_feedback": feedback},
            )
            if isinstance(exc, TrustBoundaryError):
                raise
            raise TrustBoundaryError(reason) from exc

        winner_hash = str(record.get("hash", ""))
        detail = {
            "committed": True,
            "status": certificate.status.value,
            "winner": root,
            "winner_hash": winner_hash,
            **committed,
        }
        self.execution.plasticity["commit_gate"] = detail
        self.vm.result.plasticity = dict(self.execution.plasticity)
        return detail
