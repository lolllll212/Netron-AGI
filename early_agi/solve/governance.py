"""Gauge VM host adapter for the solver's guarded external tool loop."""

from contextlib import suppress

from ..config import Settings
from ..core.decc import DECC_FLAG_NEED_SHIFT, DeccHubRouter
from ..core.entropy_sensor import EntanglementReport
from ..core.governor import CognitiveStepCost, Directive
from ..gauge.vm import GaugeVM


class SolveGovernance:
    def __init__(
        self,
        root,
        memory,
        *,
        settings: Settings | None = None,
        learning_mode: str | None = None,
        decc_config=None,
    ):
        self.memory = memory
        mode = learning_mode or (settings.learning_mode if settings is not None else "legacy")
        vm_settings = settings if settings is not None else Settings(learning_mode=mode)
        if learning_mode is not None and vm_settings.learning_mode != mode:
            vm_settings = Settings(learning_mode=mode)
        self.learning_mode = vm_settings.learning_mode
        self.vm = GaugeVM(root, sink=memory.sink, settings=vm_settings)
        self._measured = False
        self.router: DeccHubRouter | None = (
            DeccHubRouter(
                ["local_retry", "recall_sink", "shift_deep"],
                config=decc_config,
                initial_logits={"local_retry": 0.4, "recall_sink": 0.0, "shift_deep": -0.4},
                initial_conductances={"local_retry": 0.65, "recall_sink": 0.50, "shift_deep": 0.45},
            )
            if self.learning_mode == "decc"
            else None
        )
        self.event("EPISTEMIC_PROBE")

    def event(self, directive, **details):
        if directive in Directive._value2member_map_:
            self.vm.execution.directive = Directive(directive)
        self.memory.event(directive, **details)

    def _truncation_error(self, explicit: float | None = None) -> float:
        if explicit is not None:
            return max(0.0, min(1.0, float(explicit)))
        if self.vm.execution.entanglement is not None:
            return float(self.vm.execution.entanglement.truncation_error)
        if not self._measured:
            self._measured = True
            with suppress(Exception):
                matrix = self.vm.opcodes._measure_workspace()
                if matrix is not None and matrix.size > 0:
                    self.vm.execution.entanglement = self.vm.backend.measure_entanglement(
                        matrix,
                        chi_max=self.vm.settings.chi_max,
                        tau=self.vm.settings.tau,
                    )
        if self.vm.execution.entanglement is None:
            return 0.0
        return float(self.vm.execution.entanglement.truncation_error)

    def select_recovery_action(
        self, *, truncation_error: float | None = None
    ) -> tuple[str | None, float, float, int]:
        if self.router is None:
            return "shift_deep", 1.0, 0.0, DECC_FLAG_NEED_SHIFT
        trunc = self._truncation_error(truncation_error)
        return self.router.select(truncation_error=trunc)

    def failed(
        self,
        adapter,
        tokens,
        *,
        truncation_error: float | None = None,
        capability_failure: bool = False,
    ):
        if self.learning_mode != "decc" or self.router is None:
            self.event("RECALL_SINK", rollback=False)
            eta, directive = self.vm.kernel.governor.evaluate(
                0.0,
                CognitiveStepCost(discarded_tokens=tokens, tool_cost=1),
                EntanglementReport(0, 0, 1, False),
            )
            # Bounded fast rollback permits a coordinate shift even if recall was
            # selected by the governor's rolling stall policy.
            if directive in (Directive.SHIFT_COORDINATE, Directive.RECALL_SINK):
                self.event("SHIFT_COORDINATE", eta_cog=eta, tier="deep")
                adapter.shift()
            return

        trunc = self._truncation_error(truncation_error)
        probs, _, _ = self.router.probabilities(["local_retry", "recall_sink"], truncation_error=trunc)
        failed_arm = max(probs, key=lambda k: probs[k]) if probs else "local_retry"
        next_arm, h_norm, flags = self.router.observe(
            failed_arm,
            reward=0.0,
            surprise=1.0,
            truncation_error=trunc,
        )
        report = EntanglementReport(
            spectral_entropy_bits=float(h_norm),
            truncation_error=trunc,
            effective_rank=max(1, round(trunc * 10) + 1),
            is_volume_law=(trunc > float(self.vm.settings.tau)),
        )
        eta, _directive = self.vm.kernel.governor.evaluate(
            0.0,
            CognitiveStepCost(discarded_tokens=tokens, tool_cost=1),
            report,
        )
        fast_tier_stall = bool(capability_failure) and getattr(adapter, "tier", None) == "fast"
        # Dual-entropy gating owns DECC escalation for patch failures, while fast-tier
        # format/no-op/duplicate-read aborts escalate immediately to the deep tier.
        should_shift = fast_tier_stall or bool(flags & DECC_FLAG_NEED_SHIFT) or next_arm == "shift_deep"
        if should_shift:
            details: dict[str, object] = {
                "eta_cog": eta,
                "tier": "deep",
                "truncation_error": round(trunc, 6),
                "entropy": round(float(h_norm), 6),
            }
            if fast_tier_stall:
                details["reason"] = "fast_capability_stall"
            self.event("SHIFT_COORDINATE", **details)
            adapter.shift()
        else:
            self.event(
                "RECALL_SINK",
                rollback=False,
                eta_cog=eta,
                tier="fast",
                next_action=next_arm,
                truncation_error=round(trunc, 6),
                entropy=round(float(h_norm), 6),
            )

    def succeeded(
        self,
        arm: str = "local_retry",
        *,
        eta_cog: float = 1.0,
        truncation_error: float | None = None,
    ) -> tuple[str | None, float, int]:
        if self.router is None:
            return None, 0.0, 0
        trunc = self._truncation_error(truncation_error)
        return self.router.observe(
            arm,
            reward=max(0.1, min(2.0, float(eta_cog))),
            surprise=0.0,
            truncation_error=trunc,
        )

    def close(self):
        self.vm.graph.close()
