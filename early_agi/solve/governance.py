"""Gauge VM host adapter for the solver's guarded external tool loop."""

from ..config import Settings
from ..core.entropy_sensor import EntanglementReport
from ..core.governor import CognitiveStepCost, Directive
from ..gauge.vm import GaugeVM


class SolveGovernance:
    def __init__(self, root, memory):
        self.memory = memory
        self.vm = GaugeVM(root, sink=memory.sink, settings=Settings())
        self.event("EPISTEMIC_PROBE")

    def event(self, directive, **details):
        if directive in Directive._value2member_map_:
            self.vm.execution.directive = Directive(directive)
        self.memory.event(directive, **details)

    def failed(self, adapter, tokens):
        self.event("RECALL_SINK", rollback=False)
        eta, directive = self.vm.kernel.governor.evaluate(
            0.0, CognitiveStepCost(discarded_tokens=tokens, tool_cost=1), EntanglementReport(0, 0, 1, False)
        )
        # Bounded fast rollback permits a coordinate shift even if recall was
        # selected by the governor's rolling stall policy.
        if directive in (Directive.SHIFT_COORDINATE, Directive.RECALL_SINK):
            self.event("SHIFT_COORDINATE", eta_cog=eta, tier="deep")
            adapter.shift()

    def close(self):
        self.vm.graph.close()
