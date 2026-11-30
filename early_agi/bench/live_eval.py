"""Backwards-compatible façade for opt-in live evaluation."""

from .live_eval_parts.cli import main as _main
from .live_eval_parts.execution import LiveArm, _live_attempt
from .live_eval_parts.helpers import BudgetRouter, evaluation_pack
from .live_eval_parts.reporting import run_live_evaluation

__all__ = ["BudgetRouter", "LiveArm", "_live_attempt", "evaluation_pack", "main", "run_live_evaluation"]


def main(argv=None):
    return _main(argv, run=run_live_evaluation)


if __name__ == "__main__":
    raise SystemExit(main())
