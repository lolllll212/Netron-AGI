"""Dispatch explicit maintenance without changing the default demo."""

import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in {"solve", "bench", "trace"}:
        if args[0] == "solve":
            from .solve.solver import main as command
        elif args[0] == "bench":
            from .bench.cli import main as command
        else:
            from .gauge.cli import main as command

            return command(["trace", *args[1:]])
        return command(args[1:])
    if args and args[0] == "consolidate":
        from .core.consolidator import main as consolidate_main

        return consolidate_main(args[1:])
    from .demo import main as demo_main

    return demo_main(args)
