"""Launch a local A2A governance bridge."""

import argparse
import os


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--sink")
    parser.add_argument("--user-id")
    parser.add_argument("--agent-id")
    parser.add_argument("--allow-writes", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--base-url")
    args = parser.parse_args(argv)
    key = os.environ.get("NETRON_A2A_API_KEY")
    if args.host not in {"127.0.0.1", "::1", "localhost"} and not key:
        parser.error("non-loopback binding requires NETRON_A2A_API_KEY")
    try:
        import uvicorn

        from .server import create_app

        app = create_app(
            args.repo,
            base_url=args.base_url or f"http://{args.host}:{args.port}",
            api_key=key,
            allow_writes=args.allow_writes,
            sink_path=args.sink,
            user_id=args.user_id,
            agent_id=args.agent_id,
        )
    except ImportError:
        parser.exit(2, "A2A bridge requires: pip install 'early-agi[a2a]'\n")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
