"""Local stdio or loopback Streamable HTTP governance server."""

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--sink")
    parser.add_argument("--user-id")
    parser.add_argument("--agent-id")
    parser.add_argument("--allow-writes", action="store_true")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    from .server import create_server

    try:
        server = create_server(
            args.repo,
            sink_path=args.sink,
            user_id=args.user_id,
            agent_id=args.agent_id,
            allow_writes=args.allow_writes,
        )
    except ImportError as exc:
        parser.exit(2, f"{exc}\n")
    if args.transport == "stdio":
        server.run()
    else:
        server.run(transport="streamable-http", host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
