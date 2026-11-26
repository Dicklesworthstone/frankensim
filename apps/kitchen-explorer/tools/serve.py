#!/usr/bin/env python3
"""Minimal zero-dependency local static HTTP server for apps/kitchen-explorer."""
from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Serve apps/kitchen-explorer locally on 127.0.0.1.")
    ap.add_argument("--dir", type=Path, default=APP_DIR, help="Directory to serve (app root or staged publish dir).")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    ap.add_argument("--port", type=int, default=8787, help="Port number (default: 8787).")
    args = ap.parse_args(argv)

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(args.dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving {args.dir} at http://{args.host}:{args.port}/ (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
