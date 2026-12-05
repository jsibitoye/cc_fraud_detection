"""Run a local-only reviewer server with environment-provided credentials."""

from argparse import ArgumentParser
import os
from pathlib import Path

import uvicorn

from .server import Settings, create_app


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-run", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--web-build", type=Path, default=Path(__file__).resolve().parent / "web/dist")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Use a nonprivileged TCP port")
    names = ("REVIEWER_DATABASE_URL", "REVIEWER_OPERATOR_KEY", "REVIEWER_ANALYST_KEY")
    if any(not os.environ.get(name) for name in names):
        parser.error("Set REVIEWER_DATABASE_URL, REVIEWER_OPERATOR_KEY and REVIEWER_ANALYST_KEY")
    database, operator, analyst = (os.environ[name] for name in names)
    settings = Settings(database, args.model_run, args.web_build, args.work_dir, operator, analyst, args.port,
                        args.source, args.historical)
    uvicorn.run(create_app(settings), host="127.0.0.1", port=args.port, workers=1,
                proxy_headers=False, server_header=False, limit_concurrency=24, timeout_keep_alive=5)


if __name__ == "__main__":
    main()
