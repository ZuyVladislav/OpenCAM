"""Standalone PyInstaller entrypoint for the bundled OpenCAM Studio backend sidecar."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

from opencam.api.server import create_app


def _default_workspace() -> Path:
    env_ws = os.environ.get("OPENCAM_WORKSPACE")
    if env_ws:
        return Path(env_ws)
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "OpenCAM" / "workspace"
    return Path.home() / ".opencam" / "workspace"


def main() -> None:
    parser = argparse.ArgumentParser(prog="opencam-server", description="OpenCAM Studio Standalone Sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8760)
    parser.add_argument("--workspace", default=None)
    args = parser.parse_args()

    ws = Path(args.workspace) if args.workspace else _default_workspace()
    ws.mkdir(parents=True, exist_ok=True)
    app = create_app(workspace_dir=ws)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
