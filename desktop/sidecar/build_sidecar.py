"""Reproducible standalone sidecar builder (PyInstaller --onedir) for Windows/Linux desktop bundles."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def build_sidecar(out_dir: Path, work_dir: Path) -> Path:
    sep = ";" if os.name == "nt" else ":"
    frontend_dir = ROOT / "frontend"
    entry = ROOT / "desktop" / "sidecar" / "entry.py"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "opencam-server",
        "--distpath",
        str(out_dir),
        "--workpath",
        str(work_dir / "build"),
        "--specpath",
        str(work_dir),
        "--add-data",
        f"{frontend_dir}{sep}frontend",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.protocols.websockets.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
        "--hidden-import",
        "opencam_sim",
        "--collect-all",
        "opencam",
        "--collect-submodules",
        "OCP",
        "--collect-binaries",
        "OCP",
        "--collect-binaries",
        "pyclipr",
        "--collect-binaries",
        "opencamlib",
        str(entry),
    ]
    print("Running PyInstaller sidecar build...")
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    return out_dir / "opencam-server"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OpenCAM standalone sidecar bundle")
    parser.add_argument("--out", default=str(ROOT / "dist" / "standalone"))
    parser.add_argument("--work", default=str(ROOT / "build" / "sidecar"))
    parser.add_argument("--desktop-bin", default=None, help="Optional path to compiled opencam-desktop binary")
    args = parser.parse_args()

    out_dir = Path(args.out)
    work_dir = Path(args.work)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    sidecar_dir = build_sidecar(out_dir, work_dir)
    if args.desktop_bin:
        src = Path(args.desktop_bin)
        if src.exists():
            shutil.copy2(src, out_dir / src.name)
            print(f"Copied desktop launcher -> {out_dir / src.name}")
    print(f"Standalone bundle ready at: {out_dir} (sidecar: {sidecar_dir})")


if __name__ == "__main__":
    main()
