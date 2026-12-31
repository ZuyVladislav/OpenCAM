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
    data_dir = ROOT / "opencam" / "data"
    wasm_path = frontend_dir / "wasm" / "opencam_sim.wasm"
    if not wasm_path.is_file():
        raise FileNotFoundError(f"Missing compiled WASM simulation module: {wasm_path}")
    if not (data_dir / "robots" / "catalog.yaml").is_file():
        raise FileNotFoundError(f"Missing robot catalog YAML: {data_dir / 'robots' / 'catalog.yaml'}")
    if not (data_dir / "tooling" / "iso1832_catalog.yaml").is_file():
        raise FileNotFoundError(f"Missing ISO-1832 tooling catalog YAML: {data_dir / 'tooling' / 'iso1832_catalog.yaml'}")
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
        "--add-data",
        f"{data_dir}{sep}opencam/data",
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
        "--hidden-import",
        "opencam.cad.step_doctor",
        "--hidden-import",
        "opencam.cam.adaptive_rest",
        "--hidden-import",
        "opencam.cam.cutting_physics",
        "--hidden-import",
        "opencam.cam.probing",
        "--hidden-import",
        "opencam.cam.shopfloor_edit",
        "--hidden-import",
        "opencam.cam.true_shape_nesting",
        "--hidden-import",
        "opencam.models.fixture_assembly",
        "--hidden-import",
        "opencam.models.iso1832_tooling",
        "--hidden-import",
        "opencam.robotics",
        "--hidden-import",
        "opencam.simulation.cimco_light",
        "--hidden-import",
        "opencam.simulation.gcode_simulator",
        "--hidden-import",
        "opencam.tutorials.catalog",
        "--collect-all",
        "opencam",
        "--collect-data",
        "ezdxf",
        "--collect-submodules",
        "ezdxf",
        "--collect-submodules",
        "OCP",
        "--collect-binaries",
        "OCP",
        "--collect-binaries",
        "pyclipr",
        "--collect-binaries",
        "shapely",
        "--collect-binaries",
        "scipy",
        "--collect-binaries",
        "opencamlib",
        str(entry),
    ]
    print("Running PyInstaller sidecar build...")
    run_kwargs = {"check": True, "cwd": str(ROOT)}
    if os.name == "nt":
        run_kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    subprocess.run(cmd, **run_kwargs)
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
