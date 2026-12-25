"""OpenCAM command-line interface (`opencam`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from opencam import __version__
from opencam.batch import default_25_fitting_variants, load_variants_file, run_batch
from opencam.cam import build_auto_project, calculate_project
from opencam.compat import inspect_stcp
from opencam.geometry import FittingParams, analyze_part, generate_fitting_step, load_part
from opencam.models import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import render_simulation_snapshot, simulate_setup


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_path = generate_fitting_step(out_dir / "fitting_m27.step", FittingParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)

    machine = get_machine_profile(args.machine)
    post_key = args.post or machine.default_postprocessor
    post = get_postprocessor(post_key)

    proj = build_auto_project(
        afr,
        part_file=step_path.name,
        machine_key=args.machine,
        postprocessor=post_key,
        engraving_text=args.engrave,
    )
    proj.save(out_dir / "fitting_m27.ocam.json")
    tps = calculate_project(proj, mesh=loaded.mesh)

    for setup in proj.setups:
        stp = tps[setup.id]
        nc = post.post_process(stp, machine, wcs_code=setup.wcs.code)
        nc_path = out_dir / f"fitting_m27_{setup.id}{post.file_extension}"
        nc_path.write_text(nc, encoding="utf-8")
        rep = verify_gcode(nc, dialect=post_key, machine=machine)
        sim = simulate_setup(setup, stp, proj, machine, include_mesh=True)
        snap = render_simulation_snapshot(sim, out_dir / f"fitting_m27_{setup.id}.png")
        print(
            f"[OK] {setup.name}: {nc_path.name} ({rep.line_count} lines, valid={rep.valid}, "
            f"removed={sim.removal_percent:.1f}%, collisions={len(sim.collisions)}, snapshot={snap.name})"
        )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    p = Path(args.file)
    if p.suffix.lower() == ".stcp":
        rep = inspect_stcp(p)
        print(rep.model_dump_json(indent=2))
        return 0
    loaded = load_part(p)
    afr = analyze_part(loaded)
    print(afr.model_dump_json(indent=2))
    return 0


def _cmd_process(args: argparse.Namespace) -> int:
    p = Path(args.file)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_part(p)
    afr = analyze_part(loaded)
    machine = get_machine_profile(args.machine)
    post_key = args.post or machine.default_postprocessor
    post = get_postprocessor(post_key)

    proj = build_auto_project(
        afr,
        part_file=str(p),
        machine_key=args.machine,
        postprocessor=post_key,
        hex_bar_stock=args.hex_bar,
        engraving_text=args.engrave,
        use_g71=args.g71,
        use_g76=args.g76,
    )
    proj.save(out_dir / f"{p.stem}.ocam.json")
    tps = calculate_project(proj, mesh=loaded.mesh)

    summary = []
    for setup in proj.setups:
        stp = tps[setup.id]
        nc = post.post_process(stp, machine, wcs_code=setup.wcs.code)
        nc_path = out_dir / f"{p.stem}_{setup.id}{post.file_extension}"
        nc_path.write_text(nc, encoding="utf-8")
        rep = verify_gcode(nc, dialect=post_key, machine=machine)
        sim = simulate_setup(setup, stp, proj, machine, include_mesh=True)
        render_simulation_snapshot(sim, out_dir / f"{p.stem}_{setup.id}.png")
        summary.append(
            {
                "setup": setup.id,
                "nc": str(nc_path),
                "lines": rep.line_count,
                "valid": rep.valid,
                "cycle_time_sec": stp.total_time_sec,
                "removal_percent": sim.removal_percent,
                "collisions": len(sim.collisions),
            }
        )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    if args.config:
        variants = load_variants_file(args.config)
    else:
        variants = default_25_fitting_variants()[: args.count]
    rep = run_batch(variants, args.out, render_snapshots=not args.no_snapshots)
    print(
        f"[BATCH DONE] {rep.succeeded}/{rep.total_variants} variants | "
        f"valid={rep.gcode_valid_count} | collision_free={rep.collision_free_count} | "
        f"elapsed={rep.total_elapsed_sec:.2f}s -> {Path(args.out) / 'batch_report.md'}"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("opencam.api.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _cmd_safety_gate(args: argparse.Namespace) -> int:
    from opencam.benchmarks import default_20_safety_gate_cases, run_safety_gate

    cases = default_20_safety_gate_cases()[: max(1, min(20, args.count))]
    rep = run_safety_gate(args.out, cases=cases)
    print(
        f"[SAFETY GATE] {rep.passed_cases}/{rep.total_cases} PASSED | "
        f"all_passed={rep.all_passed} | elapsed={rep.total_elapsed_sec:.2f}s -> "
        f"{Path(args.out) / 'safety_gate_report.md'}"
    )
    return 0 if rep.all_passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opencam", description="OpenCAM — Open-Source CNC CAM Platform")
    parser.add_argument("--version", action="version", version=f"opencam {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Generate reference M27x1.5 S32 fitting, calculate CAM, simulate, and export G-code")
    p_demo.add_argument("--machine", default="haas_sl30")
    p_demo.add_argument("--post", default=None)
    p_demo.add_argument("--engrave", default="OC-2026")
    p_demo.add_argument("--out", default="out/demo")
    p_demo.set_defaults(func=_cmd_demo)

    p_ins = sub.add_parser("inspect", help="Inspect STEP/STL/DXF geometry (AFR) or .stcp container metadata")
    p_ins.add_argument("file")
    p_ins.set_defaults(func=_cmd_inspect)

    p_proc = sub.add_parser("process", help="Run full Auto-CAM pipeline on a STEP/STL part")
    p_proc.add_argument("file")
    p_proc.add_argument("--machine", default="haas_sl30")
    p_proc.add_argument("--post", default=None)
    p_proc.add_argument("--hex-bar", action="store_true")
    p_proc.add_argument("--engrave", default="OC-2026")
    p_proc.add_argument("--g71", action="store_true")
    p_proc.add_argument("--g76", action="store_true")
    p_proc.add_argument("--out", default="out/process")
    p_proc.set_defaults(func=_cmd_process)

    p_batch = sub.add_parser("batch", help="Batch-generate N parametric variants with G-code, simulation, and reports")
    p_batch.add_argument("--config", default=None, help="Optional JSON list of BatchVariantSpec")
    p_batch.add_argument("--count", type=int, default=25, help="Number of built-in variants (up to 25)")
    p_batch.add_argument("--no-snapshots", action="store_true")
    p_batch.add_argument("--out", default="out/batch")
    p_batch.set_defaults(func=_cmd_batch)

    p_srv = sub.add_parser("serve", help="Launch interactive 3D Web CAM Studio (FastAPI + Three.js)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8760)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    p_sg = sub.add_parser("safety-gate", help="Run the 20-part Industrial Safety Gate benchmark (G-code + BVH/IPW)")
    p_sg.add_argument("--count", type=int, default=20)
    p_sg.add_argument("--out", default="out/safety_gate")
    p_sg.set_defaults(func=_cmd_safety_gate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
