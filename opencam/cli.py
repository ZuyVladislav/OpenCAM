"""OpenCAM command-line interface (`opencam`)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from opencam import __version__
from opencam.batch import default_25_fitting_variants, load_variants_file, run_batch
from opencam.cam import NestingConfig, build_auto_project, calculate_project
from opencam.compat import inspect_stcp
from opencam.geometry import FittingParams, analyze_part, generate_fitting_step, load_part
from opencam.models import CostParameters, get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode, verify_iso6983
from opencam.postprocessors.verifier import evaluate_release_gate, extract_expected_tap_specs
from opencam.service import OpenCAMService
from opencam.simulation import render_simulation_snapshot, simulate_setup
from opencam.simulation.backplotter import SUPPORTED_BACKPLOT_DIALECTS


def _mesh_to_part_tuple(mesh: object) -> tuple[list[float], list[int]] | None:
    if mesh is None or not hasattr(mesh, "vertices") or not hasattr(mesh, "faces"):
        return None
    verts = getattr(mesh, "vertices", None)
    faces = getattr(mesh, "faces", None)
    if verts is None or faces is None or len(verts) == 0:
        return None
    import numpy as np

    return (
        np.asarray(verts, dtype=np.float32).ravel().tolist(),
        np.asarray(faces, dtype=np.uint32).ravel().tolist(),
    )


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
    part_mesh_tuple = _mesh_to_part_tuple(loaded.mesh)
    allow_draft = bool(getattr(args, "allow_draft", False))
    any_blocked = False

    for setup in proj.setups:
        stp = tps[setup.id]
        nc = post.post_process(stp, machine, wcs_code=setup.wcs.code)
        expected_taps = extract_expected_tap_specs(stp)
        rep = verify_gcode(nc, dialect=post_key, machine=machine, expected_tap_specs=expected_taps or None)
        iso_rep = verify_iso6983(nc, dialect=post_key, machine=machine)
        sim = simulate_setup(setup, stp, proj, machine, include_mesh=True, part_mesh=part_mesh_tuple)
        syntax_errs = [f"{i.code}: {i.message}" for i in rep.issues if i.severity == "error"]
        iso_errs = [f"{i.code}: {i.message}" for i in iso_rep.issues if i.severity == "error"]
        op_warns = [w for op in stp.operations for w in (op.warnings or [])]
        extra_fail = [
            w
            for w in op_warns
            if any(
                tok in w.upper()
                for tok in ("BORING_BAR_COLLISION", "UNREACHABLE", "REWIND_COLLISION_BLOCKED", "COLLISION BLOCK(S)")
            )
        ]
        verify_dial = getattr(post, "base_dialect", post_key)
        # NEW-P0-05 / NEW-P0-09: Run the EXACT SAME final emitted-NC physical audit as OpenCAMService.postprocess
        # (baseline signature + kinematic simulation + TriangleBvh mill/drill cone gouge + stock + fixture assembly)
        cli_svc = OpenCAMService(workspace_dir=out_dir)
        from opencam.service import _PartSession, _ProjectSession

        part_key_cli = "__cli_part__"
        cli_svc._parts[part_key_cli] = _PartSession(part_id=part_key_cli, loaded=loaded, analysis=afr)
        cli_sess = _ProjectSession(project_id="__cli_proj__", project=proj, part_id=part_key_cli)
        final_nc_fails, final_nc_not_ver, final_nc_incomp = cli_svc._audit_final_emitted_gcode_geometry(
            cli_sess, setup, stp, machine, nc, verify_dial, None
        )
        extra_fail.extend(final_nc_fails)
        sim_run_cli = bool(getattr(sim, "native_rust_verified", True)) and sim.release_gate != "NOT_VERIFIED"
        up_gate_cli: str = sim.release_gate
        up_reasons_cli = list(sim.release_gate_reasons)
        if final_nc_not_ver:
            sim_run_cli = False
            if up_gate_cli != "FAIL":
                up_gate_cli = "NOT_VERIFIED"
            up_reasons_cli.extend(final_nc_not_ver)
        gate_status, gate_reasons = evaluate_release_gate(
            syntax_valid=rep.valid,
            syntax_errors=syntax_errs,
            iso_valid=iso_rep.valid,
            iso_errors=iso_errs,
            simulation_run=sim_run_cli,
            collision_free=bool(sim.collision_free) and len(sim.collisions) == 0,
            collision_messages=[f"{c.code}: {c.message}" for c in sim.collisions[:10]],
            gouge_free=bool(sim.gouge_free),
            gouge_count=int(sim.deviation_map.gouge_count) if sim.deviation_map is not None else 0,
            max_gouge_mm=float(sim.deviation_map.max_gouge_mm) if sim.deviation_map is not None else 0.0,
            incomplete_reasons=final_nc_incomp,
            extra_fail_reasons=extra_fail,
            upstream_gate=up_gate_cli,  # type: ignore[arg-type]
            upstream_reasons=up_reasons_cli,
        )
        blocked = (gate_status != "PASS") and not allow_draft
        snap = render_simulation_snapshot(sim, out_dir / f"fitting_m27_{setup.id}.png")
        if not blocked:
            nc_path = out_dir / f"fitting_m27_{setup.id}{post.file_extension}"
            nc_path.write_text(nc, encoding="utf-8")
            print(
                f"[OK] {setup.name}: {nc_path.name} ({rep.line_count} lines, valid={rep.valid}, "
                f"gate={gate_status}, removed={sim.removal_percent:.1f}%, "
                f"collisions={len(sim.collisions)}, snapshot={snap.name})"
            )
        else:
            any_blocked = True
            print(
                f"[BLOCKED] {setup.name}: release_gate={gate_status} "
                f"(reasons={gate_reasons[:3]}, collisions={len(sim.collisions)}, snapshot={snap.name})",
                file=sys.stderr,
            )
    return 2 if any_blocked else 0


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
    part_mesh_tuple = _mesh_to_part_tuple(loaded.mesh)
    allow_draft = bool(getattr(args, "allow_draft", False))
    any_blocked = False

    summary = []
    for setup in proj.setups:
        stp = tps[setup.id]
        # NEW-P0-09: Verify G-code, run full simulation (with part_mesh), and evaluate release_gate
        # BEFORE ever writing .nc to disk. Never emit unverified/colliding NC unless --allow-draft is set.
        nc = post.post_process(stp, machine, wcs_code=setup.wcs.code)
        expected_taps = extract_expected_tap_specs(stp)
        rep = verify_gcode(nc, dialect=post_key, machine=machine, expected_tap_specs=expected_taps or None)
        iso_rep = verify_iso6983(nc, dialect=post_key, machine=machine)
        sim = simulate_setup(setup, stp, proj, machine, include_mesh=True, part_mesh=part_mesh_tuple)
        syntax_errs = [f"{i.code}: {i.message}" for i in rep.issues if i.severity == "error"]
        iso_errs = [f"{i.code}: {i.message}" for i in iso_rep.issues if i.severity == "error"]
        op_warns = [w for op in stp.operations for w in (op.warnings or [])]
        extra_fail = [
            w
            for w in op_warns
            if any(
                tok in w.upper()
                for tok in ("BORING_BAR_COLLISION", "UNREACHABLE", "REWIND_COLLISION_BLOCKED", "COLLISION BLOCK(S)")
            )
        ]
        verify_dial = getattr(post, "base_dialect", post_key)
        # NEW-P0-05 / NEW-P0-09: Run the EXACT SAME final emitted-NC physical audit as OpenCAMService.postprocess
        # (baseline signature + kinematic simulation + TriangleBvh mill/drill cone gouge + stock + fixture assembly)
        cli_svc = OpenCAMService(workspace_dir=out_dir)
        from opencam.service import _PartSession, _ProjectSession

        part_key_cli = "__cli_part__"
        cli_svc._parts[part_key_cli] = _PartSession(part_id=part_key_cli, loaded=loaded, analysis=afr)
        cli_sess = _ProjectSession(project_id="__cli_proj__", project=proj, part_id=part_key_cli)
        final_nc_fails, final_nc_not_ver, final_nc_incomp = cli_svc._audit_final_emitted_gcode_geometry(
            cli_sess, setup, stp, machine, nc, verify_dial, None
        )
        extra_fail.extend(final_nc_fails)
        sim_run_cli = bool(getattr(sim, "native_rust_verified", True)) and sim.release_gate != "NOT_VERIFIED"
        up_gate_cli: str = sim.release_gate
        up_reasons_cli = list(sim.release_gate_reasons)
        if final_nc_not_ver:
            sim_run_cli = False
            if up_gate_cli != "FAIL":
                up_gate_cli = "NOT_VERIFIED"
            up_reasons_cli.extend(final_nc_not_ver)
        gate_status, gate_reasons = evaluate_release_gate(
            syntax_valid=rep.valid,
            syntax_errors=syntax_errs,
            iso_valid=iso_rep.valid,
            iso_errors=iso_errs,
            simulation_run=sim_run_cli,
            collision_free=bool(sim.collision_free) and len(sim.collisions) == 0,
            collision_messages=[f"{c.code}: {c.message}" for c in sim.collisions[:10]],
            gouge_free=bool(sim.gouge_free),
            gouge_count=int(sim.deviation_map.gouge_count) if sim.deviation_map is not None else 0,
            max_gouge_mm=float(sim.deviation_map.max_gouge_mm) if sim.deviation_map is not None else 0.0,
            incomplete_reasons=final_nc_incomp,
            extra_fail_reasons=extra_fail,
            upstream_gate=up_gate_cli,  # type: ignore[arg-type]
            upstream_reasons=up_reasons_cli,
        )
        blocked = (gate_status != "PASS") and not allow_draft
        nc_written: str | None = None
        if not blocked:
            nc_path = out_dir / f"{p.stem}_{setup.id}{post.file_extension}"
            nc_path.write_text(nc, encoding="utf-8")
            nc_written = str(nc_path)
        else:
            any_blocked = True

        render_simulation_snapshot(sim, out_dir / f"{p.stem}_{setup.id}.png")
        summary.append(
            {
                "setup": setup.id,
                "nc": nc_written,
                "gcode_blocked": blocked,
                "release_gate": gate_status,
                "release_gate_reasons": gate_reasons,
                "lines": rep.line_count,
                "valid": bool(rep.valid and gate_status == "PASS"),
                "cycle_time_sec": stp.total_time_sec,
                "removal_percent": sim.removal_percent,
                "collisions": len(sim.collisions),
                "gouge_free": bool(sim.gouge_free),
            }
        )
    print(json.dumps(summary, indent=2))
    return 2 if any_blocked else 0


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


def _cmd_backplot(args: argparse.Namespace) -> int:
    nc_path = Path(args.nc_file)
    if not nc_path.is_file():
        print(f"Error: NC file not found: {nc_path}", file=sys.stderr)
        return 1
    gcode_text = nc_path.read_text(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory(prefix="opencam_cli_bp_") as tmp_ws:
        svc = OpenCAMService(workspace_dir=tmp_ws)
        try:
            res = svc.backplot_gcode(
                gcode_text,
                dialect=args.dialect,
                machine_key=args.machine,
                include_mesh=bool(args.include_mesh),
                filename=nc_path.name,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    summary = {
        "file": str(nc_path),
        "valid": res.valid,
        "dialect": res.dialect,
        "is_mill_3axis": res.is_mill_3axis,
        "line_count": res.line_count,
        "motion_blocks": res.motion_blocks,
        "frame_count": len(res.frames),
        "subprogram_calls": res.subprogram_calls,
        "expanded_blocks": res.expanded_blocks,
        "arcs_count": res.arcs_count,
        "tool_changes": res.tool_changes,
        "cycles_detected": res.cycles_detected,
        "bounds": res.bounds.model_dump(),
        "cutting_bounds": res.cutting_bounds.model_dump(),
        "issues": [iss.model_dump() for iss in res.issues],
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(res.model_dump_json(indent=2), encoding="utf-8")
        summary["json_out"] = str(out_p)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if res.valid else 1


def _cmd_setup_sheet(args: argparse.Namespace) -> int:
    step_path = Path(args.step_file)
    if not step_path.is_file():
        print(f"Error: CAD file not found: {step_path}", file=sys.stderr)
        return 1
    out_path = Path(args.out)
    fmt = args.format
    if fmt is None:
        fmt = "json" if out_path.suffix.lower() == ".json" else "html"
    currency = str(args.currency).strip().upper()

    with tempfile.TemporaryDirectory(prefix="opencam_cli_sheet_") as tmp_ws:
        svc = OpenCAMService(workspace_dir=tmp_ws)
        try:
            imported = svc.import_part(step_path)
            machine_key = args.machine or ("haas_sl30" if imported.analysis.is_rotational else "haas_vf2_mill")
            planned = svc.plan_operations(
                imported.part_id,
                machine_key=machine_key,
                postprocessor=args.post,
            )
            svc.generate_toolpath(planned.project_id)
            svc.simulate(planned.project_id, include_mesh=False)
            cost_params = CostParameters(
                batch_size=args.batch_size,
                machine_hourly_rate=args.machine_rate,
                currency=currency,
            )
            econ = svc.get_manufacturing_economics(planned.project_id, cost_params=cost_params)
            sheet = svc.generate_setup_sheet(
                planned.project_id,
                fmt=fmt,
                lang=args.lang,
                paper=args.paper,
                cost_params=cost_params,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(sheet, str):
        out_path.write_text(sheet, encoding="utf-8")
    else:
        out_path.write_text(sheet.model_dump_json(indent=2), encoding="utf-8")

    summary = {
        "file": str(step_path),
        "out": str(out_path),
        "format": fmt,
        "lang": args.lang,
        "paper": args.paper,
        "currency": econ.currency,
        "machine": machine_key,
        "setups": len(planned.project.setups),
        "batch_size": econ.batch_size,
        "total_cost_per_part": econ.total_cost_per_part,
        "total_batch_cost": econ.total_batch_cost,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_nest(args: argparse.Namespace) -> int:
    step_path = Path(args.step_file)
    if not step_path.is_file():
        print(f"Error: CAD file not found: {step_path}", file=sys.stderr)
        return 1
    out_dir = Path(args.out)

    with tempfile.TemporaryDirectory(prefix="opencam_cli_nest_") as tmp_ws:
        svc = OpenCAMService(workspace_dir=tmp_ws)
        try:
            imported = svc.import_part(step_path)
            machine_key = args.machine or "haas_vf2_mill"
            planned = svc.plan_operations(
                imported.part_id,
                machine_key=machine_key,
                postprocessor=args.post,
            )
            svc.generate_toolpath(planned.project_id)
            cfg = NestingConfig(
                part_count=args.count,
                sheet_width_mm=args.sheet_width,
                sheet_depth_mm=args.sheet_depth,
                clearance_mm=args.clearance,
                layout_mode=args.layout,
                output_mode=args.mode,
                base_wcs=args.base_wcs,
                consolidate_tools=not args.no_consolidate,
                postprocessor=args.post,
            )
            res = svc.nest_project(planned.project_id, config=cfg)
            post_obj, _ = svc._resolve_postprocessor(args.post or planned.project.postprocessor)
            ext = post_obj.file_extension
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    nc_path = out_dir / f"{step_path.stem}_nested_{args.mode}{ext}"
    nc_path.write_text(res.gcode, encoding="utf-8")

    report_path = out_dir / f"{step_path.stem}_nesting_report.json"
    report_payload = res.model_dump()
    report_payload["nc_file"] = str(nc_path)
    report_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "file": str(step_path),
        "machine": machine_key,
        "dialect": res.dialect,
        "output_mode": res.output_mode,
        "layout_mode": res.layout_mode,
        "consolidate_tools": res.consolidate_tools,
        "requested_parts": res.requested_parts,
        "placed_parts": res.placed_parts,
        "utilization_pct": res.utilization_pct,
        "tool_changes_without_consolidation": res.tool_changes_without_consolidation,
        "tool_changes_actual": res.tool_changes_actual,
        "tool_changes_saved": res.tool_changes_saved,
        "estimated_time_saved_sec": res.estimated_time_saved_sec,
        "valid": res.verification.valid,
        "backplot_valid": res.backplot_valid,
        "nc_file": str(nc_path),
        "report_file": str(report_path),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if (res.verification.valid and res.backplot_valid and res.placed_parts > 0) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opencam", description="OpenCAM — Open-Source CNC CAM Platform")
    parser.add_argument("--version", action="version", version=f"opencam {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Generate reference M27x1.5 S32 fitting, calculate CAM, simulate, and export G-code")
    p_demo.add_argument("--machine", default="haas_sl30")
    p_demo.add_argument("--post", default=None)
    p_demo.add_argument("--engrave", default="OC-2026")
    p_demo.add_argument("--allow-draft", action="store_true", help="Write NC file even when release_gate != PASS")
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
    p_proc.add_argument("--allow-draft", action="store_true", help="Write NC file even when release_gate != PASS")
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

    p_bp = sub.add_parser("backplot", help="Independently parse, 3D-backplot, and verify any CNC G-code file")
    p_bp.add_argument("nc_file", help="Path to NC program (.nc, .mpf, .eia, .min, .h)")
    p_bp.add_argument(
        "--dialect",
        default="auto",
        choices=("auto", *SUPPORTED_BACKPLOT_DIALECTS),
        help="Controller dialect (default: auto-detect)",
    )
    p_bp.add_argument("--machine", default=None, help="Optional machine profile key for envelope checks")
    p_bp.add_argument("--include-mesh", action="store_true", help="Include Dexel stock removal mesh in --json-out")
    p_bp.add_argument("--json-out", default=None, help="Optional file path to write full BackplotResult JSON")
    p_bp.set_defaults(func=_cmd_backplot)

    p_sheet = sub.add_parser("setup-sheet", help="Generate printable CNC setup sheet (HTML/JSON) with Taylor Economics")
    p_sheet.add_argument("step_file", help="Path to CAD file (.step/.stp/.stl/.dxf)")
    p_sheet.add_argument("--out", required=True, help="Output file path (.html or .json)")
    p_sheet.add_argument("--lang", default="en", choices=("en", "ru"), help="Setup sheet language (en or ru)")
    p_sheet.add_argument("--currency", default="USD", help="Cost currency code (e.g. USD, EUR, RUB)")
    p_sheet.add_argument("--paper", default="a4_landscape", choices=("a4_landscape", "a4_portrait"))
    p_sheet.add_argument("--format", default=None, choices=("html", "json"), help="Output format (auto from --out extension)")
    p_sheet.add_argument("--machine", default=None, help="Optional CNC machine profile key")
    p_sheet.add_argument("--post", default=None, help="Optional postprocessor key")
    p_sheet.add_argument("--batch-size", type=int, default=100, help="Production batch size for Taylor Economics")
    p_sheet.add_argument("--machine-rate", type=float, default=65.0, help="Machine hourly rate in selected currency")
    p_sheet.set_defaults(func=_cmd_setup_sheet)

    p_nest = sub.add_parser("nest", help="Multi-part fixture plate nesting with Multi-WCS & tool-change consolidation")
    p_nest.add_argument("step_file", help="Path to CAD file (.step/.stp/.stl/.dxf)")
    p_nest.add_argument("--count", type=int, default=4, help="Number of parts to nest (1..64)")
    p_nest.add_argument("--mode", default="multi_wcs", choices=("single_wcs", "multi_wcs"), help="WCS output mode")
    p_nest.add_argument("--out", default="out/nest", help="Output directory for nested NC and JSON report")
    p_nest.add_argument("--layout", default="grid", choices=("grid", "compact_2d"), help="2D packing algorithm")
    p_nest.add_argument("--sheet-width", type=float, default=400.0, help="Fixture plate / sheet X width (mm)")
    p_nest.add_argument("--sheet-depth", type=float, default=300.0, help="Fixture plate / sheet Y depth (mm)")
    p_nest.add_argument("--clearance", type=float, default=12.0, help="Inter-part clearance (mm)")
    p_nest.add_argument("--base-wcs", default="G54", help="Starting work offset (G54..G59, G54.1 P1..)")
    p_nest.add_argument("--no-consolidate", action="store_true", help="Disable tool-change consolidation")
    p_nest.add_argument("--machine", default=None, help="Machine profile key (default: haas_vf2_mill)")
    p_nest.add_argument("--post", default=None, help="Optional postprocessor key")
    p_nest.set_defaults(func=_cmd_nest)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
