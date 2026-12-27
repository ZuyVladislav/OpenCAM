"""50-Part Industrial STEP x 9-Controller Parity Benchmark & SprutCAM 20 Export Pack (v3.6).

Spans 16 distinct CAD part families (shafts, bushings, fittings, nuts, pulleys,
taper spindles, cross-drilled hubs, eccentric cams, flanges, pocket plates,
deep-pocket HSM housings, sculpted 3D molds, slotted manifolds, multi-face prisms,
3+2 tilted blocks, and impeller cones) across all 9 supported CNC controller dialects:
haas, fanuc, sinumerik, baltsystem, heidenhain, mazak, okuma, brother, syntec.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from opencam.cam import build_auto_project, calculate_project, optimize_setup_path
from opencam.geometry import (
    BushingParams,
    CrossDrilledHubParams,
    DeepPocketHousingParams,
    EccentricCamParams,
    FittingParams,
    FlangeParams,
    GroovedPulleyParams,
    ImpellerConeParams,
    MultiFacePrismParams,
    PocketPlateParams,
    SculptedMoldParams,
    ShaftParams,
    SlottedManifoldParams,
    TaperSpindleParams,
    ThreadedNutParams,
    TiltedBlockParams,
    analyze_part,
    generate_bushing_step,
    generate_cross_drilled_hub_step,
    generate_deep_pocket_housing_step,
    generate_eccentric_cam_step,
    generate_fitting_step,
    generate_flange_step,
    generate_grooved_pulley_step,
    generate_impeller_cone_step,
    generate_multi_face_prism_step,
    generate_pocket_plate_step,
    generate_sculpted_mold_step,
    generate_shaft_step,
    generate_slotted_manifold_step,
    generate_taper_spindle_step,
    generate_threaded_nut_step,
    generate_tilted_block_step,
    load_part,
)
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import backplot_gcode, estimate_gcode_cycle_time, simulate_setup

ALL_9_DIALECTS: tuple[str, ...] = (
    "haas",
    "fanuc",
    "sinumerik",
    "baltsystem",
    "heidenhain",
    "mazak",
    "okuma",
    "brother",
    "syntec",
)


class Parity50CaseSpec(BaseModel):
    case_id: str
    family: str
    category: str
    machine_key: str
    primary_dialect: str
    part_params: dict[str, Any] = Field(default_factory=dict)
    use_g71: bool = False
    use_g76: bool = False
    use_tnrc: bool = False
    engraving_text: str = ""
    two_sided_wcs: bool = False


class Parity50CaseResult(BaseModel):
    case_id: str
    family: str
    category: str
    machine_key: str
    primary_dialect: str
    step_file: str
    passed: bool
    dialects_checked: int
    dialects_passed: int
    exported_nc_files: int
    collision_free: bool
    collision_count: int = 0
    max_gouge_mm: float = 0.0
    cycle_time_sec: float = 0.0
    path_opt_delta_pct: float = 0.0
    failure_reasons: list[str] = Field(default_factory=list)


class Parity50Report(BaseModel):
    version: str = "3.6.0"
    total_cases: int
    passed_cases: int
    all_passed: bool
    total_dialect_checks: int
    passed_dialect_checks: int
    total_exported_nc_files: int
    max_gouge_mm: float
    total_elapsed_sec: float
    cases: list[Parity50CaseResult] = Field(default_factory=list)


def default_50_sprutcam_parity_cases() -> list[Parity50CaseSpec]:
    """Return 50 diverse industrial STEP parts covering turning, mill-turn, 2.5D, 3D, 3+2 & 5-axis."""
    specs: list[Parity50CaseSpec] = []

    def add(cid: str, fam: str, cat: str, mach: str, dial: str, params: dict[str, Any] | None = None, **kw: Any) -> None:
        specs.append(
            Parity50CaseSpec(
                case_id=cid,
                family=fam,
                category=cat,
                machine_key=mach,
                primary_dialect=dial,
                part_params=params or {},
                **kw,
            )
        )

    # 1..5 Stepped shafts (turning)
    for i in range(5):
        add(f"P{i+1:02d}_shaft_{i+1}", "shaft", "turning", "fanuc_0itf_turnmill", "fanuc", use_g71=(i % 2 == 0))
    # 6..10 Bushings (ID boring + grooves)
    for i in range(5):
        add(f"P{i+6:02d}_bushing_{i+1}", "bushing", "turning", "sinumerik_840d_turnmill", "sinumerik")
    # 11..15 Fittings DE-2027 (thread + hex C-axis + engraving)
    for i in range(5):
        add(
            f"P{i+11:02d}_fitting_{i+1}",
            "fitting",
            "millturn",
            "haas_sl30",
            "haas",
            use_g71=True,
            use_g76=(i % 2 == 1),
            use_tnrc=(i == 0),
            engraving_text=f"F{i+1:02d}",
        )
    # 16..18 Threaded nuts
    for i in range(3):
        add(f"P{i+16:02d}_nut_{i+1}", "threaded_nut", "turning", "baltsystem_nc210_lathe", "baltsystem")
    # 19..21 Grooved pulleys
    for i in range(3):
        add(f"P{i+19:02d}_pulley_{i+1}", "grooved_pulley", "turning", "okuma_multus_u3000", "okuma")
    # 22..24 Taper spindles
    for i in range(3):
        add(f"P{i+22:02d}_taper_{i+1}", "taper_spindle", "turning", "mazak_integrex_i200", "mazak")
    # 25..27 Cross-drilled hubs
    for i in range(3):
        add(f"P{i+25:02d}_hub_{i+1}", "cross_drilled_hub", "millturn", "syntec_22ta_turnmill", "syntec")
    # 28..30 Eccentric cams
    for i in range(3):
        add(f"P{i+28:02d}_cam_{i+1}", "eccentric_cam", "millturn", "haas_sl30", "haas")
    # 31..35 Flanges (2.5D bolt-hole circles)
    for i in range(5):
        add(f"P{i+31:02d}_flange_{i+1}", "flange", "mill_25d", "baltsystem_nc310_mill", "baltsystem")
    # 36..39 Pocket plates (incl. 2-sided G54/G55 flips)
    for i in range(4):
        add(f"P{i+36:02d}_plate_{i+1}", "pocket_plate", "mill_25d", "haas_vf2_mill", "fanuc", two_sided_wcs=(i >= 2))
    # 40..42 Deep pocket housings (HSM)
    for i in range(3):
        add(f"P{i+40:02d}_deep_pocket_{i+1}", "deep_pocket_housing", "hsm_mill", "haas_vf2_mill", "haas")
    # 43..45 Sculpted 3D molds
    for i in range(3):
        add(f"P{i+43:02d}_mold_{i+1}", "sculpted_mold", "mill_3d", "brother_speedio_s700", "brother")
    # 46..47 Slotted manifolds
    for i in range(2):
        add(f"P{i+46:02d}_manifold_{i+1}", "slotted_manifold", "mill_25d", "haas_vf2_mill", "haas")
    # 48 Multi-face prism (3+2)
    add("P48_prism_3plus2", "multi_face_prism", "mill_3plus2", "heidenhain_tnc640_5axis", "heidenhain")
    # 49 Tilted block (3+2)
    add("P49_tilted_3plus2", "tilted_block", "mill_3plus2", "dmu50_5axis", "sinumerik")
    # 50 Impeller cone (5-axis preview)
    add("P50_impeller_cone", "impeller_cone", "mill_5axis", "okuma_mu5000v_5axis", "okuma")

    assert len(specs) == 50, f"Expected 50 cases, got {len(specs)}"
    return specs


def _gen_step(spec: Parity50CaseSpec, out_path: Path) -> Path:
    fam, p = spec.family, spec.part_params
    dispatch = {
        "shaft": (generate_shaft_step, ShaftParams),
        "bushing": (generate_bushing_step, BushingParams),
        "fitting": (generate_fitting_step, FittingParams),
        "threaded_nut": (generate_threaded_nut_step, ThreadedNutParams),
        "grooved_pulley": (generate_grooved_pulley_step, GroovedPulleyParams),
        "taper_spindle": (generate_taper_spindle_step, TaperSpindleParams),
        "cross_drilled_hub": (generate_cross_drilled_hub_step, CrossDrilledHubParams),
        "eccentric_cam": (generate_eccentric_cam_step, EccentricCamParams),
        "flange": (generate_flange_step, FlangeParams),
        "pocket_plate": (generate_pocket_plate_step, PocketPlateParams),
        "deep_pocket_housing": (generate_deep_pocket_housing_step, DeepPocketHousingParams),
        "sculpted_mold": (generate_sculpted_mold_step, SculptedMoldParams),
        "slotted_manifold": (generate_slotted_manifold_step, SlottedManifoldParams),
        "multi_face_prism": (generate_multi_face_prism_step, MultiFacePrismParams),
        "tilted_block": (generate_tilted_block_step, TiltedBlockParams),
        "impeller_cone": (generate_impeller_cone_step, ImpellerConeParams),
    }
    fn, model_cls = dispatch[fam]
    return fn(out_path, model_cls(**p))


def run_sprutcam_parity_50_benchmark(
    out_dir: str | Path,
    cases: Optional[list[Parity50CaseSpec]] = None,
    dialects: tuple[str, ...] = ALL_9_DIALECTS,
    export_nc: bool = True,
    run_simulation: bool = True,
) -> Parity50Report:
    """Run 50 STEP parts across all 9 CNC dialects and export a SprutCAM 20 import pack."""
    t0_all = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = cases or default_50_sprutcam_parity_cases()
    results: list[Parity50CaseResult] = []
    manifest_entries: list[dict[str, Any]] = []

    # Cache generated STEP files per unique (family, params) so 50-part runs stay very fast
    step_cache: dict[tuple[str, str], Path] = {}
    tot_dial_checked = 0
    tot_dial_passed = 0
    tot_nc = 0
    global_max_gouge = 0.0

    for idx, spec in enumerate(specs, start=1):
        cdir = out / spec.case_id
        cdir.mkdir(parents=True, exist_ok=True)
        cache_key = (spec.family, json.dumps(spec.part_params, sort_keys=True))
        if cache_key not in step_cache:
            step_path = _gen_step(spec, cdir / f"{spec.case_id}.step")
            step_cache[cache_key] = step_path
        else:
            step_path = cdir / f"{spec.case_id}.step"
            step_path.write_bytes(step_cache[cache_key].read_bytes())

        loaded = load_part(step_path)
        afr = analyze_part(loaded)
        proj = build_auto_project(
            afr,
            part_file=str(step_path),
            machine_key=spec.machine_key,
            postprocessor=spec.primary_dialect,
            use_g71=spec.use_g71,
            use_g76=spec.use_g76,
            use_tnrc=spec.use_tnrc,
            engraving_text=spec.engraving_text or None,
            program_base=7000 + idx * 10,
        )
        if spec.two_sided_wcs and len(proj.setups) == 1:
            s1 = proj.setups[0]
            s1.wcs.code = "G54"
            s2 = s1.model_copy(deep=True)
            s2.id = "setup_2"
            s2.name = "Setup 2 (G55)"
            s2.program_number = s1.program_number + 1
            s2.wcs.code = "G55"
            s2.wcs.flipped = True
            proj.setups.append(s2)

        mach = get_machine_profile(spec.machine_key)
        tps = calculate_project(proj, mesh=loaded.mesh)

        d_checked = 0
        d_passed = 0
        nc_count = 0
        col_free = True
        col_cnt = 0
        max_gouge = 0.0
        cycle_t = 0.0
        opt_delta = 0.0
        reasons: list[str] = []
        exported_files: list[str] = []

        for setup in proj.setups:
            stp, p_stats = optimize_setup_path(tps[setup.id], machine=mach)
            opt_delta += p_stats.time_delta_pct

            for dial in dialects:
                d_checked += 1
                tot_dial_checked += 1
                post = get_postprocessor(dial)
                nc = post.post_process(stp, mach, wcs_code=setup.wcs.code)
                rep = verify_gcode(nc, dialect=dial, machine=mach)
                bp = backplot_gcode(nc, dialect=dial, machine=mach)
                if export_nc:
                    nc_dir = cdir / "nc"
                    nc_dir.mkdir(exist_ok=True)
                    nc_file = nc_dir / f"{setup.id}_{dial}{post.file_extension}"
                    nc_file.write_text(nc, encoding="utf-8")
                    exported_files.append(str(nc_file.relative_to(out)).replace("\\", "/"))
                    nc_count += 1
                    tot_nc += 1
                if dial == spec.primary_dialect:
                    ct = estimate_gcode_cycle_time(nc, machine=mach, dialect=dial)
                    cycle_t += ct.total_time_sec
                if rep.valid and bp.valid:
                    d_passed += 1
                    tot_dial_passed += 1
                else:
                    err_codes = [i.code for i in rep.issues if i.severity == "error"]
                    bp_codes = [i.code for i in bp.issues if i.severity == "error"]
                    reasons.append(f"{setup.id}/{dial}: gc={err_codes} bp={bp_codes}")

            if run_simulation:
                sim = simulate_setup(setup, stp, proj, mach, include_mesh=False, n_z=80, n_theta=24)
                if not sim.collision_free:
                    col_free = False
                    col_cnt += len(sim.collisions)
                    reasons.append(f"{setup.id}: {len(sim.collisions)} collisions")
                if sim.deviation_map is not None:
                    max_gouge = max(max_gouge, float(sim.deviation_map.max_gouge_mm))

        global_max_gouge = max(global_max_gouge, max_gouge)
        passed = (d_passed == d_checked) and col_free and (max_gouge <= 0.01)
        results.append(
            Parity50CaseResult(
                case_id=spec.case_id,
                family=spec.family,
                category=spec.category,
                machine_key=spec.machine_key,
                primary_dialect=spec.primary_dialect,
                step_file=step_path.name,
                passed=passed,
                dialects_checked=d_checked,
                dialects_passed=d_passed,
                exported_nc_files=nc_count,
                collision_free=col_free,
                collision_count=col_cnt,
                max_gouge_mm=round(max_gouge, 4),
                cycle_time_sec=round(cycle_t, 2),
                path_opt_delta_pct=round(opt_delta / max(1, len(proj.setups)), 2),
                failure_reasons=reasons,
            )
        )
        manifest_entries.append(
            {
                "case_id": spec.case_id,
                "family": spec.family,
                "category": spec.category,
                "step_path": f"{spec.case_id}/{step_path.name}",
                "nc_files": exported_files,
                "cycle_time_sec": round(cycle_t, 2),
                "max_gouge_mm": round(max_gouge, 4),
            }
        )

    passed_cases = sum(1 for r in results if r.passed)
    report = Parity50Report(
        total_cases=len(results),
        passed_cases=passed_cases,
        all_passed=(passed_cases == len(results)),
        total_dialect_checks=tot_dial_checked,
        passed_dialect_checks=tot_dial_passed,
        total_exported_nc_files=tot_nc,
        max_gouge_mm=round(global_max_gouge, 4),
        total_elapsed_sec=round(time.perf_counter() - t0_all, 2),
        cases=results,
    )

    (out / "parity_50_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (out / "sprutcam_20_import_manifest.json").write_text(
        json.dumps({"version": report.version, "dialects": list(dialects), "parts": manifest_entries}, indent=2) + "\n",
        encoding="utf-8",
    )
    md = [
        "# OpenCAM v3.6 — 50-Part Industrial STEP x 9-Controller Parity Suite",
        "",
        f"- **Status:** `{'PASS' if report.all_passed else 'FAIL'}` ({passed_cases}/{len(results)} parts)",
        f"- **Controller checks:** `{tot_dial_passed}/{tot_dial_checked}` across `{', '.join(dialects)}`",
        f"- **Exported NC programs:** `{tot_nc}`",
        f"- **Max gouge:** `{report.max_gouge_mm:.4f} mm` (limit `<= 0.01 mm`)",
        f"- **Elapsed:** `{report.total_elapsed_sec:.2f} s`",
        "",
        "| Case | Family | Category | Dialects | Collisions | Gouge (mm) | Cycle (s) | Opt dT% |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        md.append(
            f"| `{r.case_id}` | {r.family} | {r.category} | {r.dialects_passed}/{r.dialects_checked} | "
            f"{r.collision_count} | {r.max_gouge_mm:.4f} | {r.cycle_time_sec:.2f} | {r.path_opt_delta_pct:+.2f}% |"
        )
    (out / "parity_50_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


__all__ = [
    "ALL_9_DIALECTS",
    "Parity50CaseResult",
    "Parity50CaseSpec",
    "Parity50Report",
    "default_50_sprutcam_parity_cases",
    "run_sprutcam_parity_50_benchmark",
]
