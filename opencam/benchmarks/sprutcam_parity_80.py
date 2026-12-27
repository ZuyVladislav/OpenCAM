"""80-Part Industrial STEP x 9-Controller Parity Benchmark & SprutCAM 20 Export Pack (v4.2).

Extends the 50-part industrial suite with 30 additional diverse STEP parts spanning
varied turning diameters/lengths, multi-grooves, deep HSM pockets, sculpted molds,
3+2 tilted housings, 5-axis impellers, and 2/4-axis Wire EDM contours (through-cuts).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from opencam.cam import (
    WireEdmConfig,
    build_auto_project,
    calculate_project,
    generate_wire_edm_program,
    optimize_setup_path,
)
from opencam.geometry import analyze_part, load_part
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import backplot_gcode, estimate_gcode_cycle_time, simulate_setup

from .sprutcam_parity_50 import (
    ALL_9_DIALECTS,
    Parity50CaseResult,
    Parity50CaseSpec,
    _gen_step,
    default_50_sprutcam_parity_cases,
)


class Parity80CaseSpec(Parity50CaseSpec):
    wire_edm_mode: Optional[str] = None  # None | "2axis" | "4axis_taper"
    wire_edm_taper_deg: float = 0.0
    wire_edm_thickness_mm: float = 20.0


class Parity80Report(BaseModel):
    version: str = "4.2.0"
    total_cases: int
    passed_cases: int
    all_passed: bool
    total_dialect_checks: int
    passed_dialect_checks: int
    wire_edm_cases_passed: int
    wire_edm_cases_total: int
    total_exported_nc_files: int
    max_gouge_mm: float
    rotary_jumps_total: int = 0
    total_elapsed_sec: float
    cases: list[Parity50CaseResult] = Field(default_factory=list)


def default_80_sprutcam_parity_cases() -> list[Parity80CaseSpec]:
    """Return 80 diverse industrial STEP parts (50 baseline + 30 extended & Wire EDM cases)."""
    base = [Parity80CaseSpec(**c.model_dump()) for c in default_50_sprutcam_parity_cases()]
    extra: list[Parity80CaseSpec] = []

    def add(
        cid: str,
        fam: str,
        cat: str,
        mach: str,
        dial: str,
        params: dict[str, Any] | None = None,
        **kw: Any,
    ) -> None:
        extra.append(
            Parity80CaseSpec(
                case_id=cid,
                family=fam,
                category=cat,
                machine_key=mach,
                primary_dialect=dial,
                part_params=params or {},
                **kw,
            )
        )

    # 51..54 Extended shafts (compact, slender, heavy,BaltSystem NC-210)
    add("P51_shaft_compact", "shaft", "turning", "baltsystem_nc210_lathe", "baltsystem", {"length": 72.0})
    add("P52_shaft_long_g71", "shaft", "turning", "fanuc_0itf_turnmill", "fanuc", {"length": 110.0}, use_g71=True)
    add("P53_shaft_haas_tnrc", "shaft", "turning", "haas_sl30", "haas", {"length": 85.0}, use_tnrc=True)
    add("P54_shaft_sinu", "shaft", "turning", "sinumerik_840d_turnmill", "sinumerik", {"length": 96.0})

    # 55..57 Extended bushings (thick-wall, long bore, BaltSystem)
    add("P55_bushing_heavy", "bushing", "turning", "baltsystem_nc210_lathe", "baltsystem", {"outer_diameter": 52.0})
    add("P56_bushing_okuma", "bushing", "turning", "okuma_multus_u3000", "okuma", {"length": 54.0})
    add("P57_bushing_mazak", "bushing", "turning", "mazak_integrex_i200", "mazak", {"bore_diameter": 22.0})

    # 58..60 Extended fittings (G71+G76+TNRC+engraving)
    add("P58_fitting_nc210", "fitting", "millturn", "baltsystem_nc210_lathe", "baltsystem", use_g71=False, engraving_text="BS21")
    add("P59_fitting_syntec", "fitting", "millturn", "syntec_22ta_turnmill", "syntec", use_g71=True, use_g76=True, engraving_text="SY22")
    add("P60_fitting_mazak", "fitting", "millturn", "mazak_integrex_i200", "mazak", use_g71=True, use_tnrc=True, engraving_text="MZ01")

    # 61..62 Extended pulleys & nuts
    add("P61_pulley_double", "grooved_pulley", "turning", "haas_sl30", "haas")
    add("P62_nut_fanuc", "threaded_nut", "turning", "fanuc_0itf_turnmill", "fanuc")

    # 63..64 Taper spindles & cross-drilled hubs
    add("P63_taper_sinu", "taper_spindle", "turning", "sinumerik_840d_turnmill", "sinumerik")
    add("P64_hub_okuma", "cross_drilled_hub", "millturn", "okuma_multus_u3000", "okuma")

    # 65..66 Eccentric cams
    add("P65_cam_mazak", "eccentric_cam", "millturn", "mazak_integrex_i200", "mazak")
    add("P66_cam_syntec", "eccentric_cam", "millturn", "syntec_22ta_turnmill", "syntec")

    # 67..69 Extended flanges & 2-sided pocket plates
    add("P67_flange_haas", "flange", "mill_25d", "haas_vf2_mill", "haas")
    add("P68_plate_nc310_2side", "pocket_plate", "mill_25d", "baltsystem_nc310_mill", "baltsystem", two_sided_wcs=True)
    add("P69_plate_brother", "pocket_plate", "mill_25d", "brother_speedio_s700", "brother")

    # 70..71 Deep HSM housings & sculpted molds
    add("P70_deep_housing_nc310", "deep_pocket_housing", "hsm_mill", "baltsystem_nc310_mill", "baltsystem")
    add("P71_mold_haas_vf2", "sculpted_mold", "mill_3d", "haas_vf2_mill", "haas")

    # 72..74 Multi-face 3+2 & 5-axis impeller variations
    add("P72_prism_umc750", "multi_face_prism", "mill_3plus2", "haas_umc750_5axis", "haas")
    add("P73_tilted_heidenhain", "tilted_block", "mill_3plus2", "heidenhain_tnc640_5axis", "heidenhain")
    add("P74_impeller_dmu50", "impeller_cone", "mill_5axis", "dmu50_5axis", "sinumerik")

    # 75..80 Wire EDM 2-axis & 4-axis taper contours (real STEP plates + verified ISO Wire EDM NC)
    for i in range(3):
        add(
            f"P75_edm2_{i+1}" if i == 0 else f"P{75+i}_edm2_{i+1}",
            "slotted_manifold",
            "wire_edm_2axis",
            "haas_vf2_mill",
            "fanuc",
            wire_edm_mode="2axis",
            wire_edm_thickness_mm=18.0 + i * 6.0,
        )
    for i in range(3):
        add(
            f"P{78+i}_edm4_{i+1}",
            "pocket_plate",
            "wire_edm_4axis",
            "haas_vf2_mill",
            "fanuc",
            wire_edm_mode="4axis_taper",
            wire_edm_taper_deg=2.5 + i * 1.5,
            wire_edm_thickness_mm=22.0 + i * 5.0,
        )

    all_cases = base + extra
    assert len(all_cases) == 80, f"Expected 80 cases, got {len(all_cases)}"
    return all_cases


def _safe_filter_params(fam: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Filter optional extra params to fields supported by each geometry Params model."""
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
    )

    cls_map = {
        "shaft": ShaftParams,
        "bushing": BushingParams,
        "fitting": FittingParams,
        "threaded_nut": ThreadedNutParams,
        "grooved_pulley": GroovedPulleyParams,
        "taper_spindle": TaperSpindleParams,
        "cross_drilled_hub": CrossDrilledHubParams,
        "eccentric_cam": EccentricCamParams,
        "flange": FlangeParams,
        "pocket_plate": PocketPlateParams,
        "deep_pocket_housing": DeepPocketHousingParams,
        "sculpted_mold": SculptedMoldParams,
        "slotted_manifold": SlottedManifoldParams,
        "multi_face_prism": MultiFacePrismParams,
        "tilted_block": TiltedBlockParams,
        "impeller_cone": ImpellerConeParams,
    }
    valid_fields = set(cls_map[fam].model_fields.keys())
    return {k: v for k, v in raw.items() if k in valid_fields}


def run_sprutcam_parity_80_benchmark(
    out_dir: str | Path,
    cases: Optional[list[Parity80CaseSpec]] = None,
    dialects: tuple[str, ...] = ALL_9_DIALECTS,
    export_nc: bool = True,
    run_simulation: bool = True,
) -> Parity80Report:
    """Run 80 STEP parts across all 9 CNC dialects (+ Wire EDM 2/4-axis) and emit SprutCAM 20 manifest."""
    t0_all = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = cases or default_80_sprutcam_parity_cases()
    results: list[Parity50CaseResult] = []
    manifest_entries: list[dict[str, Any]] = []

    step_cache: dict[tuple[str, str], Path] = {}
    tot_dial_checked = 0
    tot_dial_passed = 0
    tot_nc = 0
    edm_total = 0
    edm_passed = 0
    rotary_jumps_total = 0
    global_max_gouge = 0.0

    for idx, spec in enumerate(specs, start=1):
        cdir = out / spec.case_id
        cdir.mkdir(parents=True, exist_ok=True)
        clean_params = _safe_filter_params(spec.family, spec.part_params)
        spec_for_gen = spec.model_copy(update={"part_params": clean_params})
        cache_key = (spec.family, json.dumps(clean_params, sort_keys=True))
        if cache_key not in step_cache:
            step_path = _gen_step(spec_for_gen, cdir / f"{spec.case_id}.step")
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
                rotary_jumps_total += rep.rotary_jumps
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
                if rep.valid and bp.valid and rep.rotary_jumps == 0:
                    d_passed += 1
                    tot_dial_passed += 1
                else:
                    err_codes = [i.code for i in rep.issues if i.severity == "error"]
                    bp_codes = [i.code for i in bp.issues if i.severity == "error"]
                    reasons.append(f"{setup.id}/{dial}: gc={err_codes} bp={bp_codes} jumps={rep.rotary_jumps}")

            if run_simulation:
                sim = simulate_setup(setup, stp, proj, mach, include_mesh=False, n_z=80, n_theta=24)
                if not sim.collision_free:
                    col_free = False
                    col_cnt += len(sim.collisions)
                    reasons.append(f"{setup.id}: {len(sim.collisions)} collisions")
                if sim.deviation_map is not None:
                    max_gouge = max(max_gouge, float(sim.deviation_map.max_gouge_mm))

        # Optional Wire EDM 2-axis / 4-axis taper program check & export
        if spec.wire_edm_mode:
            edm_total += 1
            mode = "4axis_taper" if spec.wire_edm_mode == "4axis_taper" else "2axis"
            cfg = WireEdmConfig(
                mode=mode,
                thickness_mm=spec.wire_edm_thickness_mm,
                taper_angle_deg=spec.wire_edm_taper_deg,
                skim_passes=1,
                program_number=8100 + idx,
            )
            contour = [(-18.0, -12.0), (18.0, -12.0), (22.0, 0.0), (18.0, 12.0), (-18.0, 12.0), (-22.0, 0.0)]
            edm_nc, edm_rep = generate_wire_edm_program(contour, cfg)
            if export_nc:
                nc_dir = cdir / "nc"
                nc_dir.mkdir(exist_ok=True)
                edm_file = nc_dir / f"wire_edm_{mode}.nc"
                edm_file.write_text(edm_nc, encoding="utf-8")
                exported_files.append(str(edm_file.relative_to(out)).replace("\\", "/"))
                nc_count += 1
                tot_nc += 1
            if edm_rep.valid:
                edm_passed += 1
            else:
                reasons.append(f"wire_edm/{mode}: {edm_rep.issues}")

        global_max_gouge = max(global_max_gouge, max_gouge)
        edm_ok = (not spec.wire_edm_mode) or (not any(r.startswith("wire_edm/") for r in reasons))
        passed = (d_passed == d_checked) and col_free and (max_gouge <= 0.01) and edm_ok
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
                "wire_edm_mode": spec.wire_edm_mode,
            }
        )

    passed_cases = sum(1 for r in results if r.passed)
    report = Parity80Report(
        total_cases=len(results),
        passed_cases=passed_cases,
        all_passed=(passed_cases == len(results)),
        total_dialect_checks=tot_dial_checked,
        passed_dialect_checks=tot_dial_passed,
        wire_edm_cases_passed=edm_passed,
        wire_edm_cases_total=edm_total,
        total_exported_nc_files=tot_nc,
        max_gouge_mm=round(global_max_gouge, 4),
        rotary_jumps_total=rotary_jumps_total,
        total_elapsed_sec=round(time.perf_counter() - t0_all, 2),
        cases=results,
    )

    (out / "parity_80_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (out / "sprutcam_20_import_manifest_80.json").write_text(
        json.dumps({"version": report.version, "dialects": list(dialects), "parts": manifest_entries}, indent=2) + "\n",
        encoding="utf-8",
    )
    md = [
        "# OpenCAM v4.2 — 80-Part Industrial STEP x 9-Controller Parity Suite",
        "",
        f"- **Status:** `{'PASS' if report.all_passed else 'FAIL'}` ({passed_cases}/{len(results)} parts)",
        f"- **Controller checks:** `{tot_dial_passed}/{tot_dial_checked}` across `{', '.join(dialects)}`",
        f"- **Wire EDM 2/4-axis:** `{edm_passed}/{edm_total}` PASS",
        f"- **Rotary axis jumps (>45 deg):** `{rotary_jumps_total}`",
        f"- **Exported NC programs:** `{tot_nc}`",
        f"- **Max gouge:** `{report.max_gouge_mm:.4f} mm` (limit `<= 0.01 mm`)",
        f"- **Elapsed:** `{report.total_elapsed_sec:.2f} s`",
        "",
        "| Case | Family | Category | Dialects | Collisions | Gouge (mm) | Cycle (s) |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for r in results:
        md.append(
            f"| `{r.case_id}` | {r.family} | {r.category} | {r.dialects_passed}/{r.dialects_checked} | "
            f"{r.collision_count} | {r.max_gouge_mm:.4f} | {r.cycle_time_sec:.2f} |"
        )
    (out / "parity_80_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
