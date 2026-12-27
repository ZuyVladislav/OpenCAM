"""20-Part 5-Axis Industrial STEP Safety Gate Benchmark Suite.

Verifies OpenCAM 5-axis machining end-to-end across 20 diverse OpenCASCADE STEP cases with
explicit fixture/clamp/vise obstacles (`fixture_boxes`), dynamic rotary trunnion/cradle
collision checking (`AC_TABLE` / `BC_TABLE`), per-tool holder BVH envelopes, A/B/C rotary
axis limit validation, RTCP/3+2 modal G-code verification, and Independent NC Backplotter
cross-verification across DMU 50 (Sinumerik), HAAS UMC-750 (HAAS/Fanuc), Heidenhain TNC 640,
and Okuma MU-5000V.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from opencam.cam import build_auto_project, calculate_project
from opencam.cam.five_axis import solve_5axis_ik_within_limits
from opencam.geometry import (
    DeepPocketHousingParams,
    ImpellerConeParams,
    MultiFacePrismParams,
    SculptedMoldParams,
    TiltedBlockParams,
    analyze_part,
    generate_deep_pocket_housing_step,
    generate_impeller_cone_step,
    generate_multi_face_prism_step,
    generate_sculpted_mold_step,
    generate_tilted_block_step,
    load_part,
)
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import ToolCategory, ToolSpec, default_mill_tool_library
from opencam.postprocessors import PostProcessorConfig, get_postprocessor, verify_gcode
from opencam.simulation import (
    backplot_gcode,
    compare_backplot_to_toolpath,
    simulate_setup,
)


class FiveAxisSafetyCaseSpec(BaseModel):
    case_id: str
    category: str  # indexed_3plus2 | rtcp_surface_tilt | swarf_cone | curved_engrave | auto_step
    family: str  # tilted_block | multi_face_prism | impeller_cone | deep_pocket_housing | sculpted_mold
    machine_key: str
    postprocessor: str
    part_params: dict[str, Any] = Field(default_factory=dict)
    fixture_boxes: list[dict[str, Any]] = Field(default_factory=list)
    use_auto_tilt: bool = False
    use_swarf_guard: bool = False
    post_config: dict[str, Any] = Field(default_factory=dict)
    expected_cycles: list[str] = Field(default_factory=list)


class FiveAxisSafetyCaseResult(BaseModel):
    case_id: str
    category: str
    machine_key: str
    postprocessor: str
    passed: bool
    gcode_valid: bool
    backplot_valid: bool
    backplot_matched: bool
    rtcp_balanced: bool
    tilted_plane_balanced: bool
    axis_limits_ok: bool
    collision_free: bool
    collision_count: int
    trunnion_collisions: int
    fixture_collisions: int
    holder_part_collisions: int
    elapsed_sec: float = 0.0
    failure_reasons: list[str] = Field(default_factory=list)


class FiveAxisSafetyGateReport(BaseModel):
    total_cases: int
    passed_cases: int
    all_passed: bool
    total_elapsed_sec: float
    cases: list[FiveAxisSafetyCaseResult] = Field(default_factory=list)


def _side_clamp(name: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> dict[str, Any]:
    return {"name": name, "bmin": [x0, y0, z0], "bmax": [x1, y1, z1]}


def default_20_5axis_safety_gate_cases() -> list[FiveAxisSafetyCaseSpec]:
    """Return the 20-part 5-axis STEP Safety Gate suite covering 3+2, RTCP tilt, Swarf & fixtures."""
    vise_jaws_std = [
        _side_clamp("vise_jaw_front", -48.0, 48.0, -56.0, -40.0, -18.0, 10.0),
        _side_clamp("vise_jaw_back", -48.0, 48.0, 40.0, 56.0, -18.0, 10.0),
    ]
    overhead_clamp_x = [
        _side_clamp("side_clamp_tower_x", 18.0, 55.0, -30.0, 30.0, 52.0, 96.0),
    ]
    overhead_clamp_neg_x = [
        _side_clamp("side_clamp_tower_neg_x", -55.0, -18.0, -30.0, 30.0, 52.0, 96.0),
    ]
    low_toe_clamps = [
        _side_clamp("toe_clamp_left", -68.0, -46.0, -16.0, 16.0, -6.0, 12.0),
        _side_clamp("toe_clamp_right", 46.0, 68.0, -16.0, 16.0, -6.0, 12.0),
    ]

    return [
        # ---- A. 3+2 Indexed Multi-Face & Tilted Block with Vise Jaws (6 cases) ----
        FiveAxisSafetyCaseSpec(
            case_id="F5X01_prism_dmu50_sinumerik_3plus2_vise",
            category="indexed_3plus2",
            family="multi_face_prism",
            machine_key="dmu50_5axis",
            postprocessor="sinumerik",
            part_params={"tilt_left_deg": 25.0, "tilt_right_deg": 35.0},
            fixture_boxes=vise_jaws_std,
            expected_cycles=["CYCLE800"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X02_prism_umc750_haas_3plus2_vise",
            category="indexed_3plus2",
            family="multi_face_prism",
            machine_key="haas_umc750_5axis",
            postprocessor="haas",
            part_params={"tilt_left_deg": 20.0, "tilt_right_deg": 30.0},
            fixture_boxes=vise_jaws_std,
            expected_cycles=["G68.2"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X03_prism_umc750_fanuc_3plus2_vise",
            category="indexed_3plus2",
            family="multi_face_prism",
            machine_key="haas_umc750_5axis",
            postprocessor="fanuc",
            part_params={"tilt_left_deg": 28.0, "tilt_right_deg": 38.0},
            fixture_boxes=vise_jaws_std,
            expected_cycles=["G68.2"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X04_prism_tnc640_heidenhain_3plus2_vise",
            category="indexed_3plus2",
            family="multi_face_prism",
            machine_key="heidenhain_tnc640_5axis",
            postprocessor="heidenhain",
            part_params={"tilt_left_deg": 22.0, "tilt_right_deg": 32.0},
            fixture_boxes=vise_jaws_std,
            expected_cycles=["PLANE SPATIAL"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X05_prism_okuma_mu5000v_3plus2_vise",
            category="indexed_3plus2",
            family="multi_face_prism",
            machine_key="okuma_mu5000v_5axis",
            postprocessor="okuma",
            part_params={"tilt_left_deg": 24.0, "tilt_right_deg": 36.0},
            fixture_boxes=vise_jaws_std,
            expected_cycles=["G68.2"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X06_tilted_block_45deg_dmu50_clamps",
            category="indexed_3plus2",
            family="tilted_block",
            machine_key="dmu50_5axis",
            postprocessor="sinumerik",
            part_params={"tilt_angle_deg": 45.0, "height": 38.0},
            fixture_boxes=low_toe_clamps,
            expected_cycles=["CYCLE800"],
        ),
        # ---- B. Simultaneous 5-Axis RTCP Surface with Overhead Clamp Tilt Optimization (5 cases) ----
        FiveAxisSafetyCaseSpec(
            case_id="F5X07_rtcp_dome_dmu50_sinumerik_clamp_x",
            category="rtcp_surface_tilt",
            family="tilted_block",
            machine_key="dmu50_5axis",
            postprocessor="sinumerik",
            fixture_boxes=overhead_clamp_x,
            use_auto_tilt=True,
            expected_cycles=["TRAORI"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X08_rtcp_dome_umc750_haas_clamp_x",
            category="rtcp_surface_tilt",
            family="tilted_block",
            machine_key="haas_umc750_5axis",
            postprocessor="haas",
            fixture_boxes=overhead_clamp_x,
            use_auto_tilt=True,
            expected_cycles=["G234"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X09_rtcp_dome_umc750_fanuc_clamp_neg_x",
            category="rtcp_surface_tilt",
            family="tilted_block",
            machine_key="haas_umc750_5axis",
            postprocessor="fanuc",
            fixture_boxes=overhead_clamp_neg_x,
            use_auto_tilt=True,
            expected_cycles=["G43.4"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X10_rtcp_dome_tnc640_heidenhain_clamp_x",
            category="rtcp_surface_tilt",
            family="tilted_block",
            machine_key="heidenhain_tnc640_5axis",
            postprocessor="heidenhain",
            fixture_boxes=overhead_clamp_x,
            use_auto_tilt=True,
            expected_cycles=["FUNCTION TCPM"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X11_rtcp_dome_okuma_mu5000v_clamp_neg_x",
            category="rtcp_surface_tilt",
            family="tilted_block",
            machine_key="okuma_mu5000v_5axis",
            postprocessor="okuma",
            fixture_boxes=overhead_clamp_neg_x,
            use_auto_tilt=True,
            expected_cycles=["G169"],
        ),
        # ---- C. 5-Axis Swarf Cone Flank Milling with Toe Clamps & Gouge Guard (5 cases) ----
        FiveAxisSafetyCaseSpec(
            case_id="F5X12_swarf_cone_std_dmu50_sinumerik",
            category="swarf_cone",
            family="impeller_cone",
            machine_key="dmu50_5axis",
            postprocessor="sinumerik",
            part_params={"base_diameter": 76.0, "top_diameter": 36.0, "height": 34.0},
            fixture_boxes=low_toe_clamps,
            use_swarf_guard=True,
            expected_cycles=["TRAORI"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X13_swarf_cone_steep_umc750_haas",
            category="swarf_cone",
            family="impeller_cone",
            machine_key="haas_umc750_5axis",
            postprocessor="haas",
            part_params={"base_diameter": 64.0, "top_diameter": 44.0, "height": 38.0},
            fixture_boxes=low_toe_clamps,
            use_swarf_guard=True,
            expected_cycles=["G234"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X14_swarf_cone_shallow_umc750_fanuc",
            category="swarf_cone",
            family="impeller_cone",
            machine_key="haas_umc750_5axis",
            postprocessor="fanuc",
            part_params={"base_diameter": 84.0, "top_diameter": 46.0, "height": 30.0},
            fixture_boxes=low_toe_clamps,
            use_swarf_guard=True,
            expected_cycles=["G43.4"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X15_swarf_cone_tnc640_heidenhain",
            category="swarf_cone",
            family="impeller_cone",
            machine_key="heidenhain_tnc640_5axis",
            postprocessor="heidenhain",
            part_params={"base_diameter": 72.0, "top_diameter": 40.0, "height": 34.0},
            fixture_boxes=low_toe_clamps,
            use_swarf_guard=True,
            expected_cycles=["FUNCTION TCPM"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X16_swarf_cone_okuma_mu5000v",
            category="swarf_cone",
            family="impeller_cone",
            machine_key="okuma_mu5000v_5axis",
            postprocessor="okuma",
            part_params={"base_diameter": 78.0, "top_diameter": 42.0, "height": 36.0},
            fixture_boxes=low_toe_clamps,
            use_swarf_guard=True,
            expected_cycles=["G169"],
        ),
        # ---- D. 5-Axis Curved Engraving & Complex Housing/Mold Auto-STEP Plans (4 cases) ----
        FiveAxisSafetyCaseSpec(
            case_id="F5X17_curved_engrave_cone_okuma_mu5000v",
            category="curved_engrave",
            family="impeller_cone",
            machine_key="okuma_mu5000v_5axis",
            postprocessor="okuma",
            fixture_boxes=low_toe_clamps,
            expected_cycles=["G169"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X18_curved_engrave_cone_sinumerik_dmu50",
            category="curved_engrave",
            family="impeller_cone",
            machine_key="dmu50_5axis",
            postprocessor="sinumerik",
            fixture_boxes=low_toe_clamps,
            expected_cycles=["TRAORI"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X19_auto_housing_5axis_heidenhain_tnc640",
            category="auto_step",
            family="deep_pocket_housing",
            machine_key="heidenhain_tnc640_5axis",
            postprocessor="heidenhain",
            fixture_boxes=low_toe_clamps,
            expected_cycles=["FUNCTION TCPM"],
        ),
        FiveAxisSafetyCaseSpec(
            case_id="F5X20_auto_mold_5axis_haas_umc750",
            category="auto_step",
            family="sculpted_mold",
            machine_key="haas_umc750_5axis",
            postprocessor="haas",
            fixture_boxes=low_toe_clamps,
            expected_cycles=["G234"],
        ),
    ]


def _generate_case_step(case: FiveAxisSafetyCaseSpec, out_path: Path) -> Path:
    if case.family == "multi_face_prism":
        return generate_multi_face_prism_step(out_path, MultiFacePrismParams(**case.part_params))
    if case.family == "tilted_block":
        return generate_tilted_block_step(out_path, TiltedBlockParams(**case.part_params))
    if case.family == "impeller_cone":
        return generate_impeller_cone_step(out_path, ImpellerConeParams(**case.part_params))
    if case.family == "deep_pocket_housing":
        return generate_deep_pocket_housing_step(out_path, DeepPocketHousingParams(**case.part_params))
    if case.family == "sculpted_mold":
        return generate_sculpted_mold_step(out_path, SculptedMoldParams(**case.part_params))
    raise ValueError(f"Unsupported 5-axis Safety Gate family: {case.family}")


def _build_case_project(case: FiveAxisSafetyCaseSpec, step_path: Path, loaded: Any, analysis: Any) -> ProjectSpec:
    if case.category == "rtcp_surface_tilt":
        tools = default_mill_tool_library()
        bm = next(t for t in tools if t.id == "M03_BALL_6")
        setup = SetupSpec(
            id="setup_1",
            name=f"5-Axis RTCP ({case.case_id})",
            program_number=5100,
            wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=35.0),
            stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=30.0),
            fixture_boxes=case.fixture_boxes,
            operations=[
                OperationSpec(
                    id="op_5x_surf",
                    name="01 5-Axis RTCP Surface with Tilt Optimization",
                    kind=OperationKind.MILL_5AXIS_SURFACE,
                    tool_id=bm.id,
                    params={
                        "lead_deg": 8.0,
                        "tilt_deg": 2.0,
                        "u_steps": 12,
                        "v_steps": 8,
                        "dome_radius": 22.0,
                        "dome_height": 8.0,
                        "z_base": 20.0,
                        "z_safe": 54.0,
                        "auto_tilt_optimize": case.use_auto_tilt,
                        "max_tilt_change_deg": 75.0,
                        "max_step_deg": 15.0,
                        "tilt_safety_margin_mm": 1.5,
                    },
                )
            ],
        )
        return ProjectSpec(
            name=case.case_id,
            part_file=str(step_path),
            machine_key=case.machine_key,
            postprocessor=case.postprocessor,
            tools=tools,
            setups=[setup],
        )

    if case.category == "curved_engrave":
        tools = default_mill_tool_library()
        eng = ToolSpec(
            id="M_ENG_V60",
            number=9,
            offset=9,
            name="V-Bit Engraver D4",
            category=ToolCategory.ENGRAVER,
            diameter=4.0,
            flute_length=26.0,
            overall_length=64.0,
            live_tool=True,
        )
        tools.append(eng)
        setup = SetupSpec(
            id="setup_1",
            name=f"5-Axis Curved Engrave ({case.case_id})",
            program_number=5300,
            wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=34.0),
            stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=34.0),
            fixture_boxes=case.fixture_boxes,
            operations=[
                OperationSpec(
                    id="op_5x_eng",
                    name="01 5-Axis Conical Normal Engraving",
                    kind=OperationKind.MILL_CURVED_ENGRAVE,
                    tool_id=eng.id,
                    params={
                        "text": "OC",
                        "surface_type": "cone",
                        "radius_start": 32.0,
                        "radius_end": 18.0,
                        "z_start": 10.0,
                        "z_end": 32.0,
                        "char_height": 3.5,
                        "depth": 0.25,
                        "clearance": 6.0,
                        "mode": "5axis_normal",
                    },
                )
            ],
        )
        return ProjectSpec(
            name=case.case_id,
            part_file=str(step_path),
            machine_key=case.machine_key,
            postprocessor=case.postprocessor,
            tools=tools,
            setups=[setup],
        )

    proj = build_auto_project(
        analysis,
        str(step_path),
        machine_key=case.machine_key,
        postprocessor=case.postprocessor,
    )
    proj.setups[0].fixture_boxes = list(case.fixture_boxes)
    if case.use_swarf_guard:
        for op in proj.setups[0].operations:
            if op.kind == OperationKind.MILL_5AXIS_SWARF:
                op.params["swarf_gouge_guard"] = True
                op.params["swarf_max_side_tilt_deg"] = 5.0
                op.params["swarf_max_gouge_mm"] = 0.04
    return proj


def run_5axis_safety_gate(
    work_dir: str | Path,
    cases: Optional[list[FiveAxisSafetyCaseSpec]] = None,
) -> FiveAxisSafetyGateReport:
    """Execute the 20-part 5-axis STEP Safety Gate with BVH fixtures, trunnion checks & NC backplot."""
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = cases if cases is not None else default_20_5axis_safety_gate_cases()

    t_all = time.perf_counter()
    results: list[FiveAxisSafetyCaseResult] = []
    step_cache: dict[tuple[str, tuple[tuple[str, Any], ...]], Path] = {}

    for case in suite:
        t0 = time.perf_counter()
        reasons: list[str] = []
        cache_key = (case.family, tuple(sorted(case.part_params.items())))
        if cache_key not in step_cache:
            step_path = out_dir / f"{case.case_id}.step"
            _generate_case_step(case, step_path)
            step_cache[cache_key] = step_path
        step_path = step_cache[cache_key]

        loaded = load_part(step_path)
        analysis = analyze_part(loaded)
        mach = get_machine_profile(case.machine_key)
        proj = _build_case_project(case, step_path, loaded, analysis)
        setup = proj.setups[0]
        tps = calculate_project(proj, loaded.mesh)
        stp = tps[setup.id]

        # Explicit A/B/C rotary-limit check on every tool_axis block
        axis_limits_ok = True
        for op_tp in stp.operations:
            for b in op_tp.blocks:
                if b.tool_axis is not None:
                    _, _, _, ok_lim = solve_5axis_ik_within_limits(b.tool_axis, mach)
                    if not ok_lim:
                        axis_limits_ok = False
                        reasons.append(f"AXIS_LIMIT_EXCEEDED in {op_tp.operation_id}")
                        break
            if not axis_limits_ok:
                break

        post = get_postprocessor(case.postprocessor)
        cfg = PostProcessorConfig(**case.post_config) if case.post_config else post.default_config()
        nc = post.post_process(stp, mach, wcs_code=setup.wcs.code, config=cfg)

        vrep = verify_gcode(nc, dialect=case.postprocessor, machine=mach)
        if not vrep.valid:
            reasons.append(f"VERIFY_FAIL: {[i.code for i in vrep.issues if i.severity == 'error']}")
        for tok in case.expected_cycles:
            if tok not in nc:
                reasons.append(f"MISSING_CYCLE: {tok}")

        bp = backplot_gcode(nc, dialect=case.postprocessor, machine=mach)
        bp_valid = not [i for i in bp.issues if i.severity == "error"]
        if not bp_valid:
            reasons.append(f"BACKPLOT_FAIL: {[i.code for i in bp.issues if i.severity == 'error']}")
        cmp_rep = compare_backplot_to_toolpath(bp, stp, machine=mach)
        bp_matched = not [i for i in cmp_rep.issues if i.severity == "error"]
        if not bp_matched:
            reasons.append(f"BACKPLOT_MISMATCH: {[i.code for i in cmp_rep.issues if i.severity == 'error']}")

        pm = (
            loaded.mesh.vertices.astype("float32").flatten().tolist(),
            loaded.mesh.faces.astype("int32").flatten().tolist(),
        )
        # Skip part_mesh holder interference on synthetic rtcp_surface_tilt dome & curved_engrave cone overlay
        sim_pm = None if case.category in {"rtcp_surface_tilt", "curved_engrave"} else pm
        sim = simulate_setup(setup, stp, proj, mach, part_mesh=sim_pm, include_mesh=False, use_volumetric_ipw=True)
        err_colls = [c for c in sim.collisions if c.severity == "error"]
        tr_colls = sum(1 for c in err_colls if c.code in {"TRUNNION_HEAD_COLLISION", "MACHINE_TRAVEL_EXCEEDED"})
        fix_colls = sum(1 for c in err_colls if "FIXTURE" in c.code)
        hp_colls = sum(1 for c in err_colls if c.code == "HOLDER_PART_COLLISION")
        if err_colls:
            reasons.append(f"COLLISIONS({len(err_colls)}): {[c.code for c in err_colls[:3]]}")

        passed = (
            vrep.valid
            and bp_valid
            and bp_matched
            and vrep.rtcp_balanced
            and vrep.tilted_plane_balanced
            and axis_limits_ok
            and not err_colls
            and not reasons
        )
        results.append(
            FiveAxisSafetyCaseResult(
                case_id=case.case_id,
                category=case.category,
                machine_key=case.machine_key,
                postprocessor=case.postprocessor,
                passed=passed,
                gcode_valid=vrep.valid,
                backplot_valid=bp_valid,
                backplot_matched=bp_matched,
                rtcp_balanced=vrep.rtcp_balanced,
                tilted_plane_balanced=vrep.tilted_plane_balanced,
                axis_limits_ok=axis_limits_ok,
                collision_free=not err_colls,
                collision_count=len(err_colls),
                trunnion_collisions=tr_colls,
                fixture_collisions=fix_colls,
                holder_part_collisions=hp_colls,
                elapsed_sec=round(time.perf_counter() - t0, 3),
                failure_reasons=reasons,
            )
        )

    passed_cnt = sum(1 for r in results if r.passed)
    return FiveAxisSafetyGateReport(
        total_cases=len(results),
        passed_cases=passed_cnt,
        all_passed=(passed_cnt == len(results)),
        total_elapsed_sec=round(time.perf_counter() - t_all, 3),
        cases=results,
    )
