"""Clean Service API layer over OpenCAM Core Engine.

Shared without duplication by:
- CLI (`opencam`)
- FastAPI HTTP/JSON API & 3D Web/Tauri Studio (`opencam serve`)
- Built-in Model Context Protocol server (`opencam-mcp`, stdio & Streamable HTTP)
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import trimesh
from pydantic import BaseModel, Field

from opencam.batch import BatchReport, BatchVariantSpec, default_25_fitting_variants, run_batch
from opencam.cam import (
    GearSkivingResult,
    GearSkivingSpec,
    ImpellerMachiningResult,
    ImpellerSpec,
    LaserPlasma5AxisResult,
    LaserPlasma5AxisSpec,
    NestingConfig,
    NestingResult,
    PortMachiningResult,
    PortMachiningSpec,
    SwissMultichannelSimReport,
    SwissPartSpec,
    SwissProgramResult,
    WireEdm4AxisResult,
    WireEdm4AxisSpec,
    aggregate_feed_optimization_stats,
    build_auto_project,
    calculate_operation,
    calculate_project,
    calculate_setup,
    generate_gear_skiving,
    generate_impeller_blade_5axis,
    generate_laser_plasma_5axis,
    generate_port_machining_5axis,
    generate_wire_edm_4axis,
    list_swiss_presets,
    nest_setup_toolpath,
    optimize_operation_feedrates,
    plan_and_post_swiss,
    simulate_swiss_multichannel,
)
from opencam.compat import StcpInspectionReport, inspect_stcp, stcp_to_ocam_project
from opencam.geometry import (
    BRepEdgeInfo,
    FittingParams,
    FlangeParams,
    ImpellerConeParams,
    LoadedPart,
    MultiFacePrismParams,
    PartAnalysis,
    PocketPlateParams,
    SculptedMoldParams,
    ShaftParams,
    analyze_part,
    build_part_topology_map,
    generate_fitting_step,
    generate_flange_step,
    generate_impeller_cone_step,
    generate_multi_face_prism_step,
    generate_pocket_plate_step,
    generate_sculpted_mold_step,
    generate_shaft_step,
    load_dxf_contours,
    load_part,
    select_loop,
    select_tangent_chain,
)
from opencam.models import (
    ApplyTemplateResult,
    CostParameters,
    FeedOptimizerConfig,
    HolderSpec,
    MachineKind,
    MachineProfile,
    ManufacturingEconomicsReport,
    MaterialSpec,
    MotionType,
    OperationKind,
    OperationSpec,
    OperationToolpath,
    ProcessTemplateSpec,
    ProjectSpec,
    SetupToolpath,
    StockKind,
    ToolSpec,
    UserLibraryStore,
    apply_template_to_setup,
    compute_cutting_conditions,
    create_template_from_project,
    estimate_manufacturing_economics,
    export_holders_csv,
    export_tools_csv,
    get_machine_profile,
    import_holders,
    import_tools,
)
from opencam.postprocessors import (
    DeclarativePostDefinition,
    DeclarativePostProcessor,
    GCodeVerificationReport,
    IsoVerificationReport,
    PostProcessor,
    PostProcessorConfig,
    ReleaseGateStatus,
    apply_post_config_transforms,
    dump_post_definition_yaml,
    evaluate_release_gate,
    extract_expected_tap_specs,
    get_post_config_preset,
    get_postprocessor,
    list_post_config_presets,
    list_postprocessors,
    parse_post_definition_text,
    verify_gcode,
    verify_iso6983,
)
from opencam.reports import SetupSheetData, build_setup_sheet_data, generate_setup_sheet_html
from opencam.simulation import (
    BackplotResult,
    DualTurretBalanceResult,
    DualTurretGanttResult,
    SimulationResult,
    auto_balance_dual_turret_setup,
    backplot_gcode,
    bind_frames_to_gcode_lines,
    render_simulation_snapshot,
    simulate_dual_turret_gantt,
    simulate_setup,
)


@dataclass
class _PartSession:
    part_id: str
    loaded: LoadedPart
    analysis: PartAnalysis


@dataclass
class _ProjectSession:
    project_id: str
    project: ProjectSpec
    part_id: Optional[str] = None
    toolpaths: dict[str, SetupToolpath] = field(default_factory=dict)
    simulations: dict[str, SimulationResult] = field(default_factory=dict)
    simulation_digests: dict[str, str] = field(default_factory=dict)
    fixture_collision_reports: dict[str, Any] = field(default_factory=dict)
    fixture_report_digests: dict[str, str] = field(default_factory=dict)
    gcodes: dict[str, str] = field(default_factory=dict)


class ImportPartResponse(BaseModel):
    part_id: str
    file_path: str
    format: str
    analysis: PartAnalysis
    mesh_vertices_count: int
    mesh_faces_count: int


class PlanOperationsResponse(BaseModel):
    project_id: str
    part_id: Optional[str] = None
    project: ProjectSpec


class SetupToolpathSummary(BaseModel):
    setup_id: str
    setup_name: str
    program_number: int
    operation_count: int
    total_cutting_length_mm: float
    total_time_sec: float
    operations: list[dict[str, Any]] = Field(default_factory=list)
    feed_optimization: Optional[dict[str, Any]] = None


class GenerateToolpathResponse(BaseModel):
    project_id: str
    setups: list[SetupToolpathSummary] = Field(default_factory=list)


class RecalculateOperationResponse(BaseModel):
    project_id: str
    setup_id: str
    op_id: str
    recalc_ms: float
    recalculated_count: int
    reused_count: int
    project: ProjectSpec
    setup_summary: SetupToolpathSummary
    setups: list[SetupToolpathSummary] = Field(default_factory=list)


class SimulateSetupSummary(BaseModel):
    setup_id: str
    engine: str
    is_5axis: bool = False
    is_volumetric_ipw: bool = False
    initial_volume_mm3: float
    removed_volume_mm3: float
    final_volume_mm3: float
    removal_percent: float
    volume_removed_pct: Optional[float] = None
    collision_free: bool
    collision_count: int
    collisions: list[dict[str, Any]] = Field(default_factory=list)
    frame_count: int
    in_tolerance_percent: Optional[float] = None
    in_tolerance_pct: Optional[float] = None
    max_gouge_mm: Optional[float] = None
    max_rest_mm: Optional[float] = None
    snapshot_path: Optional[str] = None


class SimulateResponse(BaseModel):
    project_id: str
    all_collision_free: bool
    setups: list[SimulateSetupSummary] = Field(default_factory=list)


class PostprocessSetupResult(BaseModel):
    setup_id: str
    program_number: int
    dialect: str
    file_extension: str
    output_file: Optional[str] = None
    verification: GCodeVerificationReport
    iso_verification: IsoVerificationReport
    release_gate: ReleaseGateStatus = "NOT_VERIFIED"
    release_gate_reasons: list[str] = Field(default_factory=list)
    verification_digest: Optional[str] = None
    gcode_blocked: bool = False
    gcode: str
    frame_gcode_lines: list[Optional[int]] = Field(default_factory=list)


class PostprocessResponse(BaseModel):
    project_id: str
    postprocessor: str
    all_valid: bool
    release_gate: ReleaseGateStatus = "NOT_VERIFIED"
    release_gate_reasons: list[str] = Field(default_factory=list)
    setups: list[PostprocessSetupResult] = Field(default_factory=list)


def _filter_occluded_3plus2_holes(proj: ProjectSpec, shape: Any) -> None:
    """Drop 3+2 indexed drill operations blocked by solid geometry ahead of or inside the bore."""
    try:
        import math

        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
        from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
        from OCP.TopAbs import TopAbs_IN
    except Exception:  # pragma: no cover
        return

    from opencam.models.project import OperationKind

    has_drill = any(
        op.kind == OperationKind.MILL_3PLUS2_INDEXED and op.params.get("feature_type") == "drill"
        for setup in proj.setups
        for op in setup.operations
    )
    if not has_drill:
        return

    si = IntCurvesFace_ShapeIntersector()
    si.Load(shape, 1e-3)
    clf = BRepClass3d_SolidClassifier(shape)

    for setup in proj.setups:
        kept = []
        for op in setup.operations:
            if op.kind == OperationKind.MILL_3PLUS2_INDEXED and op.params.get("feature_type") == "drill":
                orig = op.params.get("plane_origin")
                norm = op.params.get("plane_normal")
                depth = float(op.params.get("hole_depth", 0.0) or 0.0)
                if orig and norm and len(orig) == 3 and len(norm) == 3:
                    nx, ny, nz = float(norm[0]), float(norm[1]), float(norm[2])
                    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
                    if nlen > 1e-9:
                        nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
                        ox, oy, oz = float(orig[0]), float(orig[1]), float(orig[2])
                        p0 = gp_Pnt(ox, oy, oz)
                        # 1. Check approach clearance along +normal (skip holes hidden behind a flange/wall)
                        si.Perform(gp_Lin(p0, gp_Dir(nx, ny, nz)), 0.5, 500.0)
                        if si.IsDone() and si.NbPnt() > 0:
                            continue
                        # 2. Check bore interior along -normal (skip assembly holes obstructed by a rod/core)
                        if depth > 0.35:
                            si.Perform(gp_Lin(p0, gp_Dir(-nx, -ny, -nz)), 0.2, depth - 0.1)
                            if si.IsDone() and si.NbPnt() > 0:
                                continue
                        # 3. Skip features whose bore center just past entry is actually solid material
                        if depth > 0.6:
                            p_in = gp_Pnt(ox - 0.5 * nx, oy - 0.5 * ny, oz - 0.5 * nz)
                            clf.Perform(p_in, 1e-3)
                            if clf.State() == TopAbs_IN:
                                continue
            kept.append(op)
        setup.operations = kept


def _clipper_safe_inset_contour(
    contour_2d: list[tuple[float, float]],
    inset_mm: float,
) -> Optional[list[tuple[float, float]]]:
    """Shrink a 2D closed contour inward with Clipper2 to bypass overhanging walls while keeping >= 2 mm^2 area."""
    if len(contour_2d) < 3 or inset_mm <= 0.0:
        return None
    from opencam.cam.milling import _clipper_offset_polygon

    try:
        loops = _clipper_offset_polygon(contour_2d, -abs(float(inset_mm)))
    except Exception:
        return None
    best_loop: Optional[list[tuple[float, float]]] = None
    best_area = 0.0
    for loop in loops:
        pts = loop[:-1] if len(loop) > 3 and loop[0] == loop[-1] else loop
        if len(pts) < 3:
            continue
        area2 = 0.0
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            area2 += x1 * y2 - x2 * y1
        area = abs(area2) * 0.5
        if area >= 2.0 and area > best_area:
            best_area = area
            best_loop = pts
    return best_loop


def _make_or_reuse_replan_tool(
    proj: ProjectSpec,
    base_tool: ToolSpec,
    *,
    new_diameter: Optional[float] = None,
    new_flute_len: Optional[float] = None,
) -> ToolSpec:
    """Create or reuse a smaller-diameter or extended-reach cutter in the project tool table."""
    diam = round(float(new_diameter if new_diameter is not None else base_tool.diameter), 2)
    flute = round(float(new_flute_len if new_flute_len is not None else (base_tool.flute_length or 26.0)), 1)
    suffix_parts: list[str] = []
    if new_diameter is not None and abs(diam - float(base_tool.diameter)) >= 0.1:
        suffix_parts.append(f"D{str(diam).replace('.', 'p')}")
    if new_flute_len is not None and abs(flute - float(base_tool.flute_length or 26.0)) >= 0.5:
        suffix_parts.append(f"EXT{int(math.ceil(flute))}")
    if not suffix_parts:
        return base_tool
    cand_id = f"{base_tool.id}_{'_'.join(suffix_parts)}"
    existing = next((t for t in proj.tools if t.id == cand_id), None)
    if existing is not None:
        return existing
    next_num = max((t.number for t in proj.tools), default=5) + 1
    next_off = max((t.offset for t in proj.tools), default=5) + 1
    nose_r = min(float(base_tool.nose_radius or 0.0), round(diam * 0.25, 3))
    created = base_tool.model_copy(
        update={
            "id": cand_id,
            "number": next_num,
            "offset": next_off,
            "name": f"{base_tool.name} D{diam:g} L{int(math.ceil(flute))}",
            "diameter": diam,
            "nose_radius": nose_r,
            "flute_length": flute,
            "overall_length": round(max(float(base_tool.overall_length or 65.0), flute + 35.0), 1),
        }
    )
    proj.tools.append(created)
    return created


def _filter_unsafe_3plus2_operations(
    proj: ProjectSpec,
    loaded: LoadedPart,
    machine: MachineProfile,
) -> None:
    """Smart 3+2 indexed replanner & BVH collision guard.

    Instead of blindly dropping obstructed 3+2 zones, attempts in order:
    1. Smaller cutter diameter (to fit tight/overhanging corners).
    2. Clipper2 inward contour inset (to bypass overhanging walls while machining open area).
    3. Extended flute reach (within L/D <= 10 and <= 80 mm) for holder/trunnion clearance.
    4. Safe A/B/C normal tilt correction (6..12 deg with non-gouging Z-floor lift) when holder/limits block.
    Drops only truly unreachable operations and records telemetry in ``proj.metadata['replan_3plus2']``.
    """
    from opencam.cam.five_axis import solve_5axis_ik_within_limits
    from opencam.models.project import OperationKind
    from opencam.postprocessors.base import tilted_plane_basis
    from opencam.simulation.kinematics import (
        _bvh_check_capsules_batch,
        boxes_to_mesh,
        build_machine_assembly,
        evaluate_tool_assembly_clearances_batch,
        evaluate_trunnion_clearances_batch,
        trunnion_cradle_mesh,
        trunnion_world_transform,
    )

    has_3p2 = any(
        op.kind == OperationKind.MILL_3PLUS2_INDEXED
        for setup in proj.setups
        for op in setup.operations
    )
    if not has_3p2 or loaded.mesh is None or len(loaded.mesh.faces) == 0:
        return

    try:
        import opencam_sim as _rust_sim
    except Exception:  # pragma: no cover
        return

    verts = loaded.mesh.vertices.astype(float).reshape(-1).tolist()
    idxs = loaded.mesh.faces.astype(int).reshape(-1).tolist()
    part_bvh = _rust_sim.TriangleBvh(verts, idxs)

    replan_stats: dict[str, int] = {
        "total_3plus2": 0,
        "kept_as_is": 0,
        "replanned_smaller_tool": 0,
        "replanned_clipper_inset": 0,
        "replanned_extended_reach": 0,
        "replanned_tilted_angle": 0,
        "dropped_unreachable": 0,
    }

    for setup in proj.setups:
        if not any(op.kind == OperationKind.MILL_3PLUS2_INDEXED for op in setup.operations):
            continue
        assembly = build_machine_assembly(machine, setup)
        fix_bvh = None
        if assembly.fixture_boxes:
            fv, fi = boxes_to_mesh(assembly.fixture_boxes)
            if fv and fi:
                fix_bvh = _rust_sim.TriangleBvh(fv, fi)
        trunnion_bvh = None
        if assembly.has_trunnion:
            tv, ti = trunnion_cradle_mesh(assembly)
            if tv and ti:
                trunnion_bvh = _rust_sim.TriangleBvh(tv, ti)

        # Bed / column trunnion envelope limits matching check_trunnion_dynamic_collisions
        trun_corners: list[tuple[float, float, float]] = []
        if assembly.has_trunnion:
            r_p = float(assembly.trunnion_diameter) * 0.5
            z_p = float(assembly.trunnion_pivot_z)
            t_p = float(assembly.trunnion_platter_thickness_mm)
            for k_ang in range(8):
                ang = k_ang * (math.pi / 4.0)
                rx, ry = r_p * math.cos(ang), r_p * math.sin(ang)
                trun_corners.append((rx, ry, z_p))
                trun_corners.append((rx, ry, z_p - t_p))
            for fb in assembly.fixture_boxes:
                for bx in (fb.bmin[0], fb.bmax[0]):
                    for by in (fb.bmin[1], fb.bmax[1]):
                        for bz in (fb.bmin[2], fb.bmax[2]):
                            trun_corners.append((bx, by, bz))

        h_len = float(assembly.holder_length_mm)
        h_rad = float(assembly.holder_radius_mm)
        collet_r = max(12.0, h_rad * 0.85)
        head_r = float(assembly.spindle_head_radius_mm)
        head_h = float(assembly.spindle_head_height_mm)

        def _check_trunnion_oob(a_d: float, b_d: float, c_d: float) -> bool:
            if not (assembly.has_trunnion and (abs(a_d) > 1e-2 or abs(b_d) > 1e-2)):
                return False
            pivot_z = float(assembly.trunnion_pivot_z)
            bed_z_lim = float(machine.axis_limits.z_min) - 2.0
            col_x_lim = max(abs(float(machine.axis_limits.x_min)), abs(float(machine.axis_limits.x_max))) + 35.0
            col_y_lim = max(abs(float(machine.axis_limits.y_min)), abs(float(machine.axis_limits.y_max))) + 35.0
            for pt in trun_corners:
                wx, wy, wz = trunnion_world_transform(
                    pt, a_d, b_d, c_d, pivot_z, assembly.five_axis_kinematics
                )
                if wz < bed_z_lim or abs(wx) > col_x_lim or abs(wy) > col_y_lim:
                    return True
            return False

        def _eval_contour_body_and_poses(
            pts_2d: list[tuple[float, float]],
            ox_: float,
            oy_: float,
            oz_: float,
            u_v: tuple[float, float, float],
            v_v: tuple[float, float, float],
            n_v: tuple[float, float, float],
            z_top_l: float,
            z_bot_l: float,
            t_r: float,
            *,
            strict_replan: bool = False,
            z_safe_l: float = 15.0,
            check_floor_zero: bool = False,
        ) -> tuple[bool, list[tuple[tuple[float, float, float], tuple[float, float, float]]]]:
            sample_2d: list[tuple[float, float]] = list(pts_2d)
            cx2 = sum(p[0] for p in pts_2d) / len(pts_2d)
            cy2 = sum(p[1] for p in pts_2d) / len(pts_2d)
            sample_2d.append((cx2, cy2))
            max_edge_step = max(1.5, t_r * 0.75) if strict_replan else 1e9
            for i_pt in range(len(pts_2d)):
                p_a = pts_2d[i_pt]
                p_b = pts_2d[(i_pt + 1) % len(pts_2d)]
                elen = math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1])
                n_sub = max(2, min(24, int(math.ceil(elen / max_edge_step)))) if strict_replan else 2
                for k_sub in range(1, n_sub):
                    frac = k_sub / n_sub
                    sample_2d.append((p_a[0] + (p_b[0] - p_a[0]) * frac, p_a[1] + (p_b[1] - p_a[1]) * frac))

            body_caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
            out_poses: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
            cap_r = max(0.15, t_r + (0.12 if strict_replan else -0.05))
            flat_z_off = 0.0 if check_floor_zero else (0.12 if strict_replan else 0.18)
            z_clear_lo = z_bot_l + cap_r + (0.02 if check_floor_zero else (0.04 if strict_replan else 0.18))
            z_clear_hi = max(z_clear_lo + 0.2, (max(z_top_l + 2.0, z_safe_l) if strict_replan else z_top_l + 2.0))
            flat_r = max(0.0, t_r + (0.12 if strict_replan else -0.18))
            flat_cap_r = 0.10 if strict_replan else 0.14
            z_flat = z_bot_l + flat_z_off
            for lu, lv in sample_2d:
                pw_x = ox_ + lu * u_v[0] + lv * v_v[0]
                pw_y = oy_ + lu * u_v[1] + lv * v_v[1]
                pw_z = oz_ + lu * u_v[2] + lv * v_v[2]
                c0 = (pw_x + z_clear_lo * n_v[0], pw_y + z_clear_lo * n_v[1], pw_z + z_clear_lo * n_v[2])
                c1 = (pw_x + z_clear_hi * n_v[0], pw_y + z_clear_hi * n_v[1], pw_z + z_clear_hi * n_v[2])
                body_caps.append((c0, c1, cap_r))
                if flat_r > 0.3:
                    fx = pw_x + z_flat * n_v[0]
                    fy = pw_y + z_flat * n_v[1]
                    fz = pw_z + z_flat * n_v[2]
                    d45 = flat_r * 0.70710678
                    for du_x, du_y, du_z in (
                        (flat_r * u_v[0], flat_r * u_v[1], flat_r * u_v[2]),
                        (flat_r * v_v[0], flat_r * v_v[1], flat_r * v_v[2]),
                        (d45 * (u_v[0] + v_v[0]), d45 * (u_v[1] + v_v[1]), d45 * (u_v[2] + v_v[2])),
                        (d45 * (u_v[0] - v_v[0]), d45 * (u_v[1] - v_v[1]), d45 * (u_v[2] - v_v[2])),
                    ):
                        body_caps.append(
                            ((fx - du_x, fy - du_y, fz - du_z), (fx + du_x, fy + du_y, fz + du_z), flat_cap_r)
                        )
                p_bot = (pw_x + z_bot_l * n_v[0], pw_y + z_bot_l * n_v[1], pw_z + z_bot_l * n_v[2])
                out_poses.append((p_bot, n_v))
                if z_top_l > z_bot_l + 2.0:
                    zm = 0.5 * (z_bot_l + z_top_l)
                    out_poses.append(
                        ((pw_x + zm * n_v[0], pw_y + zm * n_v[1], pw_z + zm * n_v[2]), n_v)
                    )
            for i_pt in range(len(pts_2d)):
                pa_u, pa_v = pts_2d[i_pt]
                pb_u, pb_v = pts_2d[(i_pt + 1) % len(pts_2d)]
                e0 = (
                    ox_ + pa_u * u_v[0] + pa_v * v_v[0] + z_flat * n_v[0],
                    oy_ + pa_u * u_v[1] + pa_v * v_v[1] + z_flat * n_v[1],
                    oz_ + pa_u * u_v[2] + pa_v * v_v[2] + z_flat * n_v[2],
                )
                e1 = (
                    ox_ + pb_u * u_v[0] + pb_v * v_v[0] + z_flat * n_v[0],
                    oy_ + pb_u * u_v[1] + pb_v * v_v[1] + z_flat * n_v[1],
                    oz_ + pb_u * u_v[2] + pb_v * v_v[2] + z_flat * n_v[2],
                )
                body_caps.append((e0, e1, flat_cap_r))
            body_res = _bvh_check_capsules_batch(part_bvh, body_caps)
            pen_lim = 0.008 if strict_replan else 0.04
            is_clear = not any(hit and pen > pen_lim for hit, pen, _ in body_res)
            if is_clear and hasattr(part_bvh, "check_mill_segments_gouge_json") and len(pts_2d) >= 2:
                # Exact analytical cutter-vs-triangle check along contour edges (matches simulation gate)
                fl_chk = max(18.0, float(z_top_l - z_bot_l) + 8.0)
                seg_queries = []
                for i_pt in range(len(pts_2d)):
                    pa_u, pa_v = pts_2d[i_pt]
                    pb_u, pb_v = pts_2d[(i_pt + 1) % len(pts_2d)]
                    p0_w = (
                        ox_ + pa_u * u_v[0] + pa_v * v_v[0] + z_bot_l * n_v[0],
                        oy_ + pa_u * u_v[1] + pa_v * v_v[1] + z_bot_l * n_v[1],
                        oz_ + pa_u * u_v[2] + pa_v * v_v[2] + z_bot_l * n_v[2],
                    )
                    p1_w = (
                        ox_ + pb_u * u_v[0] + pb_v * v_v[0] + z_bot_l * n_v[0],
                        oy_ + pb_u * u_v[1] + pb_v * v_v[1] + z_bot_l * n_v[1],
                        oz_ + pb_u * u_v[2] + pb_v * v_v[2] + z_bot_l * n_v[2],
                    )
                    seg_queries.append((p0_w, p1_w, n_v, n_v, float(t_r), fl_chk, False))
                g_rep = json.loads(part_bvh.check_mill_segments_gouge_json(seg_queries, 0.06))
                if int(g_rep.get("gouge_count", 0)) > 0:
                    is_clear = False
            return is_clear, out_poses

        def _poses_hit_holder_or_trunnion(
            test_poses: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
            test_flute: float,
            test_r: float,
            a_d: float,
            b_d: float,
            c_d: float,
        ) -> bool:
            res_h = evaluate_tool_assembly_clearances_batch(
                test_poses,
                fix_bvh=fix_bvh,
                part_bvh=part_bvh,
                flute_length_mm=test_flute,
                holder_length_mm=h_len,
                holder_radius_mm=h_rad,
                collet_radius_mm=collet_r,
                spindle_head_radius_mm=head_r,
                spindle_head_height_mm=head_h,
                safety_margin_mm=0.35,
            )
            if any(hit for hit, _, _ in res_h):
                return True
            if assembly.has_trunnion:
                t_poses = [(tip, a_d, b_d, c_d) for tip, _ in test_poses]
                res_t = evaluate_trunnion_clearances_batch(
                    t_poses,
                    assembly,
                    trunnion_bvh=trunnion_bvh,
                    cutter_radius_mm=test_r,
                    flute_length_mm=test_flute,
                    holder_length_mm=h_len,
                    holder_radius_mm=h_rad,
                    safety_margin_mm=0.35,
                )
                if any(hit for hit, _, _ in res_t):
                    return True
            return False

        kept_ops = []
        for op in setup.operations:
            if op.kind != OperationKind.MILL_3PLUS2_INDEXED:
                kept_ops.append(op)
                continue

            replan_stats["total_3plus2"] += 1
            orig_raw = op.params.get("plane_origin")
            norm_raw = op.params.get("plane_normal")
            if not orig_raw or not norm_raw or len(orig_raw) != 3 or len(norm_raw) != 3:
                kept_ops.append(op)
                replan_stats["kept_as_is"] += 1
                continue

            ox, oy, oz = float(orig_raw[0]), float(orig_raw[1]), float(orig_raw[2])
            nx, ny, nz = float(norm_raw[0]), float(norm_raw[1]), float(norm_raw[2])
            u_vec, v_vec, n_vec = tilted_plane_basis((nx, ny, nz))
            a_raw, b_raw, c_raw, ok_lim = solve_5axis_ik_within_limits(n_vec, machine)
            a_deg = float(a_raw or 0.0)
            b_deg = float(b_raw or 0.0)
            c_deg = float(c_raw or 0.0)
            angle_blocked = (not ok_lim) or _check_trunnion_oob(a_deg, b_deg, c_deg)

            tool = proj.get_tool(op.tool_id)
            tool_d = float(tool.diameter)
            tool_r = tool_d * 0.5
            flute_len = float(tool.flute_length or 26.0)
            ftype = str(op.params.get("feature_type", "contour")).lower()

            if ftype == "drill":
                if angle_blocked:
                    replan_stats["dropped_unreachable"] += 1
                    continue
                depth = float(op.params.get("hole_depth", 8.0) or 8.0)
                r_pl = float(op.params.get("r_plane", 3.0) or 3.0)
                z_safe_loc = float(op.params.get("z_safe", max(r_pl + 10.0, 20.0)) or 20.0)
                p_bot = (ox - depth * n_vec[0], oy - depth * n_vec[1], oz - depth * n_vec[2])
                p_top = (ox + r_pl * n_vec[0], oy + r_pl * n_vec[1], oz + r_pl * n_vec[2])
                drill_caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
                d_r = max(0.15, tool_r - 0.12)
                app_lo = d_r + 0.35
                app_hi = max(app_lo + 0.5, z_safe_loc)
                drill_caps.append(
                    (
                        (ox + app_lo * n_vec[0], oy + app_lo * n_vec[1], oz + app_lo * n_vec[2]),
                        (ox + app_hi * n_vec[0], oy + app_hi * n_vec[1], oz + app_hi * n_vec[2]),
                        d_r,
                    )
                )
                if depth > 2.0 * d_r + 0.8:
                    bore_hi = d_r + 0.35
                    bore_lo = depth - d_r - 0.35
                    drill_caps.append(
                        (
                            (ox - bore_hi * n_vec[0], oy - bore_hi * n_vec[1], oz - bore_hi * n_vec[2]),
                            (ox - bore_lo * n_vec[0], oy - bore_lo * n_vec[1], oz - bore_lo * n_vec[2]),
                            max(0.12, tool_r - 0.25),
                        )
                    )
                if any(hit and pen > 0.08 for hit, pen, _ in _bvh_check_capsules_batch(part_bvh, drill_caps)):
                    replan_stats["dropped_unreachable"] += 1
                    continue
                poses = [(p_bot, n_vec), ((ox, oy, oz), n_vec), (p_top, n_vec)]
                if _poses_hit_holder_or_trunnion(poses, flute_len, tool_r, a_deg, b_deg, c_deg):
                    resolved_tool = None
                    max_ext = min(80.0, max(flute_len + 28.0, tool_d * 10.0))
                    for cand_fl in (round(flute_len + 14.0, 1), round(flute_len + 28.0, 1)):
                        if cand_fl <= max_ext + 0.5 and not _poses_hit_holder_or_trunnion(
                            poses, cand_fl, tool_r, a_deg, b_deg, c_deg
                        ):
                            resolved_tool = _make_or_reuse_replan_tool(proj, tool, new_flute_len=cand_fl)
                            break
                    if resolved_tool is None:
                        replan_stats["dropped_unreachable"] += 1
                        continue
                    op = op.model_copy(update={"tool_id": resolved_tool.id})
                    replan_stats["replanned_extended_reach"] += 1
                else:
                    replan_stats["kept_as_is"] += 1
                kept_ops.append(op)
                continue

            # Contour / planar 3+2 face operation with multi-strategy smart replanning
            contour = op.params.get("contour") or []
            z_top_loc = float(op.params.get("z_top", 4.0) or 4.0)
            z_bot_loc = float(op.params.get("z_bottom", 0.0) or 0.0)
            z_safe_loc = float(op.params.get("z_safe", max(z_top_loc + 12.0, 20.0)) or 20.0)
            if not contour:
                replan_stats["dropped_unreachable"] += 1
                continue
            pts_2d: list[tuple[float, float]] = [(float(pt[0]), float(pt[1])) for pt in contour]

            active_pts = pts_2d
            active_d = tool_d
            active_fl = flute_len
            active_n = n_vec
            active_u, active_v = u_vec, v_vec
            active_z_bot = z_bot_loc
            active_z_top = z_top_loc
            active_a, active_b, active_c = a_deg, b_deg, c_deg
            replan_reason: Optional[str] = None
            poses: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []

            body_ok = False
            if not angle_blocked:
                body_ok, poses = _eval_contour_body_and_poses(
                    active_pts, ox, oy, oz, active_u, active_v, active_n, active_z_top, active_z_bot, active_d * 0.5
                )

            # Strategy 1: Smaller cutter diameter to clear narrow overhanging corners
            if not angle_blocked and not body_ok:
                smaller_cands = [
                    round(tool_d * 0.7, 1),
                    round(tool_d * 0.5, 1),
                    max(2.0, round(tool_d * 0.35, 1)),
                ]
                seen_d: set[float] = set()
                for cand_d in smaller_cands:
                    if cand_d < 1.5 or cand_d >= tool_d - 0.35 or cand_d in seen_d:
                        continue
                    seen_d.add(cand_d)
                    ok_c, poses_c = _eval_contour_body_and_poses(
                        active_pts, ox, oy, oz, active_u, active_v, active_n, active_z_top, active_z_bot, cand_d * 0.5,
                        strict_replan=True, z_safe_l=z_safe_loc,
                    )
                    if ok_c:
                        active_d = cand_d
                        active_fl = min(active_fl, round(max(12.0, cand_d * 4.5), 1))
                        poses = poses_c
                        body_ok = True
                        replan_reason = "smaller_tool"
                        break

            # Strategy 2: Clipper2 inward contour inset to bypass overhanging side walls
            if not angle_blocked and not body_ok:
                diam_trials = [tool_d]
                for scale in (0.6, 0.4):
                    sd = max(2.0, round(tool_d * scale, 1))
                    if sd < tool_d - 0.4 and sd not in diam_trials:
                        diam_trials.append(sd)
                for cand_d in diam_trials:
                    for inset_mm in (0.5, 1.0, 2.0, 3.5, 5.0):
                        shrunk = _clipper_safe_inset_contour(pts_2d, inset_mm)
                        if not shrunk:
                            continue
                        ok_i, poses_i = _eval_contour_body_and_poses(
                            shrunk, ox, oy, oz, active_u, active_v, active_n, active_z_top, active_z_bot, cand_d * 0.5,
                            strict_replan=True, z_safe_l=z_safe_loc,
                        )
                        if ok_i:
                            active_pts = shrunk
                            active_d = cand_d
                            if cand_d < tool_d - 0.1:
                                active_fl = min(active_fl, round(max(12.0, cand_d * 5.0), 1))
                            poses = poses_i
                            body_ok = True
                            replan_reason = "clipper_inset"
                            break
                    if body_ok:
                        break

            # Strategy 3: Holder / trunnion clearance via extended flute reach or Clipper2 inset
            holder_ok = False
            if not angle_blocked and body_ok:
                if not _poses_hit_holder_or_trunnion(
                    poses, active_fl, active_d * 0.5, active_a, active_b, active_c
                ):
                    holder_ok = True
                else:
                    max_ext = min(80.0, max(flute_len + 28.0, active_d * 10.0))
                    ext_cands = []
                    for cf in (round(active_fl + 14.0, 1), round(active_fl + 28.0, 1), round(max_ext, 1)):
                        if cf > active_fl + 0.5 and cf <= max_ext + 0.5 and cf not in ext_cands:
                            ext_cands.append(cf)
                    for cand_fl in ext_cands:
                        if not _poses_hit_holder_or_trunnion(
                            poses, cand_fl, active_d * 0.5, active_a, active_b, active_c
                        ):
                            active_fl = cand_fl
                            holder_ok = True
                            replan_reason = replan_reason or "extended_reach"
                            break
                    # If holder still collides near perimeter walls, try Clipper2 inset with extended reach
                    if not holder_ok:
                        for inset_mm in (1.5, 3.0, 5.0):
                            shrunk = _clipper_safe_inset_contour(active_pts, inset_mm)
                            if not shrunk:
                                continue
                            ok_i, poses_i = _eval_contour_body_and_poses(
                                shrunk, ox, oy, oz, active_u, active_v, active_n, active_z_top, active_z_bot, active_d * 0.5,
                                strict_replan=True, z_safe_l=z_safe_loc,
                            )
                            if not ok_i:
                                continue
                            for cand_fl in [active_fl, *ext_cands]:
                                if not _poses_hit_holder_or_trunnion(
                                    poses_i, cand_fl, active_d * 0.5, active_a, active_b, active_c
                                ):
                                    active_pts = shrunk
                                    active_fl = cand_fl
                                    poses = poses_i
                                    holder_ok = True
                                    replan_reason = "clipper_inset"
                                    break
                            if holder_ok:
                                break

            # Strategy 4: Safe A/B/C normal tilt correction (6..12 deg) with non-gouging Z-floor lift
            if not (not angle_blocked and body_ok and holder_ok):
                tilt_resolved = False
                # Convert original 2D contour points at z_bot_loc to 3D world points
                world_pts = [
                    (
                        ox + lu * u_vec[0] + lv * v_vec[0] + z_bot_loc * n_vec[0],
                        oy + lu * u_vec[1] + lv * v_vec[1] + z_bot_loc * n_vec[1],
                        oz + lu * u_vec[2] + lv * v_vec[2] + z_bot_loc * n_vec[2],
                    )
                    for lu, lv in active_pts
                ]
                for tilt_deg in (6.0, 12.0):
                    rad = math.radians(tilt_deg)
                    ct, st = math.cos(rad), math.sin(rad)
                    for dir_vec in (u_vec, (-u_vec[0], -u_vec[1], -u_vec[2]), v_vec, (-v_vec[0], -v_vec[1], -v_vec[2])):
                        cand_n_raw = (
                            ct * n_vec[0] + st * dir_vec[0],
                            ct * n_vec[1] + st * dir_vec[1],
                            ct * n_vec[2] + st * dir_vec[2],
                        )
                        u2, v2, n2 = tilted_plane_basis(cand_n_raw)
                        a2, b2, c2, ok2 = solve_5axis_ik_within_limits(n2, machine)
                        if not ok2:
                            continue
                        a2_f, b2_f, c2_f = float(a2 or 0.0), float(b2 or 0.0), float(c2 or 0.0)
                        if _check_trunnion_oob(a2_f, b2_f, c2_f):
                            continue
                        proj_2d: list[tuple[float, float]] = []
                        z_shifts: list[float] = []
                        for wx, wy, wz in world_pts:
                            dx, dy, dz = wx - ox, wy - oy, wz - oz
                            proj_2d.append((round(dx * u2[0] + dy * u2[1] + dz * u2[2], 3), round(dx * v2[0] + dy * v2[1] + dz * v2[2], 3)))
                            z_shifts.append(dx * n2[0] + dy * n2[1] + dz * n2[2])
                        # Lift floor above the highest tilted vertex + cutter edge sine projection + stock allowance to guarantee 0 gouges
                        z_bot_safe = round(max(z_shifts) + (active_d * 0.5) * st + 0.35, 3)
                        z_top_safe = round(max(z_top_loc, z_bot_safe + 0.8), 3)
                        if z_top_safe <= z_bot_safe + 0.2:
                            continue
                        ok_t, poses_t = _eval_contour_body_and_poses(
                            proj_2d, ox, oy, oz, u2, v2, n2, z_top_safe, z_bot_safe, active_d * 0.5,
                            strict_replan=True, z_safe_l=z_safe_loc, check_floor_zero=True,
                        )
                        if not ok_t:
                            continue
                        max_ext_t = min(80.0, max(active_fl + 28.0, active_d * 10.0))
                        for cand_fl in (active_fl, round(min(max_ext_t, active_fl + 20.0), 1)):
                            if not _poses_hit_holder_or_trunnion(
                                poses_t, cand_fl, active_d * 0.5, a2_f, b2_f, c2_f
                            ):
                                active_pts = proj_2d
                                active_fl = cand_fl
                                active_n = n2
                                active_z_bot = z_bot_safe
                                active_z_top = z_top_safe
                                body_ok = True
                                holder_ok = True
                                angle_blocked = False
                                replan_reason = "tilted_angle"
                                tilt_resolved = True
                                break
                        if tilt_resolved:
                            break
                    if tilt_resolved:
                        break

            if angle_blocked or not body_ok or not holder_ok:
                replan_stats["dropped_unreachable"] += 1
                continue

            # Apply replanned tool / contour / plane updates
            new_tool = _make_or_reuse_replan_tool(
                proj,
                tool,
                new_diameter=active_d if abs(active_d - tool_d) >= 0.1 else None,
                new_flute_len=active_fl if abs(active_fl - flute_len) >= 0.5 else None,
            )
            if replan_reason is not None:
                new_params = dict(op.params)
                new_params["contour"] = [[round(p[0], 3), round(p[1], 3)] for p in active_pts]
                new_params["plane_normal"] = [round(active_n[0], 6), round(active_n[1], 6), round(active_n[2], 6)]
                new_params["z_bottom"] = round(active_z_bot, 3)
                new_params["z_top"] = round(active_z_top, 3)
                new_params["replan_strategy"] = replan_reason
                op = op.model_copy(update={"tool_id": new_tool.id, "params": new_params})
                stat_key = f"replanned_{replan_reason}"
                replan_stats[stat_key] = replan_stats.get(stat_key, 0) + 1
            else:
                replan_stats["kept_as_is"] += 1

            kept_ops.append(op)
        setup.operations = kept_ops

    proj.metadata["replan_3plus2"] = replan_stats


class OpenCAMService:
    """Stateful session-managed service facade with stable JSON contracts."""

    def __init__(self, workspace_dir: str | Path = "out/workspace") -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.libraries = UserLibraryStore(self.workspace_dir / "libraries")
        self._parts: dict[str, _PartSession] = {}
        self._projects: dict[str, _ProjectSession] = {}
        self._custom_machine_trees: dict[str, dict[str, Any]] = {}

    def list_machines(self) -> list[dict[str, Any]]:
        return [m.model_dump() for m in self.libraries.list_machines()]

    def search_machine_catalog(
        self,
        *,
        brand: Optional[str] = None,
        kind: Optional[str] = None,
        controller: Optional[str] = None,
        query: Optional[str] = None,
        min_x: Optional[float] = None,
        min_od: Optional[float] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        from opencam.models.machine_catalog import search_machine_catalog as _search

        return _search(
            brand=brand,
            kind=kind,
            controller=controller,
            query=query,
            min_x=min_x,
            min_od=min_od,
            limit=limit,
            offset=offset,
        )

    def activate_catalog_machine(self, key: str) -> dict[str, Any]:
        from opencam.models.machine_builder import dump_machine_definition_yaml
        from opencam.models.machine_catalog import (
            build_parametric_machine_definition,
            get_catalog_entry,
        )
        from opencam.models.machines import register_custom_machine

        entry = get_catalog_entry(key)
        if entry is None:
            raise KeyError(f"Catalog machine '{key}' not found")
        defn = build_parametric_machine_definition(entry)
        profile = defn.to_machine_profile()
        try:
            register_custom_machine(profile)
        except ValueError:
            pass
        self.libraries.upsert_machine(profile)
        tree_spec = defn.to_collision_tree_spec()
        self._custom_machine_trees[profile.key] = tree_spec
        return {
            "activated": True,
            "entry": entry.to_summary_dict(),
            "profile": profile.model_dump(mode="json"),
            "yaml": dump_machine_definition_yaml(defn),
            "kinematic_tree": tree_spec,
        }

    def import_step_machine(
        self,
        step_path: str | Path,
        *,
        machine_key: Optional[str] = None,
        machine_name: Optional[str] = None,
        manufacturer: str = "Custom STEP",
        kind: str = "mill_3axis",
        default_postprocessor: str = "fanuc",
        role_overrides: Optional[dict[str, str]] = None,
        include_meshes: bool = True,
    ) -> dict[str, Any]:
        from opencam.models.machine_builder import import_step_machine_assembly
        from opencam.models.machines import register_custom_machine

        p = Path(step_path)
        key_hint = (machine_key or f"step_{p.stem}").strip()
        kind_raw = kind.strip().lower()
        kind_enum = MachineKind({"lathe_2axis": "lathe", "multichannel_mill_turn": "mill_turn_multichannel"}.get(kind_raw, kind_raw))
        res = import_step_machine_assembly(
            p,
            machine_key=key_hint,
            machine_name=machine_name,
            manufacturer=manufacturer,
            kind=kind_enum,
            default_postprocessor=default_postprocessor,
            role_overrides=role_overrides,
        )
        profile = res["profile"]
        try:
            register_custom_machine(profile)
        except ValueError:
            pass
        self.libraries.upsert_machine(profile)
        self._custom_machine_trees[profile.key] = res["kinematic_tree"]
        tree_out = res["kinematic_tree"]
        if not include_meshes:
            tree_out = {
                "machine_key": tree_out["machine_key"],
                "collision_pairs": tree_out["collision_pairs"],
                "nodes": [
                    {k: v for k, v in n.items() if k not in {"mesh_vertices", "mesh_indices"}}
                    for n in tree_out["nodes"]
                ],
            }
        return {
            "registered": True,
            "profile": profile.model_dump(mode="json"),
            "yaml": res["yaml"],
            "solid_count": res["solid_count"],
            "nodes_summary": res["nodes_summary"],
            "kinematic_tree": tree_out,
        }

    def list_materials(self) -> list[dict[str, Any]]:
        return [m.model_dump() for m in self.libraries.list_materials()]

    def _resolve_machine(self, machine_key: str) -> MachineProfile:
        key = machine_key.strip().lower()
        for m in self.libraries.list_machines():
            if m.key.lower() == key:
                return m
        return get_machine_profile(machine_key)

    def _resolve_material(self, material_key: str) -> Optional[MaterialSpec]:
        key = material_key.strip().lower()
        for m in self.libraries.list_materials():
            if m.key.lower() == key:
                return m
        return None

    def calculate_cutting_regime(
        self,
        tool: ToolSpec,
        material: str = "steel_45",
        machine_key: str = "haas_sl30",
        diameter_mm: Optional[float] = None,
        ap_mm: float = 2.0,
        ae_mm: Optional[float] = None,
        vc_override: Optional[float] = None,
        feed_override: Optional[float] = None,
    ) -> dict[str, Any]:
        try:
            mach = self._resolve_machine(machine_key)
            max_rpm = mach.live_tool_max_rpm if tool.live_tool else mach.spindle_max_rpm
            power_kw = mach.spindle_power_kw
        except KeyError:
            max_rpm, power_kw = 6000, 18.5
        mat_spec = self._resolve_material(material)
        cond = compute_cutting_conditions(
            tool=tool,
            material=material,
            diameter_mm=diameter_mm,
            max_rpm=max_rpm,
            vc_override=vc_override,
            feed_override=feed_override,
            ap_mm=ap_mm,
            ae_mm=ae_mm,
            spindle_power_kw=power_kw,
            material_spec=mat_spec,
        )
        return cond.model_dump()

    def upsert_library_tool(self, tool: ToolSpec) -> list[dict[str, Any]]:
        return [t.model_dump() for t in self.libraries.upsert_tool(tool)]

    def upsert_library_tools_batch(self, tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [t.model_dump() for t in self.libraries.upsert_tools_batch(tools)]

    def delete_library_tool(self, tool_id: str) -> list[dict[str, Any]]:
        return [t.model_dump() for t in self.libraries.delete_tool(tool_id)]

    def upsert_library_holder(self, holder: HolderSpec) -> list[dict[str, Any]]:
        return [h.model_dump() for h in self.libraries.upsert_holder(holder)]

    def upsert_library_holders_batch(self, holders: list[HolderSpec]) -> list[dict[str, Any]]:
        return [h.model_dump() for h in self.libraries.upsert_holders_batch(holders)]

    def delete_library_holder(self, holder_id: str) -> list[dict[str, Any]]:
        return [h.model_dump() for h in self.libraries.delete_holder(holder_id)]

    def import_library_tools(
        self,
        content: str,
        fmt: str = "auto",
        merge: bool = True,
        strict: bool = False,
    ) -> dict[str, Any]:
        result = import_tools(content, fmt=fmt, strict=strict)  # type: ignore[arg-type]
        if merge and result.tools:
            all_tools = self.libraries.upsert_tools_batch(result.tools)
        else:
            all_tools = self.libraries.list_tools()
        return {
            **result.model_dump(),
            "library_count": len(all_tools),
            "library_tools": [t.model_dump() for t in all_tools],
        }

    def import_library_holders(
        self,
        content: str,
        fmt: str = "auto",
        merge: bool = True,
        strict: bool = False,
    ) -> dict[str, Any]:
        result = import_holders(content, fmt=fmt, strict=strict)  # type: ignore[arg-type]
        if merge and result.holders:
            all_holders = self.libraries.upsert_holders_batch(result.holders)
        else:
            all_holders = self.libraries.list_holders()
        return {
            **result.model_dump(),
            "library_count": len(all_holders),
            "library_holders": [h.model_dump() for h in all_holders],
        }

    def export_library_tools(self, fmt: str = "json") -> str:
        norm = fmt.strip().lower()
        tools = self.libraries.list_tools()
        if norm == "csv":
            return export_tools_csv(tools)
        if norm == "json":
            return json.dumps([t.model_dump(mode="json") for t in tools], indent=2, ensure_ascii=False)
        raise ValueError(f"Unsupported export format '{fmt}'. Choose: json, csv")

    def export_project_tools(self, project_id: str, fmt: str = "csv") -> tuple[str, str, str]:
        """Export the active project tool table as CSV or JSON."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        tools = self._projects[project_id].project.tools
        norm = fmt.strip().lower()
        if norm == "csv":
            return export_tools_csv(tools), "text/csv; charset=utf-8", f"{project_id}_tools.csv"
        if norm == "json":
            payload = json.dumps([t.model_dump(mode="json") for t in tools], indent=2, ensure_ascii=False) + "\n"
            return payload, "application/json; charset=utf-8", f"{project_id}_tools.json"
        raise ValueError(f"Unsupported export format '{fmt}'. Choose: json, csv")

    def export_library_holders(self, fmt: str = "json") -> str:
        norm = fmt.strip().lower()
        holders = self.libraries.list_holders()
        if norm == "csv":
            return export_holders_csv(holders)
        if norm == "json":
            return json.dumps([h.model_dump(mode="json") for h in holders], indent=2, ensure_ascii=False)
        raise ValueError(f"Unsupported export format '{fmt}'. Choose: json, csv")

    def upsert_library_machine(self, machine: MachineProfile) -> list[dict[str, Any]]:
        return [m.model_dump() for m in self.libraries.upsert_machine(machine)]

    def delete_library_machine(self, machine_key: str) -> list[dict[str, Any]]:
        return [m.model_dump() for m in self.libraries.delete_machine(machine_key)]

    def upsert_library_material(self, mat: MaterialSpec) -> list[dict[str, Any]]:
        return [m.model_dump() for m in self.libraries.upsert_material(mat)]

    def delete_library_material(self, material_key: str) -> list[dict[str, Any]]:
        return [m.model_dump() for m in self.libraries.delete_material(material_key)]

    # ---- Machining Knowledge Base / Reusable Process Templates ----
    def list_library_templates(self) -> list[dict[str, Any]]:
        return [t.model_dump() for t in self.libraries.list_templates()]

    def upsert_library_template(self, template: ProcessTemplateSpec | dict[str, Any]) -> dict[str, Any]:
        validated = (
            template
            if isinstance(template, ProcessTemplateSpec)
            else ProcessTemplateSpec.model_validate(template)
        )
        items = self.libraries.upsert_template(validated)
        return {
            "template": validated.model_dump(),
            "templates": [t.model_dump() for t in items],
        }

    def save_project_as_template(
        self,
        project_id: str,
        name: str,
        *,
        setup_id: Optional[str] = None,
        template_id: Optional[str] = None,
        description: str = "",
        category: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        try:
            mach = self._resolve_machine(sess.project.machine_key)
        except KeyError:
            mach = None
        tpl = create_template_from_project(
            sess.project,
            name=name,
            template_id=template_id,
            setup_id=setup_id,
            description=description,
            category=category,  # type: ignore[arg-type]
            tags=tags,
            machine=mach,
        )
        items = self.libraries.upsert_template(tpl)
        return {
            "template": tpl.model_dump(),
            "templates": [t.model_dump() for t in items],
        }

    def delete_library_template(self, template_id: str) -> list[dict[str, Any]]:
        return [t.model_dump() for t in self.libraries.delete_template(template_id)]

    def apply_template(
        self,
        project_id: str,
        template_id: str,
        *,
        setup_id: Optional[str] = None,
        replace_operations: bool = True,
        material_override: Optional[str] = None,
        adapt_geometry: bool = True,
    ) -> ApplyTemplateResult:
        """Apply a saved ProcessTemplateSpec to a project setup with Kienzle & AFR geometry recalculation."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        template = self.libraries.get_template(template_id)

        setup = next((s for s in sess.project.setups if not setup_id or s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")

        if material_override:
            setup.stock.material = material_override.strip().lower()

        part_sess = self._parts.get(sess.part_id) if sess.part_id else None
        part_analysis = part_sess.analysis if part_sess is not None else None
        part_bbox = (
            (part_sess.loaded.bbox_min, part_sess.loaded.bbox_max)
            if part_sess is not None
            else None
        )

        machine = self._resolve_machine(sess.project.machine_key)
        target_mat = self._resolve_material(setup.stock.material)
        adapted_fields: list[str] = []
        applied_ops, added_tools, regimes, warnings = apply_template_to_setup(
            sess.project,
            setup,
            template,
            machine,
            material_spec=target_mat,
            replace_operations=replace_operations,
            analysis=part_analysis,
            part_bbox=part_bbox,
            adapt_geometry=adapt_geometry,
            adapted_fields_out=adapted_fields,
        )

        # Invalidate cached CLData, simulation, fixture & G-code for the mutated setup
        sess.toolpaths.pop(setup.id, None)
        self._invalidate_setup_verification_cache(sess, setup.id)

        return ApplyTemplateResult(
            project_id=project_id,
            setup_id=setup.id,
            template_id=template.id,
            template_name=template.name,
            source_material=template.default_material,
            target_material=setup.stock.material,
            operations_applied=len(applied_ops),
            geometry_adapted=bool(adapted_fields),
            adapted_fields=adapted_fields,
            tools_added=added_tools,
            recalculated_regimes=regimes,
            warnings=warnings,
            project=sess.project,
        )

    apply_process_template = apply_template

    def nest_project(
        self,
        project_id: str,
        config: Optional[NestingConfig] = None,
    ) -> NestingResult:
        """Nest a project setup onto a multi-part fixture plate with optional Multi-WCS & tool consolidation."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        cfg = config if config is not None else NestingConfig()
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if not cfg.setup_id or s.id == cfg.setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{cfg.setup_id}' not found in project '{project_id}'")
        if setup.id not in sess.toolpaths:
            self.generate_toolpath(project_id, setup_id=setup.id)
        stp = sess.toolpaths[setup.id]
        machine = self._resolve_machine(sess.project.machine_key)
        post_key = cfg.postprocessor or sess.project.postprocessor
        post, verify_dialect = self._resolve_postprocessor(post_key)

        if isinstance(post, DeclarativePostProcessor):
            post_cfg = (
                PostProcessorConfig.model_validate(sess.project.post_config)
                if sess.project.post_config
                else None
            )
        else:
            post_cfg = PostProcessorConfig(**(sess.project.post_config or {}))

        return nest_setup_toolpath(
            setup,
            stp,
            machine,
            post,
            verify_dialect,
            cfg,
            project_id=project_id,
            post_config=post_cfg,
        )

    def backplot_gcode(
        self,
        gcode: str,
        *,
        dialect: str = "auto",
        machine_key: Optional[str] = None,
        include_mesh: bool = False,
        arc_subdiv_deg: float = 15.0,
        stock_bounds: Optional[dict[str, float]] = None,
        max_call_depth: int = 16,
        max_expanded_blocks: int = 50000,
        reset_g52_on_wcs_change: bool = False,
        filename: Optional[str] = None,
    ) -> BackplotResult:
        """Independently parse raw NC G-code text, reconstruct 3D toolpath frames, validate arcs & build optional mesh."""
        if not gcode or not gcode.strip():
            raise ValueError("Empty G-code text provided for backplotting")
        machine = self._resolve_machine(machine_key) if machine_key else None
        return backplot_gcode(
            gcode,
            dialect=dialect,
            machine=machine,
            include_mesh=include_mesh,
            arc_subdiv_deg=arc_subdiv_deg,
            stock_bounds=stock_bounds,
            max_call_depth=max_call_depth,
            max_expanded_blocks=max_expanded_blocks,
            reset_g52_on_wcs_change=reset_g52_on_wcs_change,
            filename=filename,
        )

    def _resolve_postprocessor(self, post_key: str) -> tuple[PostProcessor, str]:
        k = post_key.strip().lower()
        for defn in self.libraries.list_post_definitions():
            if defn.key == k:
                return DeclarativePostProcessor(defn), defn.base_dialect
        return get_postprocessor(k), k

    def list_postprocessors(self) -> list[dict[str, Any]]:
        builtins: list[dict[str, Any]] = [
            {
                **item,
                "declarative": False,
                "base_dialect": item["key"],
                "effective_config": get_postprocessor(item["key"]).default_config().model_dump(),
            }
            for item in list_postprocessors()
        ]
        customs: list[dict[str, Any]] = [
            {
                "key": d.key,
                "name": d.name,
                "extension": d.file_extension or ".nc",
                "declarative": True,
                "base_dialect": d.base_dialect,
                "effective_config": d.resolved_config().model_dump(),
            }
            for d in self.libraries.list_post_definitions()
        ]
        return builtins + customs

    def list_post_definitions(self) -> list[dict[str, Any]]:
        return [d.model_dump() for d in self.libraries.list_post_definitions()]

    def upsert_post_definition(
        self,
        definition: DeclarativePostDefinition | dict[str, Any] | str,
        fmt: str = "auto",
    ) -> dict[str, Any]:
        if isinstance(definition, str):
            parsed = parse_post_definition_text(definition, fmt=fmt)  # type: ignore[arg-type]
        elif isinstance(definition, DeclarativePostDefinition):
            parsed = definition
        else:
            parsed = DeclarativePostDefinition.model_validate(definition)
        items = self.libraries.upsert_post_definition(parsed)
        return {
            "definition": parsed.model_dump(),
            "yaml": dump_post_definition_yaml(parsed),
            "definitions": [d.model_dump() for d in items],
        }

    def delete_post_definition(self, key: str) -> list[dict[str, Any]]:
        return [d.model_dump() for d in self.libraries.delete_post_definition(key)]

    def export_post_definition(self, key: str, fmt: str = "yaml") -> tuple[str, str, str]:
        """Export a custom declarative postprocessor or synthesized built-in profile as YAML or JSON."""
        k = key.strip().lower()
        defn: Optional[DeclarativePostDefinition] = None
        for item in self.libraries.list_post_definitions():
            if item.key == k:
                defn = item
                break
        if defn is None:
            builtin = get_postprocessor(k)
            defn = DeclarativePostDefinition(
                key=f"{builtin.key}_shop",
                name=f"{builtin.display_name} (Shop)",
                base_dialect=builtin.key,  # type: ignore[arg-type]
                file_extension=builtin.file_extension,
                config=builtin.default_config(),
            )
        norm_fmt = fmt.strip().lower()
        if norm_fmt == "json":
            content = json.dumps(defn.model_dump(exclude_none=True), ensure_ascii=False, indent=2) + "\n"
            return content, "application/json", f"{defn.key}.json"
        if norm_fmt in {"yaml", "yml"}:
            return dump_post_definition_yaml(defn), "text/yaml; charset=utf-8", f"{defn.key}.yaml"
        raise ValueError(f"Unsupported postprocessor export format '{fmt}'. Use 'yaml' or 'json'.")

    def list_post_config_presets(self) -> dict[str, dict[str, Any]]:
        return list_post_config_presets()

    def inspect_stcp_file(self, file_path: str | Path) -> StcpInspectionReport:
        return inspect_stcp(file_path)

    def migrate_stcp_file(self, file_path: str | Path) -> PlanOperationsResponse:
        proj = stcp_to_ocam_project(file_path)
        pid = f"proj_{uuid.uuid4().hex[:10]}"
        self._projects[pid] = _ProjectSession(project_id=pid, project=proj)
        return PlanOperationsResponse(project_id=pid, project=proj)

    def import_part(self, file_path: str | Path) -> ImportPartResponse:
        p = Path(file_path)
        if p.suffix.lower() == ".dxf":
            chains = load_dxf_contours(p)
            xs = [pt[0] for ch in chains for pt in ch] or [0.0]
            ys = [pt[1] for ch in chains for pt in ch] or [0.0]
            min_x, max_x = float(min(xs)), float(max(xs))
            min_y, max_y = float(min(ys)), float(max(ys))
            w = max(10.0, max_x - min_x)
            h = max(10.0, max_y - min_y)
            plate_h = 10.0
            box_mesh = trimesh.creation.box(extents=[w, h, plate_h])
            box_mesh.apply_translation([0.5 * (min_x + max_x), 0.5 * (min_y + max_y), -0.5 * plate_h])
            edges: list[BRepEdgeInfo] = []
            for e_idx, ch in enumerate(chains, start=1):
                if len(ch) < 2:
                    continue
                pts3d = [(round(float(x), 3), round(float(y), 3), 0.0) for x, y in ch]
                length = sum(
                    math.hypot(pts3d[k + 1][0] - pts3d[k][0], pts3d[k + 1][1] - pts3d[k][1])
                    for k in range(len(pts3d) - 1)
                )
                cx = sum(pt[0] for pt in pts3d) / len(pts3d)
                cy = sum(pt[1] for pt in pts3d) / len(pts3d)
                edges.append(
                    BRepEdgeInfo(
                        edge_id=e_idx,
                        curve_type="line",
                        length_mm=round(length, 3),
                        center=(round(cx, 3), round(cy, 3), 0.0),
                        points=pts3d,
                    )
                )
            analysis = PartAnalysis(
                part_name=p.stem,
                is_rotational=False,
                total_length=plate_h,
                max_outer_diameter=round(max(w, h), 3),
                min_z=-plate_h,
                max_z=0.0,
                volume_mm3=round(w * h * plate_h, 2),
                estimated_mass_kg_steel=round(w * h * plate_h * 7.85e-6, 3),
                recommended_stock_kind="box",
                recommended_stock_diameter=round(max(w, h) + 6.0, 2),
                recommended_stock_length=plate_h + 2.0,
            )
            loaded_dxf = LoadedPart(
                path=p,
                format="dxf",
                mesh=box_mesh,
                bbox_min=(round(min_x, 3), round(min_y, 3), -plate_h),
                bbox_max=(round(max_x, 3), round(max_y, 3), 0.0),
                volume_mm3=analysis.volume_mm3,
                edge_catalog=edges,
            )
            part_id = f"dxf_{uuid.uuid4().hex[:10]}"
            self._parts[part_id] = _PartSession(part_id=part_id, loaded=loaded_dxf, analysis=analysis)
            return ImportPartResponse(
                part_id=part_id,
                file_path=str(p),
                format="dxf",
                analysis=analysis,
                mesh_vertices_count=sum(len(ch) for ch in chains),
                mesh_faces_count=len(chains),
            )

        loaded = load_part(p)
        analysis = analyze_part(loaded)
        part_id = f"part_{uuid.uuid4().hex[:10]}"
        self._parts[part_id] = _PartSession(part_id=part_id, loaded=loaded, analysis=analysis)
        return ImportPartResponse(
            part_id=part_id,
            file_path=str(p),
            format=loaded.format,
            analysis=analysis,
            mesh_vertices_count=int(len(loaded.mesh.vertices)),
            mesh_faces_count=int(len(loaded.mesh.faces)),
        )

    def generate_reference_part(
        self,
        family: str = "fitting",
        params: Optional[dict[str, Any]] = None,
        out_path: Optional[str | Path] = None,
    ) -> ImportPartResponse:
        fam = family.lower().strip()
        pdict = params or {}
        target = Path(out_path) if out_path else (self.workspace_dir / f"ref_{fam}_{uuid.uuid4().hex[:6]}.step")
        if fam == "fitting":
            generate_fitting_step(target, FittingParams(**pdict))
        elif fam == "shaft":
            generate_shaft_step(target, ShaftParams(**pdict))
        elif fam == "flange":
            generate_flange_step(target, FlangeParams(**pdict))
        elif fam in {"plate", "pocket_plate"}:
            generate_pocket_plate_step(target, PocketPlateParams(**pdict))
        elif fam == "multi_face_prism":
            generate_multi_face_prism_step(target, MultiFacePrismParams(**pdict))
        elif fam == "sculpted_mold":
            generate_sculpted_mold_step(target, SculptedMoldParams(**pdict))
        elif fam == "impeller_cone":
            generate_impeller_cone_step(target, ImpellerConeParams(**pdict))
        else:
            raise ValueError(
                f"Unknown reference part family '{family}'. "
                "Choose: fitting, shaft, flange, pocket_plate, multi_face_prism, sculpted_mold, impeller_cone"
            )
        return self.import_part(target)

    def get_part_topology(self, part_id: str, *, include_triangles: bool = True) -> dict[str, Any]:
        """Return full B-Rep topology map (faces with normals/areas/triangles + edges with polylines/adjacencies)."""
        if part_id not in self._parts:
            raise KeyError(f"Unknown part_id '{part_id}'")
        topo = build_part_topology_map(self._parts[part_id].loaded)
        topo["part_id"] = part_id
        if not include_triangles:
            topo["triangle_face_ids"] = []
        return topo

    def select_part_edge_chain(
        self,
        part_id: str,
        seed_edge_id: int,
        *,
        mode: str = "tangent",
        max_angle_deg: float = 25.0,
        preferred_face_id: Optional[int] = None,
        endpoint_tol_mm: float = 0.25,
    ) -> dict[str, Any]:
        """Auto-collect a tangent edge chain (`tangent`) or closed contour loop (`loop`) from `seed_edge_id`."""
        if part_id not in self._parts:
            raise KeyError(f"Unknown part_id '{part_id}'")
        loaded = self._parts[part_id].loaded
        mode_l = str(mode or "tangent").strip().lower()
        if mode_l == "loop":
            res = select_loop(
                loaded.edge_catalog,
                int(seed_edge_id),
                preferred_face_id=int(preferred_face_id) if preferred_face_id is not None else None,
                endpoint_tol_mm=float(endpoint_tol_mm),
            )
        elif mode_l == "tangent":
            res = select_tangent_chain(
                loaded.edge_catalog,
                int(seed_edge_id),
                max_angle_deg=float(max_angle_deg),
                endpoint_tol_mm=float(endpoint_tol_mm),
            )
        else:
            raise ValueError(f"Unsupported chain mode '{mode}'. Choose: tangent, loop")
        out = res.model_dump()
        out["part_id"] = part_id
        return out

    def get_part_mesh_payload(self, part_id: str) -> dict[str, Any]:
        sess = self._parts[part_id]
        loaded = sess.loaded
        if loaded.render_vertices and loaded.render_indices and loaded.triangle_face_ids:
            verts = list(loaded.render_vertices)
            idxs = list(loaded.render_indices)
            tri_fids = list(loaded.triangle_face_ids)
            faces = [f.model_dump() for f in loaded.face_catalog]
        else:
            verts = loaded.mesh.vertices.astype(float).ravel().tolist()
            idxs = loaded.mesh.faces.astype(int).ravel().tolist()
            tri_fids = []
            faces = []
        return {
            "part_id": part_id,
            "vertices": verts,
            "indices": idxs,
            "triangle_face_ids": tri_fids,
            "faces": faces,
            "edges": [e.model_dump() for e in loaded.edge_catalog],
            "bbox_min": list(loaded.bbox_min),
            "bbox_max": list(loaded.bbox_max),
        }

    def update_setup_config(
        self,
        project_id: str,
        setup_id: str,
        wcs_code: Optional[str] = None,
        material: Optional[str] = None,
        stock_kind: Optional[str] = None,
        stock_diameter: Optional[float] = None,
        stock_width: Optional[float] = None,
        stock_depth: Optional[float] = None,
        stock_height: Optional[float] = None,
        face_allowance: Optional[float] = None,
        radial_allowance: Optional[float] = None,
        allow_x_pos: Optional[float] = None,
        allow_x_neg: Optional[float] = None,
        allow_y_pos: Optional[float] = None,
        allow_y_neg: Optional[float] = None,
        allow_z_top: Optional[float] = None,
        allow_z_bottom: Optional[float] = None,
        stickout_mm: Optional[float] = None,
        chuck_z_limit: Optional[float] = None,
        datum_x: Optional[float] = None,
        datum_y: Optional[float] = None,
        datum_z: Optional[float] = None,
        datum_preset: Optional[str] = None,
        datum_face_id: Optional[int] = None,
    ) -> PlanOperationsResponse:
        """Update WCS (G54-G59), datum origin, stock allowances, fixture stickout, or material for a setup."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found")
        if wcs_code is not None:
            clean_wcs = wcs_code.strip().upper()
            if not re.fullmatch(r"G5[4-9](\.1\s*P([1-9]|[1-9]\d))?", clean_wcs):
                raise ValueError(f"Invalid WCS code '{wcs_code}'. Allowed: G54..G59 or G54.1 P1..P99")
            setup.wcs.code = clean_wcs
        if material:
            setup.stock.material = material.strip().lower()
        if stock_kind:
            from opencam.models.project import StockKind

            setup.stock.kind = StockKind(stock_kind)

        side_allow_updated = False
        for attr, val in (
            ("allow_x_pos", allow_x_pos),
            ("allow_x_neg", allow_x_neg),
            ("allow_y_pos", allow_y_pos),
            ("allow_y_neg", allow_y_neg),
            ("allow_z_top", allow_z_top),
            ("allow_z_bottom", allow_z_bottom),
        ):
            if val is not None:
                if val < 0:
                    raise ValueError(f"{attr} must be >= 0")
                setattr(setup.stock, attr, float(val))
                side_allow_updated = True

        if radial_allowance is not None:
            if radial_allowance < 0:
                raise ValueError("radial_allowance must be >= 0")
            setup.stock.radial_allowance = float(radial_allowance)
            if stock_diameter is None and sess.part_id and sess.part_id in self._parts:
                ps = self._parts[sess.part_id]
                base_od = float(ps.analysis.max_outer_diameter or (ps.loaded.bbox_max[0] - ps.loaded.bbox_min[0]))
                setup.stock.diameter = round(max(1.0, base_od + 2.0 * float(radial_allowance)), 3)

        if side_allow_updated and sess.part_id and sess.part_id in self._parts:
            ps = self._parts[sess.part_id]
            part_w = max(1.0, float(ps.loaded.bbox_max[0] - ps.loaded.bbox_min[0]))
            part_d = max(1.0, float(ps.loaded.bbox_max[1] - ps.loaded.bbox_min[1]))
            part_h = max(1.0, float(ps.loaded.bbox_max[2] - ps.loaded.bbox_min[2]))
            if stock_width is None:
                setup.stock.width = round(part_w + setup.stock.allow_x_pos + setup.stock.allow_x_neg, 3)
            if stock_depth is None:
                setup.stock.depth = round(part_d + setup.stock.allow_y_pos + setup.stock.allow_y_neg, 3)
            if stock_height is None:
                setup.stock.height = round(part_h + setup.stock.allow_z_top + setup.stock.allow_z_bottom, 3)

        if stock_diameter is not None:
            if stock_diameter <= 0:
                raise ValueError("stock_diameter must be > 0")
            setup.stock.diameter = float(stock_diameter)
        if stock_width is not None:
            if stock_width <= 0:
                raise ValueError("stock_width must be > 0")
            setup.stock.width = float(stock_width)
        if stock_depth is not None:
            if stock_depth <= 0:
                raise ValueError("stock_depth must be > 0")
            setup.stock.depth = float(stock_depth)
        if stock_height is not None:
            if stock_height <= 0:
                raise ValueError("stock_height must be > 0")
            setup.stock.height = float(stock_height)
        if face_allowance is not None:
            if face_allowance < 0:
                raise ValueError("face_allowance must be >= 0")
            setup.stock.face_allowance = float(face_allowance)

        if stickout_mm is not None:
            if stickout_mm <= 0:
                raise ValueError("stickout_mm must be > 0")
            setup.stock.stickout_mm = float(stickout_mm)
            if chuck_z_limit is None and setup.stock.kind.value in {"cylinder", "hex_bar"}:
                setup.wcs.chuck_z_limit = round(-abs(float(stickout_mm)), 3)
        if chuck_z_limit is not None:
            setup.wcs.chuck_z_limit = float(chuck_z_limit)

        if datum_preset is not None:
            preset_norm = datum_preset.strip().lower()
            setup.wcs.datum_preset = preset_norm
            is_box = setup.stock.kind.value == "box"
            if preset_norm == "default":
                setup.wcs.datum_x, setup.wcs.datum_y, setup.wcs.datum_z = 0.0, 0.0, 0.0
            elif preset_norm == "part_top_center":
                setup.wcs.datum_x = 0.0
                setup.wcs.datum_y = 0.0
                setup.wcs.datum_z = round(setup.wcs.origin_z + setup.stock.height, 3) if is_box else 0.0
            elif preset_norm == "part_bottom_center":
                setup.wcs.datum_x = 0.0
                setup.wcs.datum_y = 0.0
                setup.wcs.datum_z = round(setup.wcs.origin_z, 3) if is_box else round(-setup.wcs.part_z_length, 3)
            elif preset_norm == "stock_corner":
                if is_box:
                    setup.wcs.datum_x = round(-0.5 * setup.stock.width, 3)
                    setup.wcs.datum_y = round(-0.5 * setup.stock.depth, 3)
                    setup.wcs.datum_z = round(setup.wcs.origin_z + setup.stock.height, 3)
                else:
                    setup.wcs.datum_x = 0.0
                    setup.wcs.datum_y = 0.0
                    setup.wcs.datum_z = round(setup.stock.face_allowance, 3)
            elif preset_norm == "picked_face":
                if datum_face_id is None:
                    raise ValueError("datum_face_id is required when datum_preset='picked_face'")
                if not sess.part_id or sess.part_id not in self._parts:
                    raise ValueError("Project has no attached CAD part for face datum selection")
                ps = self._parts[sess.part_id]
                face = next((f for f in ps.loaded.face_catalog if f.face_id == datum_face_id), None)
                if face is None:
                    raise KeyError(f"B-Rep face_id {datum_face_id} not found")
                cx = 0.5 * (ps.loaded.bbox_min[0] + ps.loaded.bbox_max[0])
                cy = 0.5 * (ps.loaded.bbox_min[1] + ps.loaded.bbox_max[1])
                fx, fy, fz = face.center
                if is_box:
                    setup.wcs.datum_x = round(float(fx - cx), 3)
                    setup.wcs.datum_y = round(float(fy - cy), 3)
                    setup.wcs.datum_z = round(float(fz), 3)
                else:
                    max_z = float(ps.loaded.bbox_max[2])
                    min_z = float(ps.loaded.bbox_min[2])
                    local_z = (fz - min_z) - setup.wcs.part_z_length if setup.wcs.flipped else (fz - max_z)
                    setup.wcs.datum_x = 0.0
                    setup.wcs.datum_y = 0.0
                    setup.wcs.datum_z = round(float(local_z), 3)
            elif preset_norm != "custom":
                raise ValueError(
                    f"Unknown datum_preset '{datum_preset}'. "
                    "Use default, part_top_center, part_bottom_center, stock_corner, picked_face, or custom."
                )

        if datum_x is not None:
            setup.wcs.datum_x = round(float(datum_x), 3)
        if datum_y is not None:
            setup.wcs.datum_y = round(float(datum_y), 3)
        if datum_z is not None:
            setup.wcs.datum_z = round(float(datum_z), 3)

        sess.toolpaths.clear()
        sess.simulations.clear()
        sess.gcodes.clear()
        return PlanOperationsResponse(project_id=project_id, part_id=sess.part_id, project=sess.project)

    def add_operation_from_face(
        self,
        project_id: str,
        setup_id: str,
        face_id: int,
        action: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create a CAD-associative CAM operation directly from a picked OpenCASCADE B-Rep face."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if not sess.part_id or sess.part_id not in self._parts:
            raise ValueError("Project has no attached B-Rep CAD part for face picking.")
        ps = self._parts[sess.part_id]
        face = next((f for f in ps.loaded.face_catalog if f.face_id == face_id), None)
        if face is None:
            raise KeyError(f"B-Rep face_id {face_id} not found in part '{sess.part_id}'")

        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")

        machine = self._resolve_machine(sess.project.machine_key)
        is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
        kind_str = (action or (face.suggested_ops[0] if face.suggested_ops else "lathe_od_finish")).lower().strip()
        kind = OperationKind(kind_str)

        # Map face global Z range into setup-local Z
        min_z, max_z = ps.loaded.bbox_min[2], ps.loaded.bbox_max[2]
        z_flipped = False
        if is_mill:
            z_hi, z_lo = round(face.z_max, 3), round(face.z_min, 3)
        else:
            origin_is_max = abs(setup.wcs.origin_z - max_z) <= abs(setup.wcs.origin_z - min_z)
            z_flipped = not origin_is_max
            za = round(face.z_max - max_z, 3) if origin_is_max else round(min_z - face.z_max, 3)
            zb = round(face.z_min - max_z, 3) if origin_is_max else round(min_z - face.z_min, 3)
            z_hi, z_lo = max(za, zb), min(za, zb)

        def _pick_tool(preferred_cats: tuple[str, ...]) -> str:
            # Iterate in strict priority order of preferred categories!
            for cat in preferred_cats:
                for t in sess.project.tools:
                    if t.category.value == cat:
                        return t.id
            return sess.project.tools[0].id

        rad = float(face.radius if face.radius is not None else max(6.0, ps.analysis.max_outer_diameter / 2.0))
        diam = round(rad * 2.0, 3)
        op_num = len(setup.operations) + 1
        op_id = f"{setup.id}_face{face_id}_{op_num:02d}"
        params: dict[str, Any] = {}

        def _face_boundary_2d() -> list[list[float]]:
            if face.boundary_xy and len(face.boundary_xy) >= 3:
                return [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in face.boundary_xy]
            if (face.x_max - face.x_min) > 0.5 and (face.y_max - face.y_min) > 0.5:
                return [
                    [round(face.x_min, 3), round(face.y_min, 3)],
                    [round(face.x_max, 3), round(face.y_min, 3)],
                    [round(face.x_max, 3), round(face.y_max, 3)],
                    [round(face.x_min, 3), round(face.y_max, 3)],
                ]
            cx, cy = float(face.center[0]), float(face.center[1])
            half = max(6.0, min(28.0, math.sqrt(max(face.area, 64.0)) * 0.4))
            return [
                [round(cx - half, 3), round(cy - half, 3)],
                [round(cx + half, 3), round(cy - half, 3)],
                [round(cx + half, 3), round(cy + half, 3)],
                [round(cx - half, 3), round(cy + half, 3)],
            ]

        def _face_edge_xyz() -> list[list[float]]:
            b2d = _face_boundary_2d()
            if face.surface_type in {"cylinder", "cone"} and face.radius is not None and face.radius > 0.5:
                cx, cy = float(face.center[0]), float(face.center[1])
                r_c = float(face.radius)
                pts_c = [
                    [
                        round(cx + r_c * math.cos(2.0 * math.pi * k / 24), 3),
                        round(cy + r_c * math.sin(2.0 * math.pi * k / 24), 3),
                        z_hi,
                    ]
                    for k in range(25)
                ]
                return pts_c
            pts_z = [[p[0], p[1], z_hi] for p in b2d]
            if len(pts_z) >= 3 and pts_z[0] != pts_z[-1]:
                pts_z.append(pts_z[0])
            return pts_z

        if kind == OperationKind.LATHE_FACE and is_mill:
            # Face milling on a milling/5-axis machine uses real XY face boundary at z_hi
            kind = OperationKind.MILL_2D_POCKET
            tool_id = _pick_tool(("endmill", "ballmill"))
            b2d = _face_boundary_2d()
            params = {
                "boundary": b2d,
                "z_top": round(z_hi + max(0.5, setup.stock.face_allowance), 3),
                "z_bottom": z_hi,
                "z_step": max(0.5, round(max(0.5, setup.stock.face_allowance), 3)),
                "z_safe": round(z_hi + 12.0, 3),
                "source_face_id": face_id,
                "bound_geometry_kind": "face",
            }
            op_name = f"{op_num:02d} Face#{face_id} Facing Z{z_hi:g}"
        elif kind == OperationKind.LATHE_OD_FINISH:
            tool_id = _pick_tool(("turning_finish", "turning_rough"))
            params = {
                "profile": [[rad, z_hi], [rad, z_lo]],
                "z_min_limit": round(z_lo - 0.5, 3),
                "no_plunge": True,
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} OD Finish D{diam:g}"
        elif kind == OperationKind.LATHE_OD_GROOVE:
            tool_id = _pick_tool(("grooving", "parting", "turning_finish"))
            params = {
                "stock_radius": setup.stock.diameter / 2.0,
                "bottom_diameter": diam,
                "outer_diameter": setup.stock.diameter,
                "z_start": z_hi,
                "z_end": z_lo,
                "width": max(2.0, round(abs(z_hi - z_lo), 3)),
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} OD Groove D{diam:g}"
        elif kind == OperationKind.LATHE_OD_THREAD:
            tool_id = _pick_tool(("threading", "turning_finish"))
            pitch = 1.5 if diam >= 16.0 else 1.0
            params = {
                "major_diameter": diam,
                "pitch": pitch,
                "z_start": round(z_hi + 2.0, 3),
                "z_end": z_lo,
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} Thread M{diam:g}x{pitch:g}"
        elif kind == OperationKind.LATHE_ID_BORE:
            tool_id = _pick_tool(("boring", "turning_finish", "drill"))
            params = {
                "pilot_diameter": max(4.0, round(diam - 4.0, 3)),
                "target_diameter": diam,
                "z_start": round(min(1.0, z_hi + 1.0), 3),
                "z_end": z_lo,
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} ID Bore D{diam:g}"
        elif kind == OperationKind.LATHE_DRILL:
            tool_id = _pick_tool(("drill", "endmill"))
            params = {
                "diameter": diam,
                "x": round(float(face.center[0]), 3) if is_mill else 0.0,
                "y": round(float(face.center[1]), 3) if is_mill else 0.0,
                "r_plane": round(z_hi + 3.0, 3) if is_mill else 2.0,
                "z_start": round(z_hi + 2.0, 3) if is_mill else 2.0,
                "z_bottom": z_lo,
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} Drill D{diam:g}"
        elif kind == OperationKind.LATHE_TAP:
            tool_id = _pick_tool(("tap", "drill", "boring"))
            params = {
                "diameter": diam,
                "pitch": 1.25 if diam <= 12.0 else 1.5,
                "z_start": round(z_hi + 2.0, 3) if is_mill else 2.0,
                "z_bottom": z_lo,
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} Tap M{diam:g}"
        elif kind == OperationKind.LATHE_FACE:
            tool_id = _pick_tool(("turning_rough", "turning_finish"))
            params = {
                "stock_radius": setup.stock.diameter / 2.0,
                "z_start": round(z_hi + 1.0, 3),
                "z_target": z_hi,
                "step_z": 1.0,
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} Facing Z{z_hi:g}"
        elif kind == OperationKind.LATHE_PARTING:
            tool_id = _pick_tool(("parting", "grooving", "turning_finish"))
            params = {
                "stock_radius": setup.stock.diameter / 2.0,
                "z_cut": z_lo,
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} Parting Z{z_lo:g}"
        elif kind == OperationKind.MILL_CHAMFER:
            tool_id = _pick_tool(("engraver", "endmill", "ballmill"))
            chamfer_sz = round(max(0.3, min(3.0, abs(z_hi - z_lo) if face.surface_type == "cone" else 0.8)), 2)
            params = {
                "chamfer_size_mm": chamfer_sz,
                "edge_points_xyz": _face_edge_xyz(),
                "z_top": z_hi,
                "z_safe": round(z_hi + 12.0, 3),
                "tool_tip_angle_deg": 90.0,
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} Chamfer C{chamfer_sz:g}"
        elif kind == OperationKind.MILL_3PLUS2_INDEXED:
            if face.surface_type == "cylinder" and face.is_internal and face.axis_dir is not None:
                tool_id = _pick_tool(("drill", "endmill"))
                ax = list(face.axis_dir)
                if ax[2] < 0:
                    ax = [-ax[0], -ax[1], -ax[2]]
                h_depth = max(2.0, round(face.depth_mm or abs(z_hi - z_lo) or 10.0, 3))
                entry_pt = [
                    round(float(face.center[0]) + 0.5 * h_depth * ax[0], 3),
                    round(float(face.center[1]) + 0.5 * h_depth * ax[1], 3),
                    round(float(face.center[2]) + 0.5 * h_depth * ax[2], 3),
                ]
                params = {
                    "feature_type": "drill",
                    "plane_normal": [round(ax[0], 4), round(ax[1], 4), round(ax[2], 4)],
                    "plane_origin": entry_pt,
                    "hole_diameter": diam,
                    "hole_depth": h_depth,
                    "source_face_id": face_id,
                }
                op_name = f"{op_num:02d} Face#{face_id} 3+2 Indexed Angled Hole D{diam:g}"
            else:
                tool_id = _pick_tool(("endmill", "ballmill"))
                half_l = round(max(5.0, min(24.0, math.sqrt(max(face.area, 64.0)) * 0.38)), 2)
                n_vec = list(face.normal)
                if n_vec[2] < -0.05:
                    n_vec = [-n_vec[0], -n_vec[1], -n_vec[2]]
                stock_w = max(float(setup.stock.width), float(setup.stock.diameter), 40.0)
                stock_d = max(float(setup.stock.depth), float(setup.stock.diameter), 40.0)
                stock_h = max(float(setup.stock.height), float(setup.stock.length), 20.0)
                z0_st = float(setup.wcs.origin_z)
                n_len = math.sqrt(n_vec[0] ** 2 + n_vec[1] ** 2 + n_vec[2] ** 2) or 1.0
                nu = (n_vec[0] / n_len, n_vec[1] / n_len, n_vec[2] / n_len)
                ox, oy, oz = float(face.center[0]), float(face.center[1]), float(face.center[2])
                max_proj = 15.0
                for sx in (-0.5 * stock_w, 0.5 * stock_w):
                    for sy in (-0.5 * stock_d, 0.5 * stock_d):
                        for sz in (z0_st, z0_st + stock_h):
                            proj = (sx - ox) * nu[0] + (sy - oy) * nu[1] + (sz - oz) * nu[2]
                            if proj > max_proj:
                                max_proj = proj
                z_safe_3p2 = round(max(18.0, max_proj + 18.0), 2)
                world_z_safe_3p2 = round(z0_st + stock_h + 28.0, 2)
                params = {
                    "plane_normal": n_vec,
                    "plane_origin": list(face.center),
                    "contour": [[-half_l, -half_l], [half_l, -half_l], [half_l, half_l], [-half_l, half_l]],
                    "z_top": 2.5,
                    "z_bottom": 0.0,
                    "z_step": 1.25,
                    "z_safe": z_safe_3p2,
                    "world_z_safe": world_z_safe_3p2,
                    "source_face_id": face_id,
                }
                op_name = f"{op_num:02d} Face#{face_id} 3+2 Indexed Face"
        elif kind in {OperationKind.MILL_5AXIS_SURFACE, OperationKind.MILL_5AXIS_SWARF}:
            tool_id = _pick_tool(("ballmill", "endmill"))
            params = {
                "z_base": z_lo,
                "z_bottom": z_lo,
                "z_top": max(z_hi, z_lo + 8.0),
                "dome_radius": max(10.0, rad),
                "bottom_radius": max(10.0, rad),
                "top_radius": max(8.0, rad * 0.8),
                "source_face_id": face_id,
            }
            op_name = f"{op_num:02d} Face#{face_id} 5-Axis {kind.value}"
        elif kind in {
            OperationKind.MILL_2D_POCKET,
            OperationKind.MILL_2D_CONTOUR,
            OperationKind.MILL_HSM_ADAPTIVE,
            OperationKind.MILL_REST_MACHINING,
        }:
            tool_id = _pick_tool(("endmill", "ballmill"))
            pts = _face_boundary_2d()
            z_depth_span = abs(z_hi - z_lo)
            z_top_op = round(z_hi + (0.5 if z_depth_span < 0.2 else 0.0), 3)
            z_bot_op = round(z_lo if z_depth_span >= 0.2 else (z_hi - 3.0 if kind != OperationKind.MILL_2D_CONTOUR else z_hi), 3)
            params = {
                "contour" if kind == OperationKind.MILL_2D_CONTOUR else "boundary": pts,
                "z_top": z_top_op,
                "z_bottom": z_bot_op,
                "z_step": max(1.0, round(min(2.5, max(1.0, abs(z_top_op - z_bot_op) * 0.5)), 2)),
                "z_safe": round(z_top_op + 12.0, 3),
                "source_face_id": face_id,
                "bound_geometry_kind": "face",
            }
            if kind == OperationKind.MILL_REST_MACHINING:
                params["prev_tool_diameter"] = 16.0
            op_name = f"{op_num:02d} Face#{face_id} {kind.value} Z{z_hi:g}"
        elif kind == OperationKind.MILLTURN_HEX_C_AXIS:
            tool_id = _pick_tool(("endmill",))
            af = round(max(14.0, abs(face.center[0]) * 2.0 or abs(face.center[1]) * 2.0 or 24.0), 2)
            params = {
                "across_flats": af,
                "z_start": z_hi,
                "z_end": z_lo,
                "use_polar": machine.supports_polar_interpolation,
            }
            op_name = f"{op_num:02d} Face#{face_id} C-Axis Flat S{af:g}"
        elif kind == OperationKind.MILLTURN_ENGRAVE_C_AXIS:
            tool_id = _pick_tool(("engraver", "endmill"))
            params = {
                "text": "OC-1.0",
                "z_surface": z_hi,
                "depth": 0.25,
                "use_polar": machine.supports_polar_interpolation,
            }
            op_name = f"{op_num:02d} Face#{face_id} C-Axis Engrave"
        elif kind == OperationKind.MILL_CURVED_ENGRAVE:
            tool_id = _pick_tool(("engraver", "ballmill", "endmill"))
            stype = "cone" if face.surface_type == "cone" else "cylinder"
            r_start = face.radius_start if face.radius_start is not None else rad
            r_end = (
                face.radius_end
                if face.radius_end is not None
                else (round(rad * 0.85, 3) if stype == "cone" else rad)
            )
            if z_flipped:
                r_start, r_end = r_end, r_start
            params = {
                "text": "OC-2026",
                "surface_type": stype,
                "radius_start": r_start,
                "radius_end": r_end,
                "z_start": z_lo,
                "z_end": z_hi,
                "depth": 0.25,
                "mode": "5axis_normal" if machine.kind == MachineKind.MILL_5AXIS else "c_axis_wrap",
            }
            op_name = f"{op_num:02d} Face#{face_id} Curved {stype.title()} Engrave"
        elif kind == OperationKind.MILL_3D_CONSTANT_SCALLOP:
            tool_id = _pick_tool(("ballmill", "endmill"))
            params = {
                "scallop_height_mm": 0.05,
                "pattern": "geodesic_offset",
                "sampling": 0.8,
                "z_safe": round(z_hi + 12.0, 3),
            }
            op_name = f"{op_num:02d} Face#{face_id} 3D Constant-Scallop"
        else:
            tool_id = _pick_tool(("ballmill", "endmill"))
            params = {"stepover": 4.0, "sampling": 1.0, "z_safe": round(z_hi + 12.0, 3)}
            op_name = f"{op_num:02d} Face#{face_id} {kind.value}"

        new_op = OperationSpec(
            id=op_id,
            name=op_name,
            kind=kind,
            tool_id=tool_id,
            params=params,
        )
        setup.operations.append(new_op)
        sess.toolpaths.clear()
        sess.simulations.clear()
        sess.gcodes.clear()
        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "face": face.model_dump(),
            "added_operation": new_op.model_dump(),
            "project": sess.project.model_dump(),
            "toolpath": tp_resp.model_dump(),
        }

    def add_operation_from_edge(
        self,
        project_id: str,
        setup_id: str,
        edge_id: int,
        action: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create a CAD-associative contour or engraving operation from a picked B-Rep edge."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if not sess.part_id or sess.part_id not in self._parts:
            raise ValueError("Project has no attached B-Rep CAD part for edge picking.")
        ps = self._parts[sess.part_id]
        edge = next((e for e in ps.loaded.edge_catalog if e.edge_id == edge_id), None)
        if edge is None:
            raise KeyError(f"B-Rep edge_id {edge_id} not found in part '{sess.part_id}'")

        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")

        def _pick_tool(preferred_cats: tuple[str, ...]) -> str:
            for cat in preferred_cats:
                for t in sess.project.tools:
                    if t.category.value == cat:
                        return t.id
            return sess.project.tools[0].id

        pts_xyz = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in edge.points]
        pts_xy = [[p[0], p[1]] for p in pts_xyz]
        if len(pts_xy) < 2:
            cx, cy = round(float(edge.center[0]), 3), round(float(edge.center[1]), 3)
            cz = round(float(edge.center[2]), 3)
            pts_xy = [[cx - 5.0, cy], [cx + 5.0, cy]]
            pts_xyz = [[cx - 5.0, cy, cz], [cx + 5.0, cy, cz]]
        z_vals = [float(p[2]) for p in edge.points] or [float(edge.center[2])]
        z_top = round(max(z_vals), 3)
        z_bot = round(min(z_vals), 3)
        op_num = len(setup.operations) + 1
        op_id = f"{setup.id}_edge{edge_id}_{op_num:02d}"
        kind_str = (action or "mill_2d_contour").lower().strip()
        if kind_str not in {
            OperationKind.MILL_2D_CONTOUR.value,
            OperationKind.MILL_CHAMFER.value,
            OperationKind.MILL_CURVED_ENGRAVE.value,
            OperationKind.LATHE_DRILL.value,
        }:
            kind_str = OperationKind.MILL_2D_CONTOUR.value
        kind = OperationKind(kind_str)

        if kind == OperationKind.MILL_CHAMFER:
            tool_id = _pick_tool(("engraver", "endmill", "ballmill"))
            params: dict[str, Any] = {
                "chamfer_size_mm": 0.6,
                "edge_points_xyz": pts_xyz,
                "z_top": z_top,
                "z_safe": round(z_top + 12.0, 3),
                "tool_tip_angle_deg": 90.0,
                "source_edge_id": edge_id,
                "bound_geometry_kind": "edge",
            }
            op_name = f"{op_num:02d} Edge#{edge_id} Chamfer C0.6"
        elif kind == OperationKind.LATHE_DRILL:
            tool_id = _pick_tool(("drill", "endmill"))
            diam = round(float(edge.diameter or 8.0), 3)
            params = {
                "diameter": diam,
                "x": round(float(edge.center[0]), 3),
                "y": round(float(edge.center[1]), 3),
                "r_plane": round(z_top + 3.0, 3),
                "z_start": round(z_top + 2.0, 3),
                "z_bottom": round(z_bot - max(6.0, diam), 3),
                "source_edge_id": edge_id,
                "bound_geometry_kind": "edge",
            }
            op_name = f"{op_num:02d} Edge#{edge_id} Drill D{diam:g}"
        elif kind == OperationKind.MILL_CURVED_ENGRAVE:
            tool_id = _pick_tool(("engraver", "ballmill", "endmill"))
            params = {
                "polylines": [pts_xy],
                "z_surface": z_top,
                "depth": 0.25,
                "z_safe": round(z_top + 10.0, 3),
                "source_edge_id": edge_id,
                "bound_geometry_kind": "edge",
            }
            op_name = f"{op_num:02d} Edge#{edge_id} Engrave"
        else:
            tool_id = _pick_tool(("endmill", "ballmill"))
            params = {
                "contour": pts_xy,
                "z_top": round(z_top + 1.0, 3),
                "z_bottom": round(z_bot, 3),
                "z_step": max(1.0, round(abs(z_top - z_bot), 3) or 2.0),
                "z_safe": round(z_top + 12.0, 3),
                "entry_mode": "tangent_arc",
                "lead_in_type": "tangent_arc",
                "lead_in_radius_mm": 2.5,
                "lead_out_type": "tangent_arc",
                "lead_out_radius_mm": 2.5,
                "source_edge_id": edge_id,
                "bound_geometry_kind": "edge",
            }
            op_name = f"{op_num:02d} Edge#{edge_id} Contour ({edge.curve_type})"

        new_op = OperationSpec(
            id=op_id,
            name=op_name,
            kind=kind,
            tool_id=tool_id,
            params=params,
            enabled=True,
        )
        setup.operations.append(new_op)
        sess.simulations.clear()
        sess.gcodes.clear()
        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "edge": edge.model_dump(),
            "added_operation": new_op.model_dump(),
            "project": sess.project.model_dump(),
            "toolpath": tp_resp.model_dump(),
        }

    def bind_geometry_to_operation(
        self,
        project_id: str,
        setup_id: str,
        op_id: str,
        *,
        face_id: Optional[int] = None,
        edge_id: Optional[int] = None,
        face_ids: Optional[list[int]] = None,
        edge_chain_ids: Optional[list[int]] = None,
    ) -> dict[str, Any]:
        """Restrict/bind an existing CAM operation to picked B-Rep face(s) or edge/chain and recalculate."""
        norm_face_ids = [int(f) for f in (face_ids or [])]
        if face_id is not None and int(face_id) not in norm_face_ids:
            norm_face_ids.insert(0, int(face_id))
        norm_edge_ids = [int(e) for e in (edge_chain_ids or [])]
        if edge_id is not None and int(edge_id) not in norm_edge_ids:
            norm_edge_ids.insert(0, int(edge_id))
        if not norm_face_ids and not norm_edge_ids:
            raise ValueError("Provide face_id/face_ids or edge_id/edge_chain_ids to bind geometry.")
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if not sess.part_id or sess.part_id not in self._parts:
            raise ValueError("Project has no attached B-Rep CAD part.")
        ps = self._parts[sess.part_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        op = next((o for o in setup.operations if o.id == op_id), None)
        if op is None:
            raise KeyError(f"Operation '{op_id}' not found in setup '{setup_id}'")

        machine = self._resolve_machine(sess.project.machine_key)
        is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
        updated_fields: list[str] = []

        if len(norm_face_ids) > 1:
            faces_sel = []
            for fid in norm_face_ids:
                f_obj = next((f for f in ps.loaded.face_catalog if f.face_id == fid), None)
                if f_obj is None:
                    raise KeyError(f"B-Rep face_id {fid} not found in part '{sess.part_id}'")
                faces_sel.append(f_obj)
            x_min = round(min(f.x_min for f in faces_sel), 3)
            x_max = round(max(f.x_max for f in faces_sel), 3)
            y_min = round(min(f.y_min for f in faces_sel), 3)
            y_max = round(max(f.y_max for f in faces_sel), 3)
            z_hi = round(max(f.z_max for f in faces_sel), 3)
            z_lo = round(min(f.z_min for f in faces_sel), 3)
            b2d = [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]
            op.params["source_face_id"] = norm_face_ids[0]
            op.params["selected_face_ids"] = norm_face_ids
            op.params["bound_geometry_kind"] = "faces"
            if op.kind in {
                OperationKind.MILL_2D_POCKET,
                OperationKind.MILL_HSM_ADAPTIVE,
                OperationKind.MILL_REST_MACHINING,
                OperationKind.MILL_PLUNGE_ROUGH,
            }:
                op.params["boundary"] = b2d
                op.params["z_top"] = round(z_hi + 0.5, 3) if abs(z_hi - z_lo) < 0.2 else z_hi
                op.params["z_bottom"] = z_lo
                op.params["z_safe"] = round(z_hi + 12.0, 3)
                updated_fields.extend(["selected_face_ids", "boundary", "z_top", "z_bottom"])
            elif op.kind == OperationKind.MILL_2D_CONTOUR:
                op.params["contour"] = b2d
                op.params["z_top"] = round(z_hi + 0.5, 3) if abs(z_hi - z_lo) < 0.2 else z_hi
                op.params["z_bottom"] = z_lo
                op.params["z_safe"] = round(z_hi + 12.0, 3)
                updated_fields.extend(["selected_face_ids", "contour", "z_top", "z_bottom"])
            else:
                op.params["x_min"] = x_min
                op.params["x_max"] = x_max
                op.params["y_min"] = y_min
                op.params["y_max"] = y_max
                op.params["z_top"] = z_hi
                op.params["z_bottom"] = z_lo
                updated_fields.extend(["selected_face_ids", "x_min", "x_max", "y_min", "y_max", "z_top", "z_bottom"])
            geom_meta = {"kind": "faces", "face_ids": norm_face_ids, "faces": [f.model_dump() for f in faces_sel]}
        elif len(norm_edge_ids) > 1:
            # Ordered polyline stitching across selected edge chain / loop
            chain_edges = []
            for eid in norm_edge_ids:
                e_obj = next((e for e in ps.loaded.edge_catalog if e.edge_id == eid), None)
                if e_obj is None:
                    raise KeyError(f"B-Rep edge_id {eid} not found in part '{sess.part_id}'")
                chain_edges.append(e_obj)
            pts_xyz: list[list[float]] = []
            for e_obj in chain_edges:
                e_pts = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in e_obj.points]
                if not e_pts:
                    continue
                if pts_xyz:
                    d_fwd = math.dist(pts_xyz[-1], e_pts[0])
                    d_rev = math.dist(pts_xyz[-1], e_pts[-1])
                    if d_rev < d_fwd:
                        e_pts.reverse()
                for pt in e_pts:
                    if not pts_xyz or math.dist(pts_xyz[-1], pt) > 0.02:
                        pts_xyz.append(pt)
            pts_xy = [[p[0], p[1]] for p in pts_xyz]
            z_vals = [p[2] for p in pts_xyz] or [0.0]
            z_hi, z_lo = round(max(z_vals), 3), round(min(z_vals), 3)
            op.params["source_edge_id"] = norm_edge_ids[0]
            op.params["selected_edge_chain_ids"] = norm_edge_ids
            op.params["bound_geometry_kind"] = "edge_chain"
            if op.kind == OperationKind.MILL_CHAMFER:
                op.params["edge_points_xyz"] = pts_xyz
                op.params["z_top"] = z_hi
                op.params["z_safe"] = round(z_hi + 12.0, 3)
                updated_fields.extend(["selected_edge_chain_ids", "edge_points_xyz", "z_top"])
            elif op.kind == OperationKind.MILL_2D_CONTOUR:
                op.params["contour"] = pts_xy
                op.params["z_top"] = round(z_hi + 1.0, 3)
                op.params["z_bottom"] = round(z_lo - 2.0, 3) if abs(z_hi - z_lo) < 0.2 else z_lo
                op.params["z_safe"] = round(z_hi + 12.0, 3)
                updated_fields.extend(["selected_edge_chain_ids", "contour", "z_top", "z_bottom"])
            elif op.kind in {OperationKind.MILL_2D_POCKET, OperationKind.MILL_HSM_ADAPTIVE, OperationKind.MILL_REST_MACHINING}:
                if len(pts_xy) >= 3:
                    op.params["boundary"] = pts_xy
                op.params["z_top"] = round(z_hi + 0.5, 3)
                op.params["z_bottom"] = round(z_lo - 2.0, 3) if abs(z_hi - z_lo) < 0.2 else z_lo
                updated_fields.extend(["selected_edge_chain_ids", "boundary", "z_top", "z_bottom"])
            else:
                op.params["contour"] = pts_xy
                op.params["edge_points_xyz"] = pts_xyz
                op.params["z_top"] = z_hi
                op.params["z_bottom"] = z_lo
                updated_fields.extend(["selected_edge_chain_ids", "contour", "edge_points_xyz"])
            geom_meta = {
                "kind": "edge_chain",
                "edge_ids": norm_edge_ids,
                "point_count": len(pts_xyz),
                "polyline_xyz": pts_xyz,
            }
        elif len(norm_face_ids) == 1:
            face_id = norm_face_ids[0]
            op.params["selected_face_ids"] = [face_id]
            face = next((f for f in ps.loaded.face_catalog if f.face_id == face_id), None)
            if face is None:
                raise KeyError(f"B-Rep face_id {face_id} not found in part '{sess.part_id}'")
            min_z, max_z = ps.loaded.bbox_min[2], ps.loaded.bbox_max[2]
            if is_mill:
                z_hi, z_lo = round(face.z_max, 3), round(face.z_min, 3)
            else:
                origin_is_max = abs(setup.wcs.origin_z - max_z) <= abs(setup.wcs.origin_z - min_z)
                za = round(face.z_max - max_z, 3) if origin_is_max else round(min_z - face.z_max, 3)
                zb = round(face.z_min - max_z, 3) if origin_is_max else round(min_z - face.z_min, 3)
                z_hi, z_lo = max(za, zb), min(za, zb)

            b2d = (
                [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in face.boundary_xy]
                if face.boundary_xy and len(face.boundary_xy) >= 3
                else [
                    [round(face.x_min, 3), round(face.y_min, 3)],
                    [round(face.x_max, 3), round(face.y_min, 3)],
                    [round(face.x_max, 3), round(face.y_max, 3)],
                    [round(face.x_min, 3), round(face.y_max, 3)],
                ]
            )
            op.params["source_face_id"] = face_id
            op.params["bound_geometry_kind"] = "face"

            if op.kind in {
                OperationKind.MILL_2D_POCKET,
                OperationKind.MILL_HSM_ADAPTIVE,
                OperationKind.MILL_REST_MACHINING,
                OperationKind.MILL_PLUNGE_ROUGH,
            }:
                op.params["boundary"] = b2d
                op.params["z_top"] = round(z_hi + 0.5, 3) if abs(z_hi - z_lo) < 0.2 else z_hi
                op.params["z_bottom"] = z_lo if abs(z_hi - z_lo) >= 0.2 else z_hi
                op.params["z_safe"] = round(max(z_hi, float(op.params.get("z_top", z_hi))) + 12.0, 3)
                updated_fields.extend(["boundary", "z_top", "z_bottom"])
            elif op.kind == OperationKind.MILL_2D_CONTOUR:
                op.params["contour"] = b2d
                op.params["z_top"] = round(z_hi + 0.5, 3) if abs(z_hi - z_lo) < 0.2 else z_hi
                op.params["z_bottom"] = z_lo
                op.params["z_safe"] = round(z_hi + 12.0, 3)
                updated_fields.extend(["contour", "z_top", "z_bottom"])
            elif op.kind == OperationKind.MILL_CHAMFER:
                pts_z = [[p[0], p[1], z_hi] for p in b2d]
                if len(pts_z) >= 3 and pts_z[0] != pts_z[-1]:
                    pts_z.append(pts_z[0])
                op.params["edge_points_xyz"] = pts_z
                op.params["z_top"] = z_hi
                op.params["z_safe"] = round(z_hi + 12.0, 3)
                updated_fields.extend(["edge_points_xyz", "z_top"])
            elif op.kind == OperationKind.MILL_3PLUS2_INDEXED:
                n_vec = list(face.axis_dir if (face.surface_type == "cylinder" and face.axis_dir) else face.normal)
                if n_vec[2] < -0.05:
                    n_vec = [-n_vec[0], -n_vec[1], -n_vec[2]]
                op.params["plane_normal"] = [round(v, 4) for v in n_vec]
                op.params["plane_origin"] = list(face.center)
                if face.surface_type == "cylinder" and face.is_internal:
                    op.params["feature_type"] = "drill"
                    op.params["hole_diameter"] = float(face.diameter or 8.0)
                    op.params["hole_depth"] = max(2.0, round(face.depth_mm or abs(z_hi - z_lo) or 8.0, 3))
                updated_fields.extend(["plane_normal", "plane_origin"])
            elif op.kind in {OperationKind.LATHE_DRILL, OperationKind.LATHE_TAP}:
                if face.diameter is not None:
                    op.params["diameter"] = float(face.diameter)
                if is_mill:
                    op.params["x"] = round(float(face.center[0]), 3)
                    op.params["y"] = round(float(face.center[1]), 3)
                    op.params["r_plane"] = round(z_hi + 3.0, 3)
                op.params["z_bottom"] = z_lo
                updated_fields.extend(["diameter", "z_bottom"])
            elif op.kind == OperationKind.LATHE_FACE:
                op.params["z_start"] = round(z_hi + 1.0, 3)
                op.params["z_target"] = z_hi
                updated_fields.extend(["z_start", "z_target"])
            elif op.kind in {OperationKind.LATHE_OD_ROUGH, OperationKind.LATHE_OD_FINISH}:
                rad = float(face.radius if face.radius is not None else setup.stock.diameter / 2.0)
                op.params["profile"] = [[round(rad, 3), z_hi], [round(rad, 3), z_lo]]
                op.params["z_min_limit"] = round(z_lo - 0.5, 3)
                updated_fields.extend(["profile", "z_min_limit"])
            elif op.kind == OperationKind.LATHE_OD_GROOVE:
                if face.diameter is not None:
                    op.params["bottom_diameter"] = float(face.diameter)
                op.params["z_start"] = z_hi
                op.params["z_end"] = z_lo
                op.params["width"] = max(2.0, round(abs(z_hi - z_lo), 3))
                updated_fields.extend(["z_start", "z_end", "width"])
            elif op.kind == OperationKind.LATHE_ID_BORE:
                if face.diameter is not None:
                    op.params["target_diameter"] = float(face.diameter)
                op.params["z_end"] = z_lo
                updated_fields.extend(["target_diameter", "z_end"])
            else:
                op.params["x_min"] = face.x_min
                op.params["x_max"] = face.x_max
                op.params["y_min"] = face.y_min
                op.params["y_max"] = face.y_max
                op.params["z_top"] = z_hi
                op.params["z_bottom"] = z_lo
                updated_fields.extend(["x_min", "x_max", "y_min", "y_max", "z_top", "z_bottom"])
            geom_meta = {"kind": "face", "face": face.model_dump()}
        else:
            edge_id = norm_edge_ids[0]
            op.params["selected_edge_chain_ids"] = [edge_id]
            edge = next((e for e in ps.loaded.edge_catalog if e.edge_id == edge_id), None)
            if edge is None:
                raise KeyError(f"B-Rep edge_id {edge_id} not found in part '{sess.part_id}'")
            pts_xyz = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in edge.points]
            pts_xy = [[p[0], p[1]] for p in pts_xyz]
            z_vals = [p[2] for p in pts_xyz] or [float(edge.center[2])]
            z_hi, z_lo = round(max(z_vals), 3), round(min(z_vals), 3)
            op.params["source_edge_id"] = edge_id
            op.params["bound_geometry_kind"] = "edge"

            if op.kind == OperationKind.MILL_CHAMFER:
                op.params["edge_points_xyz"] = pts_xyz
                op.params["z_top"] = z_hi
                op.params["z_safe"] = round(z_hi + 12.0, 3)
                updated_fields.extend(["edge_points_xyz", "z_top"])
            elif op.kind == OperationKind.MILL_2D_CONTOUR:
                op.params["contour"] = pts_xy
                op.params["z_top"] = round(z_hi + 1.0, 3)
                op.params["z_bottom"] = z_lo
                op.params["z_safe"] = round(z_hi + 12.0, 3)
                updated_fields.extend(["contour", "z_top", "z_bottom"])
            elif op.kind in {OperationKind.MILL_2D_POCKET, OperationKind.MILL_HSM_ADAPTIVE, OperationKind.MILL_REST_MACHINING}:
                if len(pts_xy) >= 3:
                    op.params["boundary"] = pts_xy
                op.params["z_top"] = round(z_hi + 0.5, 3)
                op.params["z_bottom"] = round(z_lo - 2.0, 3) if abs(z_hi - z_lo) < 0.2 else z_lo
                updated_fields.extend(["boundary", "z_top", "z_bottom"])
            elif op.kind == OperationKind.MILL_CURVED_ENGRAVE:
                op.params["polylines"] = [pts_xy]
                op.params["z_surface"] = z_hi
                updated_fields.extend(["polylines", "z_surface"])
            elif op.kind == OperationKind.LATHE_DRILL:
                if edge.diameter is not None:
                    op.params["diameter"] = float(edge.diameter)
                if is_mill:
                    op.params["x"] = round(float(edge.center[0]), 3)
                    op.params["y"] = round(float(edge.center[1]), 3)
                    op.params["r_plane"] = round(z_hi + 3.0, 3)
                updated_fields.extend(["x", "y", "diameter"])
            else:
                op.params["entry_x"] = round(float(edge.center[0]), 3)
                op.params["entry_y"] = round(float(edge.center[1]), 3)
                updated_fields.extend(["entry_x", "entry_y"])
            geom_meta = {"kind": "edge", "edge": edge.model_dump()}

        sess.toolpaths.clear()
        sess.simulations.clear()
        sess.gcodes.clear()
        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "operation_id": op_id,
            "updated_fields": updated_fields,
            "geometry": geom_meta,
            "operation": op.model_dump(),
            "project": sess.project.model_dump(),
            "toolpath": tp_resp.model_dump(),
        }

    def move_operation(
        self,
        project_id: str,
        setup_id: str,
        op_id: str,
        *,
        direction: Optional[str] = None,
        target_index: Optional[int] = None,
    ) -> dict[str, Any]:
        """Reorder an operation within a setup (up/down or explicit index) and refresh toolpaths."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        cur_idx = next((i for i, o in enumerate(setup.operations) if o.id == op_id), None)
        if cur_idx is None:
            raise KeyError(f"Operation '{op_id}' not found in setup '{setup_id}'")

        n = len(setup.operations)
        if target_index is not None:
            new_idx = max(0, min(n - 1, int(target_index)))
        elif direction == "up":
            new_idx = max(0, cur_idx - 1)
        elif direction == "down":
            new_idx = min(n - 1, cur_idx + 1)
        else:
            raise ValueError("Specify direction ('up' or 'down') or target_index.")

        moved = new_idx != cur_idx
        if moved:
            op_obj = setup.operations.pop(cur_idx)
            setup.operations.insert(new_idx, op_obj)
            sess.simulations.clear()
            sess.gcodes.clear()
        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "operation_id": op_id,
            "from_index": cur_idx,
            "to_index": new_idx,
            "moved": moved,
            "project": sess.project.model_dump(),
            "toolpath": tp_resp.model_dump(),
        }

    def add_operation(
        self,
        project_id: str,
        setup_id: str,
        kind: str,
        *,
        name: Optional[str] = None,
        tool_id: Optional[str] = None,
        after_op_id: Optional[str] = None,
        source_op_id: Optional[str] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Add a new CAM operation (including Rest Machining referencing a previous cutter) to a setup."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")

        op_kind = OperationKind(kind.strip().lower())
        extra_params = dict(params or {})

        def _pick_tool(preferred_cats: tuple[str, ...], max_diam: Optional[float] = None) -> str:
            for cat in preferred_cats:
                cands = [t for t in sess.project.tools if t.category.value == cat]
                if max_diam is not None:
                    smaller = [t for t in cands if t.diameter < max_diam - 0.1]
                    if smaller:
                        smaller.sort(key=lambda t: t.diameter, reverse=True)
                        return smaller[0].id
                elif cands:
                    return cands[0].id
            if max_diam is not None:
                # Auto-create a smaller rest-machining endmill so Rest Machining always works cleanly
                new_d = round(max(2.0, min(max_diam * 0.5, max_diam - 2.0)), 1)
                next_num = max((t.number for t in sess.project.tools), default=0) + 1
                new_tid = f"T{next_num:02d}_REST_D{str(new_d).replace('.', '_')}"
                from opencam.models.tools import ToolCategory

                new_tool = ToolSpec(
                    id=new_tid,
                    number=next_num,
                    offset=next_num,
                    name=f"Endmill D{new_d:g} (Rest)",
                    category=ToolCategory.ENDMILL,
                    diameter=new_d,
                    flutes=4,
                    flute_length=round(max(12.0, new_d * 3.0), 1),
                    overall_length=round(max(50.0, new_d * 8.0), 1),
                    live_tool=True,
                    default_vc=120.0,
                    default_feed=0.05,
                )
                sess.project.tools.append(new_tool)
                return new_tool.id
            return sess.project.tools[0].id

        insert_idx = len(setup.operations)
        if after_op_id:
            found_idx = next((i for i, o in enumerate(setup.operations) if o.id == after_op_id), None)
            if found_idx is not None:
                insert_idx = found_idx + 1

        op_num = len(setup.operations) + 1
        op_id = f"{setup.id}_{op_kind.value}_{uuid.uuid4().hex[:6]}"
        op_params: dict[str, Any] = {}
        resolved_tool_id = tool_id

        if op_kind == OperationKind.MILL_REST_MACHINING:
            # Find reference roughing operation (explicit source_op_id or nearest prior milling op)
            src_op: Optional[OperationSpec] = None
            if source_op_id:
                src_op = next((o for o in setup.operations if o.id == source_op_id), None)
            if src_op is None:
                search_slice = setup.operations[:insert_idx]
                for cand in reversed(search_slice):
                    if cand.enabled and cand.kind in {
                        OperationKind.MILL_2D_POCKET,
                        OperationKind.MILL_HSM_ADAPTIVE,
                        OperationKind.MILL_2D_CONTOUR,
                        OperationKind.MILL_PLUNGE_ROUGH,
                    }:
                        src_op = cand
                        break
            prev_diam = 16.0
            if src_op is not None:
                try:
                    prev_tool = sess.project.get_tool(src_op.tool_id)
                    prev_diam = float(prev_tool.diameter)
                except KeyError:
                    pass
            if resolved_tool_id is None:
                resolved_tool_id = _pick_tool(("endmill", "ballmill"), max_diam=prev_diam)
            cur_tool = sess.project.get_tool(resolved_tool_id)
            if prev_diam <= cur_tool.diameter + 0.1:
                prev_diam = round(cur_tool.diameter * 2.0, 2)

            src_p = src_op.params if src_op is not None else {}
            w2 = max(12.0, (setup.stock.width or 80.0) * 0.35)
            d2 = max(12.0, (setup.stock.depth or 60.0) * 0.35)
            default_bound = [[-w2, -d2], [w2, -d2], [w2, d2], [-w2, d2]]
            boundary = src_p.get("boundary") or src_p.get("contour") or default_bound
            z_top = float(src_p.get("z_top", setup.stock.height if setup.stock.kind.value == "box" else 0.0))
            z_bot = float(src_p.get("z_bottom", z_top - 6.0))
            op_params = {
                "boundary": boundary,
                "z_top": round(z_top, 3),
                "z_bottom": round(z_bot, 3),
                "z_step": round(min(max(1.0, cur_tool.diameter * 0.6), 2.5), 2),
                "z_safe": round(float(src_p.get("z_safe", z_top + 12.0)), 3),
                "prev_tool_diameter": round(prev_diam, 3),
                "stock_to_leave": 0.05,
                "overlap_mm": 0.6,
                "auto_prev_tool": True,
            }
            if src_op is not None:
                op_params["source_op_id"] = src_op.id
            default_name = f"{op_num:02d} Rest Machining (after D{prev_diam:g})"
        elif op_kind in {OperationKind.MILL_2D_POCKET, OperationKind.MILL_HSM_ADAPTIVE}:
            if resolved_tool_id is None:
                resolved_tool_id = _pick_tool(("endmill", "ballmill"))
            w2 = max(12.0, (setup.stock.width or 80.0) * 0.32)
            d2 = max(12.0, (setup.stock.depth or 60.0) * 0.32)
            z_top = float(setup.wcs.origin_z + setup.stock.height)
            op_params = {
                "boundary": [[-w2, -d2], [w2, -d2], [w2, d2], [-w2, d2]],
                "z_top": round(z_top, 3),
                "z_bottom": round(z_top - 5.0, 3),
                "z_step": 2.0,
                "z_safe": round(z_top + 12.0, 3),
                "stock_to_leave": 0.2,
            }
            default_name = f"{op_num:02d} {'HSM Adaptive' if op_kind == OperationKind.MILL_HSM_ADAPTIVE else '2.5D Pocket'}"
        elif op_kind == OperationKind.MILL_2D_CONTOUR:
            if resolved_tool_id is None:
                resolved_tool_id = _pick_tool(("endmill", "ballmill"))
            w2 = max(14.0, (setup.stock.width or 80.0) * 0.42)
            d2 = max(14.0, (setup.stock.depth or 60.0) * 0.42)
            z_top = float(setup.wcs.origin_z + setup.stock.height)
            op_params = {
                "contour": [[-w2, -d2], [w2, -d2], [w2, d2], [-w2, d2]],
                "side": "outside",
                "z_top": round(z_top, 3),
                "z_bottom": round(z_top - 5.0, 3),
                "z_step": 2.5,
                "z_safe": round(z_top + 12.0, 3),
            }
            default_name = f"{op_num:02d} 2.5D Contour"
        elif op_kind == OperationKind.MILL_CHAMFER:
            if resolved_tool_id is None:
                resolved_tool_id = _pick_tool(("engraver", "endmill", "ballmill"))
            w2 = max(14.0, (setup.stock.width or 80.0) * 0.4)
            d2 = max(14.0, (setup.stock.depth or 60.0) * 0.4)
            z_top = float(setup.wcs.origin_z + setup.stock.height)
            op_params = {
                "chamfer_size_mm": 0.8,
                "edge_points_xyz": [[-w2, -d2, z_top], [w2, -d2, z_top], [w2, d2, z_top], [-w2, d2, z_top], [-w2, -d2, z_top]],
                "z_top": round(z_top, 3),
                "z_safe": round(z_top + 12.0, 3),
                "tool_tip_angle_deg": 90.0,
            }
            default_name = f"{op_num:02d} Chamfer C0.8"
        elif op_kind == OperationKind.LATHE_FACE:
            if resolved_tool_id is None:
                resolved_tool_id = _pick_tool(("turning_rough", "turning_finish"))
            op_params = {
                "stock_radius": setup.stock.diameter / 2.0,
                "z_start": round(setup.stock.face_allowance, 3),
                "z_target": 0.0,
                "step_z": 1.0,
            }
            default_name = f"{op_num:02d} Facing"
        elif op_kind == OperationKind.LATHE_OD_FINISH:
            if resolved_tool_id is None:
                resolved_tool_id = _pick_tool(("turning_finish", "turning_rough"))
            r_fin = max(4.0, round(setup.stock.diameter / 2.0 - 1.0, 3))
            op_params = {
                "profile": [[r_fin, 0.0], [r_fin, -min(25.0, setup.wcs.part_z_length * 0.6)]],
                "z_min_limit": round(-min(25.0, setup.wcs.part_z_length * 0.6) - 0.5, 3),
                "no_plunge": True,
            }
            default_name = f"{op_num:02d} OD Finish Turning"
        elif op_kind == OperationKind.LATHE_DRILL:
            if resolved_tool_id is None:
                resolved_tool_id = _pick_tool(("drill", "endmill"))
            t_dr = sess.project.get_tool(resolved_tool_id)
            z_top = float(setup.wcs.origin_z + setup.stock.height) if setup.stock.kind.value == "box" else 2.0
            op_params = {
                "diameter": round(float(t_dr.diameter), 3),
                "x": 0.0,
                "y": 0.0,
                "r_plane": round(z_top + 3.0, 3) if setup.stock.kind.value == "box" else 2.0,
                "z_bottom": round(z_top - 10.0, 3) if setup.stock.kind.value == "box" else -15.0,
            }
            default_name = f"{op_num:02d} Drilling D{t_dr.diameter:g}"
        else:
            if resolved_tool_id is None:
                resolved_tool_id = _pick_tool(("endmill", "ballmill", "turning_finish"))
            default_name = f"{op_num:02d} {op_kind.value}"

        op_params.update(extra_params)
        new_op = OperationSpec(
            id=op_id,
            name=(name.strip() if name and name.strip() else default_name),
            kind=op_kind,
            tool_id=resolved_tool_id,
            params=op_params,
            enabled=True,
        )
        setup.operations.insert(insert_idx, new_op)
        sess.toolpaths.clear()
        sess.simulations.clear()
        sess.gcodes.clear()
        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "added_operation": new_op.model_dump(),
            "index": insert_idx,
            "project": sess.project.model_dump(),
            "toolpath": tp_resp.model_dump(),
        }

    def clone_operation(
        self,
        project_id: str,
        setup_id: str,
        op_id: str,
    ) -> dict[str, Any]:
        """Duplicate an existing operation right after the original and recalculate toolpaths."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        cur_idx = next((i for i, o in enumerate(setup.operations) if o.id == op_id), None)
        if cur_idx is None:
            raise KeyError(f"Operation '{op_id}' not found in setup '{setup_id}'")

        orig = setup.operations[cur_idx]
        cloned_id = f"{orig.id}_copy_{uuid.uuid4().hex[:4]}"
        cloned = orig.model_copy(
            deep=True,
            update={
                "id": cloned_id,
                "name": f"{orig.name} (copy)",
            },
        )
        insert_idx = cur_idx + 1
        setup.operations.insert(insert_idx, cloned)
        sess.toolpaths.clear()
        sess.simulations.clear()
        sess.gcodes.clear()
        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "source_operation_id": op_id,
            "cloned_operation": cloned.model_dump(),
            "index": insert_idx,
            "project": sess.project.model_dump(),
            "toolpath": tp_resp.model_dump(),
        }

    def set_operation_enabled(
        self,
        project_id: str,
        setup_id: str,
        op_id: str,
        enabled: bool,
    ) -> dict[str, Any]:
        """Suppress (enabled=False) or activate (enabled=True) an operation and recalculate toolpaths."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        op = next((o for o in setup.operations if o.id == op_id), None)
        if op is None:
            raise KeyError(f"Operation '{op_id}' not found in setup '{setup_id}'")
        op.enabled = bool(enabled)
        sess.toolpaths.clear()
        sess.simulations.clear()
        sess.gcodes.clear()
        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "operation_id": op_id,
            "enabled": op.enabled,
            "operation": op.model_dump(),
            "project": sess.project.model_dump(),
            "toolpath": tp_resp.model_dump(),
        }

    def delete_operation(
        self,
        project_id: str,
        setup_id: str,
        op_id: str,
    ) -> dict[str, Any]:
        """Remove an operation from a setup (keeping at least 1 operation) and recalculate toolpaths."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        cur_idx = next((i for i, o in enumerate(setup.operations) if o.id == op_id), None)
        if cur_idx is None:
            raise KeyError(f"Operation '{op_id}' not found in setup '{setup_id}'")
        if len(setup.operations) <= 1:
            raise ValueError("Cannot delete the last remaining operation in a setup; suppress it instead.")
        removed = setup.operations.pop(cur_idx)
        sess.toolpaths.clear()
        sess.simulations.clear()
        sess.gcodes.clear()
        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "deleted_operation_id": removed.id,
            "project": sess.project.model_dump(),
            "toolpath": tp_resp.model_dump(),
        }

    def plan_operations(
        self,
        part_id: str,
        machine_key: str = "haas_sl30",
        postprocessor: Optional[str] = None,
        hex_bar_stock: bool = False,
        engraving_text: str = "OC-2026",
        use_g71: bool = False,
        use_g76: bool = False,
        use_tnrc: bool = False,
        program_base: int = 2021,
        optimize_feedrates: bool = False,
        feed_optimization: Optional[FeedOptimizerConfig] = None,
    ) -> PlanOperationsResponse:
        if part_id not in self._parts:
            raise KeyError(f"Unknown part_id '{part_id}'. Call cam_import_step first.")
        ps = self._parts[part_id]
        if machine_key == "auto":
            from opencam.cam.auto_process import auto_select_machine

            machine_key = auto_select_machine(ps.analysis)
        mach = self._resolve_machine(machine_key)
        proj = build_auto_project(
            ps.analysis,
            part_file=str(ps.loaded.path),
            machine_key=machine_key,
            postprocessor=postprocessor,
            hex_bar_stock=hex_bar_stock,
            engraving_text=engraving_text,
            use_g71=use_g71,
            use_g76=use_g76,
            use_tnrc=use_tnrc,
            program_base=program_base,
            machine_profile=mach,
        )
        if ps.loaded.shape is not None:
            _filter_occluded_3plus2_holes(proj, ps.loaded.shape)
        _filter_unsafe_3plus2_operations(proj, ps.loaded, mach)
        # Filter auto-planned OD threading operations when the 3D part mesh has radial protrusions
        # exceeding the nominal thread major radius inside the thread Z-span (e.g. flats/keys/bosses).
        if getattr(mach, "diameter_programming", False) and ps.loaded.mesh is not None:
            try:
                from opencam.simulation.engine import _transform_part_verts_for_setup

                raw_v_flat = np.asarray(ps.loaded.mesh.vertices, dtype=np.float32).ravel().tolist()
                for st_chk in proj.setups:
                    has_th = any(o.kind == OperationKind.LATHE_OD_THREAD for o in st_chk.operations)
                    if not has_th:
                        continue
                    tv = _transform_part_verts_for_setup(raw_v_flat, st_chk, is_mill=False)
                    va = np.asarray(tv, dtype=np.float64).reshape(-1, 3)
                    vr = np.hypot(va[:, 0], va[:, 1])
                    vz = va[:, 2]
                    kept_ops = []
                    for op_chk in st_chk.operations:
                        if op_chk.kind == OperationKind.LATHE_OD_THREAD:
                            maj_r = float(op_chk.params.get("major_diameter", 0.0)) * 0.5
                            ze = float(op_chk.params.get("z_end", -10.0))
                            zs = min(0.0, float(op_chk.params.get("z_start", 0.0)))
                            if maj_r > 0.5 and ze < zs - 0.2:
                                mask_z = (vz >= ze + 0.25) & (vz <= zs - 0.25)
                                if np.any(mask_z) and float(np.max(vr[mask_z])) > maj_r + 0.35:
                                    continue
                        kept_ops.append(op_chk)
                    st_chk.operations = kept_ops
            except Exception:
                pass
        if feed_optimization is not None:
            proj.feed_optimization = feed_optimization
        elif optimize_feedrates:
            proj.feed_optimization = FeedOptimizerConfig(enabled=True)
        proj_id = f"proj_{uuid.uuid4().hex[:10]}"
        self._projects[proj_id] = _ProjectSession(project_id=proj_id, project=proj, part_id=part_id)
        return PlanOperationsResponse(project_id=proj_id, part_id=part_id, project=proj)

    def update_feed_optimization(
        self,
        project_id: str,
        config: FeedOptimizerConfig,
    ) -> PlanOperationsResponse:
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        sess.project.feed_optimization = config
        sess.toolpaths.clear()
        sess.simulations.clear()
        sess.gcodes.clear()
        return PlanOperationsResponse(project_id=project_id, part_id=sess.part_id, project=sess.project)

    def register_project(self, project: ProjectSpec) -> PlanOperationsResponse:
        for setup in project.setups:
            if setup.fixture_assembly is not None:
                self._sync_fixture_boxes_from_assembly(setup, setup.fixture_assembly)
        proj_id = f"proj_{uuid.uuid4().hex[:10]}"
        self._projects[proj_id] = _ProjectSession(project_id=proj_id, project=project)
        return PlanOperationsResponse(project_id=proj_id, project=project)

    def update_project(self, project_id: str, project: ProjectSpec) -> PlanOperationsResponse:
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        for setup in project.setups:
            if setup.fixture_assembly is not None:
                self._sync_fixture_boxes_from_assembly(setup, setup.fixture_assembly)
        sess = self._projects[project_id]
        sess.project = project
        sess.toolpaths.clear()
        sess.simulations.clear()
        sess.gcodes.clear()
        return PlanOperationsResponse(project_id=project_id, part_id=sess.part_id, project=project)

    def get_project(self, project_id: str) -> ProjectSpec:
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        return self._projects[project_id].project

    def generate_toolpath(
        self,
        project_id: str,
        setup_id: Optional[str] = None,
    ) -> GenerateToolpathResponse:
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        mesh = self._parts[sess.part_id].loaded.mesh if (sess.part_id and sess.part_id in self._parts) else None
        mach = self._resolve_machine(sess.project.machine_key)

        tps = calculate_project(sess.project, mesh=mesh, machine_profile=mach)
        from opencam.cam.shopfloor_edit import (
            ToolpathTrimSpec,
            apply_shopfloor_overrides_to_project,
            trim_toolpath_segments,
        )

        override_summary = apply_shopfloor_overrides_to_project(sess.project, tps)
        if override_summary.get("entry_points_applied") or override_summary.get("keep_out_reports"):
            sess.project.metadata["shopfloor_overrides_last"] = override_summary

        # Re-apply persisted manual toolpath trim edits stored in operation params
        for setup in sess.project.setups:
            stp_cur = tps.get(setup.id)
            if stp_cur is None:
                continue
            min_safe_z = self._compute_setup_min_safe_z(sess, setup)
            fallback_z = max(35.0, float(setup.stock.height) + 15.0, min_safe_z + 10.0)
            for op_spec in setup.operations:
                saved_trims = op_spec.params.get("trim_specs")
                if not saved_trims or not isinstance(saved_trims, list):
                    continue
                op_idx = next((i for i, o in enumerate(stp_cur.operations) if o.operation_id == op_spec.id), None)
                if op_idx is None:
                    continue
                cur_op_tp = stp_cur.operations[op_idx]
                for raw_ts in saved_trims:
                    ts = ToolpathTrimSpec.model_validate(raw_ts)
                    cur_op_tp, _ = trim_toolpath_segments(
                        cur_op_tp,
                        ts,
                        fallback_safe_z=fallback_z,
                        min_safe_z=min_safe_z,
                    )
                stp_cur.operations[op_idx] = cur_op_tp

        sess.toolpaths = tps
        # Invalidate all derived simulation, fixture collision, and G-code caches on toolpath regeneration
        self._invalidate_setup_verification_cache(sess, None)

        summaries: list[SetupToolpathSummary] = []
        for sid, stp in tps.items():
            if setup_id and sid != setup_id:
                continue
            summaries.append(
                SetupToolpathSummary(
                    setup_id=sid,
                    setup_name=stp.setup_name,
                    program_number=stp.program_number,
                    operation_count=len(stp.operations),
                    total_cutting_length_mm=stp.total_cutting_length_mm,
                    total_time_sec=stp.total_time_sec,
                    operations=[
                        {
                            "id": op.operation_id,
                            "name": op.operation_name,
                            "kind": op.operation_kind,
                            "tool_number": op.tool_number,
                            "live_tool": op.live_tool,
                            "is_polar": op.is_polar,
                            "cutting_length_mm": op.cutting_length_mm,
                            "estimated_time_sec": op.estimated_time_sec,
                            "block_count": len(op.blocks),
                        }
                        for op in stp.operations
                    ],
                    feed_optimization=stp.feed_optimization.model_dump() if stp.feed_optimization else None,
                )
            )
        return GenerateToolpathResponse(project_id=project_id, setups=summaries)

    def simulate(
        self,
        project_id: str,
        setup_id: Optional[str] = None,
        render_png_dir: Optional[str | Path] = None,
        include_mesh: bool = True,
    ) -> SimulateResponse:
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if not sess.toolpaths:
            self.generate_toolpath(project_id)

        machine = self._resolve_machine(sess.project.machine_key)
        user_holders = self.libraries.list_holders()
        part_mesh_tuple: Optional[tuple[list[float], list[int]]] = None
        if sess.part_id and sess.part_id in self._parts:
            mp = self.get_part_mesh_payload(sess.part_id)
            if mp["vertices"] and mp["indices"]:
                part_mesh_tuple = (mp["vertices"], mp["indices"])

        summaries: list[SimulateSetupSummary] = []
        all_free = True
        prev_ipw: Optional[Any] = None
        prev_flipped: Optional[bool] = None

        for setup in sess.project.setups:
            if setup_id and setup.id != setup_id:
                if setup.id in sess.simulations:
                    prev_ipw = sess.simulations[setup.id].carried_ipw
                    prev_flipped = setup.wcs.flipped
                continue
            if getattr(setup, "fixture_assembly", None) is not None:
                self._sync_fixture_boxes_from_assembly(setup, setup.fixture_assembly)
            stp = sess.toolpaths[setup.id]
            use_prev = (
                prev_ipw
                if (
                    prev_ipw is not None
                    and machine.kind not in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
                    and prev_flipped != setup.wcs.flipped
                )
                else None
            )
            sim = simulate_setup(
                setup,
                stp,
                sess.project,
                machine,
                include_mesh=include_mesh,
                part_mesh=part_mesh_tuple,
                initial_ipw=use_prev,
                holders=user_holders,
            )
            setup_digest = self._compute_setup_verification_digest(sess, setup, stp)
            sim.verification_digest = setup_digest
            sess.simulations[setup.id] = sim
            sess.simulation_digests[setup.id] = setup_digest
            prev_ipw = sim.carried_ipw
            prev_flipped = setup.wcs.flipped
            if not sim.collision_free:
                all_free = False

            snap_str: Optional[str] = None
            if render_png_dir is not None:
                p_out = Path(render_png_dir) / f"{project_id}_{setup.id}.png"
                render_simulation_snapshot(sim, p_out)
                snap_str = str(p_out)

            summaries.append(
                SimulateSetupSummary(
                    setup_id=setup.id,
                    engine=sim.engine,
                    is_5axis=sim.is_5axis,
                    is_volumetric_ipw=sim.is_volumetric_ipw,
                    initial_volume_mm3=sim.initial_volume_mm3,
                    removed_volume_mm3=sim.removed_volume_mm3,
                    final_volume_mm3=sim.final_volume_mm3,
                    removal_percent=sim.removal_percent,
                    volume_removed_pct=sim.volume_removed_pct,
                    collision_free=sim.collision_free,
                    collision_count=len(sim.collisions),
                    collisions=[c.model_dump() for c in sim.collisions],
                    frame_count=len(sim.frames),
                    in_tolerance_percent=sim.deviation_map.in_tolerance_percent if sim.deviation_map else None,
                    in_tolerance_pct=sim.in_tolerance_pct,
                    max_gouge_mm=sim.deviation_map.max_gouge_mm if sim.deviation_map else None,
                    max_rest_mm=sim.max_rest_mm,
                    snapshot_path=snap_str,
                )
            )
        return SimulateResponse(project_id=project_id, all_collision_free=all_free, setups=summaries)

    def get_simulation_payload(self, project_id: str, setup_id: str) -> SimulationResult:
        sess = self._projects[project_id]
        if setup_id not in sess.simulations:
            # Simulate all setups in order so Setup 2 receives real IPW carry-over from Setup 1.
            self.simulate(project_id, include_mesh=True)
        sim = sess.simulations[setup_id]
        sim_copy = copy.deepcopy(sim.model_copy(update={"carried_ipw": None}))
        # Bind each simulation frame to its 1-based G-code line for synchronous G-code <-> 3D playback
        post_key = sess.project.postprocessor
        cache_key = f"{setup_id}:{post_key}"
        if cache_key not in sess.gcodes:
            self.postprocess(project_id, setup_id=setup_id, postprocessor=post_key)
        if cache_key in sess.gcodes:
            try:
                _, verify_dialect = self._resolve_postprocessor(post_key)
            except KeyError:
                verify_dialect = post_key
            bind_frames_to_gcode_lines(sim_copy.frames, sess.gcodes[cache_key], dialect=verify_dialect)
        return sim_copy

    def get_deviation_map(
        self,
        project_id: str,
        setup_id: str,
        tolerance_mm: float = 0.08,
    ) -> dict[str, Any]:
        """Compute or return the Gouge/In-Tolerance/Rest deviation color map for a setup at custom tolerance."""
        if tolerance_mm <= 0:
            raise ValueError("tolerance_mm must be > 0")
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if not sess.toolpaths:
            self.generate_toolpath(project_id)
        setup_idx = next((i for i, s in enumerate(sess.project.setups) if s.id == setup_id), -1)
        if setup_idx < 0:
            raise KeyError(f"Setup '{setup_id}' not found")
        setup = sess.project.setups[setup_idx]
        machine = self._resolve_machine(sess.project.machine_key)
        part_mesh_tuple: Optional[tuple[list[float], list[int]]] = None
        if sess.part_id and sess.part_id in self._parts:
            mp = self.get_part_mesh_payload(sess.part_id)
            if mp["vertices"] and mp["indices"]:
                part_mesh_tuple = (mp["vertices"], mp["indices"])
        initial_ipw: Optional[Any] = None
        if setup_idx > 0 and machine.kind not in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}:
            prev_setup = sess.project.setups[setup_idx - 1]
            if prev_setup.id not in sess.simulations:
                self.simulate(project_id, include_mesh=True)
            prev_sim = sess.simulations.get(prev_setup.id)
            if prev_sim is not None and prev_setup.wcs.flipped != setup.wcs.flipped:
                initial_ipw = prev_sim.carried_ipw
        sim = simulate_setup(
            setup,
            sess.toolpaths[setup.id],
            sess.project,
            machine,
            include_mesh=True,
            part_mesh=part_mesh_tuple,
            deviation_tolerance_mm=tolerance_mm,
            initial_ipw=initial_ipw,
            holders=self.libraries.list_holders(),
        )
        setup_digest = self._compute_setup_verification_digest(sess, setup, sess.toolpaths[setup.id])
        sim.verification_digest = setup_digest
        sess.simulations[setup.id] = sim
        sess.simulation_digests[setup.id] = setup_digest
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "deviation_map": sim.deviation_map.model_dump() if sim.deviation_map else None,
        }

    def get_simulation_step_mesh(
        self,
        project_id: str,
        setup_id: str,
        frame_idx: int,
        *,
        include_geometry: bool = True,
    ) -> dict[str, Any]:
        """Compute progressive material-removal 3D mesh at an exact animation frame (Rust Dexel/Voxel)."""
        sim = self.get_simulation_payload(project_id, setup_id)
        proj = self.get_project(project_id)
        setup = next((s for s in proj.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found")
        from opencam.simulation.engine import HAS_RUST_SIM, _rust_sim

        frames = sim.frames
        if not frames or not HAS_RUST_SIM:
            return {
                "frame_idx": 0,
                "mode": "fallback",
                "vertices": sim.mesh_vertices if include_geometry else [],
                "indices": sim.mesh_indices if include_geometry else [],
                "vertex_count": len(sim.mesh_vertices) // 3,
                "triangle_count": len(sim.mesh_indices) // 3,
                "removed_percent": sim.removal_percent,
            }
        clamped = max(0, min(len(frames) - 1, int(frame_idx)))
        if sim.is_volumetric_ipw and hasattr(_rust_sim, "VoxelIpwStock"):
            asm = sim.kinematic_assembly or {}
            flute_len = float(asm.get("flute_length_mm") or 28.0)
            if sim.is_mill_3axis:
                w, d, h = setup.stock.width / 2.0, setup.stock.depth / 2.0, setup.stock.height
                zb = setup.wcs.origin_z
                if setup.stock.kind == StockKind.CYLINDER:
                    z_hi = zb + max(setup.stock.length, h)
                    stock = _rust_sim.VoxelIpwStock.new_cylinder(
                        zb, z_hi, max(1.0, setup.stock.diameter / 2.0), 42, 42, 30
                    )
                elif setup.stock.kind == StockKind.HEX_BAR:
                    z_hi = zb + max(setup.stock.length, h)
                    stock = _rust_sim.VoxelIpwStock.new_hex_bar(
                        zb, z_hi, max(1.0, setup.stock.diameter / 2.0), 42, 42, 30, setup.stock.hex_phase_deg
                    )
                else:
                    stock = _rust_sim.VoxelIpwStock.new_box(-w, w, -d, d, zb, zb + h, 42, 42, 30)
            else:
                if setup.stock.kind == StockKind.HEX_BAR:
                    stock = _rust_sim.VoxelIpwStock.new_hex_bar(
                        -setup.wcs.part_z_length,
                        setup.stock.face_allowance,
                        max(1.0, setup.stock.diameter / 2.0),
                        42,
                        42,
                        34,
                        setup.stock.hex_phase_deg,
                    )
                else:
                    stock = _rust_sim.VoxelIpwStock.new_cylinder(
                        -setup.wcs.part_z_length,
                        setup.stock.face_allowance,
                        max(1.0, setup.stock.diameter / 2.0),
                        42,
                        42,
                        34,
                    )
            for i in range(clamped + 1):
                f = frames[i]
                prev = frames[i - 1] if (i > 0 and frames[i - 1].op_id == f.op_id) else f
                if f.motion == "rapid":
                    continue
                if sim.is_mill_3axis:
                    stock.apply_5axis_sweep(
                        (prev.x, prev.y, prev.z),
                        (prev.ax, prev.ay, prev.az),
                        (f.x, f.y, f.z),
                        (f.ax, f.ay, f.az),
                        max(f.tool_radius, 0.2),
                        flute_len,
                        f.is_ball,
                        False,
                        f.op_id,
                        i,
                    )
                elif f.motion == "drill":
                    stock.apply_drill(max(setup.stock.face_allowance, 2.0), f.z, f.tool_radius, f.tip_angle_deg)
                elif f.is_polar:
                    stock.apply_polar_mill_segment(
                        prev.x, prev.c, prev.z, f.x, f.c, f.z, f.tool_radius, False, setup.wcs.chuck_z_limit, f.op_id, i
                    )
                else:
                    stock.apply_turning_segment(
                        prev.x, prev.z, f.x, f.z, f.nose_radius, False, f.is_internal, setup.wcs.chuck_z_limit, f.op_id, i
                    )
            verts, idxs = stock.to_mesh()
            pct = round(100.0 * max(0.0, stock.removed_volume_mm3()) / max(stock.initial_volume_mm3(), 1.0), 2)
            mode_lbl = "voxel"
        elif sim.is_mill_3axis:
            w, d, h = setup.stock.width / 2.0, setup.stock.depth / 2.0, setup.stock.height
            zb = setup.wcs.origin_z
            stock = _rust_sim.MillDexelStock(-w, w, -d, d, zb, zb + h, 80, 64)
            for i in range(clamped + 1):
                f = frames[i]
                prev = frames[i - 1] if (i > 0 and frames[i - 1].op_id == f.op_id) else f
                stock.apply_mill_segment(
                    prev.x, prev.y, prev.z, f.x, f.y, f.z, f.tool_radius, f.is_ball, f.motion == "rapid", f.op_id, i
                )
            verts, idxs = stock.to_mesh()
            pct = round(100.0 * stock.removed_volume_mm3() / max(stock.initial_volume_mm3(), 1.0), 2)
            mode_lbl = "mill"
        else:
            stock = _rust_sim.LatheDexelStock(
                -setup.wcs.part_z_length,
                setup.stock.face_allowance,
                setup.stock.diameter / 2.0,
                setup.stock.inner_diameter / 2.0,
                setup.stock.kind == StockKind.HEX_BAR,
                160,
                48,
            )
            for i in range(clamped + 1):
                f = frames[i]
                prev = frames[i - 1] if (i > 0 and frames[i - 1].op_id == f.op_id) else f
                if f.motion == "drill":
                    stock.apply_drill(max(setup.stock.face_allowance, 2.0), f.z, f.tool_radius, f.tip_angle_deg)
                elif f.is_polar:
                    stock.apply_polar_mill_segment(
                        prev.x, prev.c, prev.z, f.x, f.c, f.z, f.tool_radius, f.motion == "rapid", setup.wcs.chuck_z_limit, f.op_id, i
                    )
                else:
                    stock.apply_turning_segment(
                        prev.x, prev.z, f.x, f.z, f.nose_radius, f.motion == "rapid", f.is_internal, setup.wcs.chuck_z_limit, f.op_id, i
                    )
            verts, idxs = stock.to_mesh()
            init_v = max(stock.initial_volume_mm3(), 1.0)
            pct = round(100.0 * max(0.0, init_v - stock.current_volume_mm3()) / init_v, 2)
            mode_lbl = "lathe"
        return {
            "frame_idx": clamped,
            "mode": mode_lbl,
            "vertices": verts if include_geometry else [],
            "indices": idxs if include_geometry else [],
            "vertex_count": len(verts) // 3,
            "triangle_count": len(idxs) // 3,
            "removed_percent": pct,
        }

    @staticmethod
    def _shift_toolpath_for_wcs_datum(
        stp: SetupToolpath,
        setup: Any,
        machine: MachineProfile,
    ) -> SetupToolpath:
        """Translate CLData coordinates into shifted WCS G54..G59 datum origin without mutating cached simulation."""
        dx_raw = float(getattr(setup.wcs, "datum_x", 0.0) or 0.0)
        dy_raw = float(getattr(setup.wcs, "datum_y", 0.0) or 0.0)
        dz = float(getattr(setup.wcs, "datum_z", 0.0) or 0.0)
        if abs(dx_raw) < 1e-6 and abs(dy_raw) < 1e-6 and abs(dz) < 1e-6:
            return stp
        is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
        dx = dx_raw if is_mill else 0.0
        dy = dy_raw if is_mill else 0.0

        shifted = stp.model_copy(deep=True)
        for op in shifted.operations:
            for blk in op.blocks:
                if blk.x is not None and (is_mill or blk.is_polar_coords):
                    blk.x = round(blk.x - dx, 4)
                if blk.y is not None and is_mill:
                    blk.y = round(blk.y - dy, 4)
                if blk.z is not None:
                    blk.z = round(blk.z - dz, 4)
                if blk.drill_cycle is not None:
                    blk.drill_cycle.z_bottom = round(blk.drill_cycle.z_bottom - dz, 4)
                    blk.drill_cycle.r_plane = round(blk.drill_cycle.r_plane - dz, 4)
                if blk.tap_cycle is not None:
                    blk.tap_cycle.z_bottom = round(blk.tap_cycle.z_bottom - dz, 4)
                    blk.tap_cycle.r_plane = round(blk.tap_cycle.r_plane - dz, 4)
                if blk.thread_cycle is not None:
                    blk.thread_cycle.z_start = round(blk.thread_cycle.z_start - dz, 4)
                    blk.thread_cycle.z_end = round(blk.thread_cycle.z_end - dz, 4)
                if blk.rough_cycle is not None and blk.rough_cycle.profile_points:
                    blk.rough_cycle.profile_points = [
                        (r, round(z - dz, 4)) for (r, z) in blk.rough_cycle.profile_points
                    ]
        if shifted.operations:
            from opencam.models.cldata import MotionType, ToolpathBlock

            shifted.operations[0].blocks.insert(
                0,
                ToolpathBlock(
                    motion=MotionType.COMMENT,
                    comment=f"WCS {setup.wcs.code} DATUM SHIFT X{dx:.3f} Y{dy:.3f} Z{dz:.3f}",
                ),
            )
        return shifted

    @staticmethod
    def _coerce_bool(val: Any, default: bool, key: str = "flag", *, strict: bool = False) -> bool:
        if val is None:
            return default
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in {"false", "0", "no", "off", "f", "n", ""}:
                return False
            if not strict and low in {"true", "1", "yes", "on", "t"}:
                return True
            raise ValueError(f"Parameter '{key}' must be a boolean, got {val!r}")
        raise ValueError(f"Parameter '{key}' must be a boolean, got {type(val).__name__}")

    @staticmethod
    def _extract_gcode_geometry_signature(gcode: str, dialect: str = "haas") -> list[tuple[tuple[str, float], ...]]:
        """Extract canonical motion/coordinate/offset token stream from emitted NC text (immune to spaceless/spaced ISO)."""
        # Spaceless & spaced ISO word tokenizer (e.g. G90G0Z2., G 0 Z 2., Z.5, G52Z-0.5)
        iso_word_re = re.compile(r"([A-Za-z])\s*=?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
        macro_or_frame_re = re.compile(
            r"(?:#\s*(?:\d+|\[)|\$P_|\b(?:TRANS|ATRANS|ROT|AROT|SCALE|ASCALE|MIRROR|AMIRROR)\b)",
            re.IGNORECASE,
        )
        tracked_g = {
            0, 1, 2, 3, 10, 17, 18, 19, 20, 21, 28, 30, 32, 33,
            41, 42, 43, 52, 54, 55, 56, 57, 58, 59, 65, 68, 69,
            70, 71, 72, 73, 74, 76, 77, 78, 80, 81, 82, 83, 84, 85,
            90, 91, 92, 93, 94, 95,
        }
        safe_modal_init_g = {17, 18, 19, 21, 40, 49, 54, 64, 80, 90, 94}
        geom_letters = set("XYZABCUVWRIJK")
        state_letters = set("THD")
        tracked_m = {3, 4, 5, 6, 13, 14, 23, 24, 33, 34, 133, 134, 203, 204}
        dial = (dialect or "haas").strip().lower()
        sig: list[tuple[tuple[str, float], ...]] = []
        for raw in gcode.splitlines():
            s = raw.strip()
            if not s or s.startswith("%") or s.startswith(";"):
                continue
            code = re.sub(r"\([^)]*\)", " ", s)
            code = re.sub(r'"[^"]*"', '""', code).split(";", 1)[0].strip()
            if not code:
                continue
            # Strip leading block number N... or Heidenhain numeric prefix
            code_n = re.sub(r"^(?:N\d+|\d+)\s+", "", code).strip()
            if not code_n or code_n.startswith(("O", "BEGIN ", "END ", "TOOL ", "BLK ")):
                continue
            if dial == "heidenhain":
                toks: list[tuple[str, float]] = []
                if re.search(r"\bCYCL\s+DEF\b", code_n, re.IGNORECASE):
                    m_cd = re.search(r"\bCYCL\s+DEF\s+(\d+(?:\.\d+)?)", code_n, re.IGNORECASE)
                    if m_cd:
                        toks.append(("CYCL_DEF", round(float(m_cd.group(1)), 3)))
                for m in re.finditer(r"([XYZABCQ]|CC|CR|DR)\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", code_n, re.IGNORECASE):
                    toks.append((m.group(1).upper(), round(float(m.group(2)), 3)))
                if toks:
                    sig.append(tuple(toks))
                continue

            raw_words = [(m.group(1).upper(), float(m.group(2))) for m in iso_word_re.finditer(code_n)]
            g_ints_line = [int(round(v)) for let, v in raw_words if let == "G" and abs(v - round(v)) < 1e-3]
            has_supa = bool(re.search(r"\bSUPA\b", code_n, re.IGNORECASE))
            if 53 in g_ints_line or has_supa:
                # Skip only pure safe machine-zero retracts (zero axes, no other motions/offsets)
                if all(g in {0, 53, 90} for g in g_ints_line) and all(
                    (let not in geom_letters) or (let in {"X", "Y", "Z"} and abs(v) <= 1e-6)
                    for let, v in raw_words
                ) and not macro_or_frame_re.search(code_n):
                    continue
            if 28 in g_ints_line or 30 in g_ints_line:
                # Skip only incremental G91 G28/G30 with zero intermediate coordinates; G90 G28 Z2. MUST stay in signature!
                if (91 in g_ints_line and 90 not in g_ints_line) and all(g in {0, 28, 30, 91} for g in g_ints_line) and all(
                    (let not in geom_letters) or (let in {"X", "Y", "Z"} and abs(v) <= 1e-6)
                    for let, v in raw_words
                ) and not macro_or_frame_re.search(code_n):
                    continue

            toks_iso: list[tuple[str, float]] = []
            if macro_or_frame_re.search(code_n):
                toks_iso.append(("MACRO_OR_FRAME", 1.0))
            for let, raw_v in raw_words:
                val = round(raw_v, 3)
                if let == "G":
                    if abs(raw_v - round(raw_v)) >= 1e-3:
                        toks_iso.append(("G", val))
                    else:
                        gi = int(round(raw_v))
                        if gi in tracked_g:
                            toks_iso.append(("G", float(gi)))
                elif let == "M":
                    if abs(raw_v - round(raw_v)) < 1e-3:
                        mi = int(round(raw_v))
                        if mi in tracked_m:
                            toks_iso.append(("M", float(mi)))
                elif let in geom_letters or let in state_letters:
                    toks_iso.append((let, val))
            if toks_iso:
                # Ignore pure safe modal initialization lines (e.g. G17 G21 G40 G49 G80 G90 G94 from custom headers)
                # that contain no coordinates, motion commands, cycles, G20, G91, G52, G92, G55..G59, or Macro B.
                if all(let == "G" and int(round(val)) in safe_modal_init_g for let, val in toks_iso):
                    continue
                sig.append(tuple(toks_iso))
        return sig

    def _audit_final_emitted_gcode_geometry(
        self,
        sess: _ProjectSession,
        setup: Any,
        stp: SetupToolpath,
        machine: Any,
        emitted_gcode: str,
        verify_dialect: str,
        cfg: Optional[PostProcessorConfig],
    ) -> tuple[list[str], list[str], list[str]]:
        """NEW-P0-01 / NEW-P0-02: Fundamentally verify FINAL emitted G-code text against baseline geometry + machine state + TriangleBvh/stock/fixtures.

        Returns `(fail_reasons, not_verified_reasons, incomplete_reasons)`. Never swallows Rust/audit exceptions.
        """
        if not emitted_gcode or not emitted_gcode.strip():
            return [], [], []
        fail_reasons: list[str] = []
        not_verified_reasons: list[str] = []
        incomplete_reasons: list[str] = []

        # 1) Compare canonical geometry/motion/tool/spindle/offset stream against clean built-in postprocessor output
        try:
            base_post = get_postprocessor(verify_dialect)
            safe_cfg: Optional[PostProcessorConfig] = None
            if cfg is not None:
                safe_cfg = cfg.model_copy(
                    update={
                        "coolant_on_code": "M08",
                        "coolant_off_code": "M09",
                        "program_header_lines": [],
                        "program_footer_lines": [],
                    }
                )
            baseline_nc = base_post.post_process(stp, machine, wcs_code=setup.wcs.code, config=safe_cfg)
            if safe_cfg is not None:
                baseline_nc = apply_post_config_transforms(baseline_nc, safe_cfg, dialect=verify_dialect)
            sig_emitted = self._extract_gcode_geometry_signature(emitted_gcode, dialect=verify_dialect)
            sig_base = self._extract_gcode_geometry_signature(baseline_nc, dialect=verify_dialect)
            if sig_emitted != sig_base:
                fail_reasons.append(
                    f"FINAL_GCODE_GEOMETRY_MISMATCH: emitted NC motion/coordinate/machine-state stream ({len(sig_emitted)} blocks) "
                    f"diverges from verified toolpath baseline ({len(sig_base)} blocks)"
                )
        except Exception as exc:
            fail_reasons.append(f"FINAL_GCODE_BASELINE_AUDIT_ERROR: {exc}")

        # 2) Direct physical 3D simulation of the FINAL emitted NC text (1-tool AND multi-tool 3X/2.5D ISO milling)
        #    against part_mesh + stock + fixtures
        is_lathe = bool(getattr(machine, "diameter_programming", False))
        upper_nc = emitted_gcode.upper()
        has_tilted_or_5x = any(
            tok in upper_nc for tok in ("G68.2", "CYCLE800", "TRAORI", "G43.4", "G43.5", "G234", "G169", "G112", "G12.1", "TRANSMIT")
        )
        unique_tools = [op.tool_id for op in stp.operations if op.tool_id]
        if (
            (not is_lathe)
            and (verify_dialect not in {"heidenhain"})
            and (not has_tilted_or_5x)
            and len(unique_tools) >= 1
        ):
            try:
                tools_by_num: dict[int, Any] = {}
                for t_cand in sess.project.tools:
                    tools_by_num[int(t_cand.number)] = t_cand
                primary_tool = sess.project.get_tool(unique_tools[0])
                t_diam = max(0.4, float(primary_tool.diameter))
                t_flute = max(15.0, float(primary_tool.flute_length or 25.0))
                t_is_ball = primary_tool.category.value == "ballmill"

                ox = float(getattr(setup.wcs, "datum_x", 0.0) or 0.0)
                oy = float(getattr(setup.wcs, "datum_y", 0.0) or 0.0)
                oz = float(getattr(setup.wcs, "datum_z", 0.0) or 0.0)
                z_bot_world = float(getattr(setup.wcs, "origin_z", 0.0) or 0.0)
                part_verts_wcs: Optional[list[float]] = None
                part_idxs_wcs: Optional[list[int]] = None
                if sess.part_id and sess.part_id in self._parts:
                    ps_loaded = self._parts[sess.part_id].loaded
                    if ps_loaded.mesh is not None and len(ps_loaded.mesh.vertices) > 0 and len(ps_loaded.mesh.faces) > 0:
                        arr_v = np.asarray(ps_loaded.mesh.vertices, dtype=np.float64).reshape(-1, 3).copy()
                        arr_v[:, 0] -= ox
                        arr_v[:, 1] -= oy
                        arr_v[:, 2] -= oz
                        part_verts_wcs = arr_v.astype(np.float32).ravel().tolist()
                        part_idxs_wcs = np.asarray(ps_loaded.mesh.faces, dtype=np.uint32).ravel().tolist()
                    else:
                        mp = self.get_part_mesh_payload(sess.part_id)
                        raw_v = mp.get("vertices") or []
                        raw_i = mp.get("indices") or []
                        if raw_v and raw_i:
                            arr_v = np.asarray(raw_v, dtype=np.float64).reshape(-1, 3)
                            arr_v[:, 0] -= ox
                            arr_v[:, 1] -= oy
                            arr_v[:, 2] -= oz
                            part_verts_wcs = arr_v.astype(np.float32).ravel().tolist()
                            part_idxs_wcs = [int(k) for k in raw_i]

                sw = float(setup.stock.width) * 0.5
                sd = float(setup.stock.depth) * 0.5
                sh = float(setup.stock.height)
                stock_box_wcs: Optional[tuple[float, float, float, float, float, float]] = None
                if sw > 0.1 and sd > 0.1 and sh > 0.1:
                    stock_box_wcs = (-sw - ox, sw - ox, -sd - oy, sd - oy, z_bot_world - oz, z_bot_world + sh - oz)

                # Only run full final-G-code physical audit if stock/part mesh is available
                if part_verts_wcs or stock_box_wcs:
                    from opencam.simulation.gcode_simulator import (
                        GCodeSimSpec,
                        _resolve_rust_sim,
                        simulate_gcode_kinematic,
                    )

                    # When only 1 tool is used, pass target_vertices directly; for multi-tool setups,
                    # run per-frame tool-radius TriangleBvh gouge check below so T01/T02 diameters never mismatch.
                    is_single_tool = len(set(unique_tools)) == 1
                    run_tri_nc = bool(stock_box_wcs is not None and (is_single_tool or bool(fail_reasons)))
                    sim_spec = GCodeSimSpec(
                        gcode=emitted_gcode,
                        dialect=verify_dialect if verify_dialect in {"fanuc", "haas", "sinumerik", "mazak", "okuma", "brother", "syntec", "baltsystem"} else "fanuc",
                        tool_diameter_mm=min(max(0.4, float(sess.project.get_tool(tid).diameter)) for tid in set(unique_tools)),
                        tool_flute_length_mm=t_flute,
                        is_ball_end=t_is_ball,
                        stock_box=stock_box_wcs if run_tri_nc else None,
                        run_tri_dexel=run_tri_nc,
                        grid_resolution=(24, 24, 16),
                        target_vertices=part_verts_wcs if is_single_tool else None,
                        target_indices=part_idxs_wcs if is_single_tool else None,
                        deviation_tolerance_mm=0.08,
                    )
                    nc_sim = simulate_gcode_kinematic(sim_spec)
                    if nc_sim.release_gate == "NOT_VERIFIED":
                        not_verified_reasons.extend(
                            nc_sim.release_gate_reasons or ["FINAL_GCODE_NATIVE_RUST_REQUIRED"]
                        )
                    elif nc_sim.release_gate == "INCOMPLETE":
                        incomplete_reasons.extend(
                            nc_sim.release_gate_reasons or ["FINAL_GCODE_SIM_INCOMPLETE"]
                        )
                    if nc_sim.issues:
                        for iss in nc_sim.issues[:8]:
                            if iss not in fail_reasons and iss not in incomplete_reasons:
                                fail_reasons.append(f"FINAL_GCODE_STATE_ERROR: {iss}")
                    if nc_sim.gouge_count > 0:
                        fail_reasons.append(
                            f"FINAL_GCODE_GOUGE: emitted NC gouges target part ({nc_sim.gouge_count} hits, max={nc_sim.max_gouge_mm:.4f} mm)"
                        )
                    elif (not is_single_tool) and part_verts_wcs and part_idxs_wcs and nc_sim.frames:
                        # NEW-P0-02: Zero silent `except: pass`! If native Rust TriangleBvh is missing or fails,
                        # force NOT_VERIFIED immediately (overriding any stale cached PASS).
                        rsim_audit = _resolve_rust_sim()
                        if rsim_audit is None or not hasattr(rsim_audit, "TriangleBvh"):
                            not_verified_reasons.append(
                                "FINAL_GCODE_MULTI_TOOL_NATIVE_RUST_REQUIRED: TriangleBvh unavailable during final NC audit"
                            )
                        else:
                            try:
                                cut_segs_mt = []
                                drill_segs_mt = []
                                for fi_m, fr_m in enumerate(nc_sim.frames):
                                    t_m = tools_by_num.get(int(fr_m.tool_number), primary_tool)
                                    tr_m = max(0.2, float(t_m.diameter) * 0.5)
                                    fl_m = max(15.0, float(t_m.flute_length or 25.0))
                                    ib_m = t_m.category.value == "ballmill"
                                    is_dr_m = fr_m.motion == "cycle_drill" or t_m.category.value in {"drill", "center_drill", "tap"}
                                    tip_ang_m = float(getattr(t_m, "tip_angle_deg", None) or 118.0)
                                    if fi_m == 0 and fr_m.motion != "rapid":
                                        p0_m = (fr_m.x, fr_m.y, fr_m.z)
                                        p1_m = p0_m
                                        a0_m = fr_m.tool_axis
                                        a1_m = a0_m
                                    elif fi_m > 0 and fr_m.motion != "rapid":
                                        fp_m = nc_sim.frames[fi_m - 1]
                                        p0_m = (fp_m.x, fp_m.y, fp_m.z)
                                        p1_m = (fr_m.x, fr_m.y, fr_m.z)
                                        a0_m = fp_m.tool_axis
                                        a1_m = fr_m.tool_axis
                                    else:
                                        continue
                                    if is_dr_m and hasattr(rsim_audit.TriangleBvh, "check_drill_segments_gouge_json"):
                                        drill_segs_mt.append((p0_m, p1_m, a0_m, a1_m, tr_m, fl_m, tip_ang_m))
                                    else:
                                        cut_segs_mt.append((p0_m, p1_m, a0_m, a1_m, tr_m, fl_m, ib_m))
                                if cut_segs_mt or drill_segs_mt:
                                    bvh_mt = rsim_audit.TriangleBvh(part_verts_wcs, part_idxs_wcs)
                                    g_cnt_mt = 0
                                    g_max_mt = 0.0
                                    if cut_segs_mt:
                                        grep_mt = json.loads(bvh_mt.check_mill_segments_gouge_json(cut_segs_mt, 0.08))
                                        g_cnt_mt += int(grep_mt.get("gouge_count", 0))
                                        g_max_mt = max(g_max_mt, float(grep_mt.get("max_gouge_mm", 0.0)))
                                    if drill_segs_mt:
                                        drep_mt = json.loads(bvh_mt.check_drill_segments_gouge_json(drill_segs_mt, 0.08))
                                        g_cnt_mt += int(drep_mt.get("gouge_count", 0))
                                        g_max_mt = max(g_max_mt, float(drep_mt.get("max_gouge_mm", 0.0)))
                                    if g_cnt_mt > 0:
                                        fail_reasons.append(
                                            f"FINAL_GCODE_GOUGE: multi-tool emitted NC gouges target part "
                                            f"({g_cnt_mt} hits, max={g_max_mt:.4f} mm)"
                                        )
                            except Exception as mt_exc:
                                not_verified_reasons.append(
                                    f"FINAL_GCODE_MULTI_TOOL_AUDIT_ERROR: {mt_exc}"
                                )
                    if nc_sim.collisions:
                        c0 = nc_sim.collisions[0]
                        fail_reasons.append(
                            f"FINAL_GCODE_COLLISION: {c0.get('code', 'RAPID_IN_STOCK')}: {c0.get('message', '')}"
                        )
                    if (
                        setup.fixture_assembly is not None
                        and any(c.enabled for c in setup.fixture_assembly.components)
                        and nc_sim.frames
                    ):
                        from opencam.models.fixture_assembly import (
                            check_fixture_assembly_collisions,
                        )

                        nc_frames = []
                        for fi, fr in enumerate(nc_sim.frames):
                            ft_obj = tools_by_num.get(int(fr.tool_number), primary_tool)
                            ft_rad = max(0.2, float(ft_obj.diameter) * 0.5)
                            ft_hd = float(getattr(ft_obj, "holder_diameter", None) or getattr(ft_obj, "holder_size", 25.0) or 25.0)
                            ft_hrad = max(20.0, ft_rad + 4.0, ft_hd * 0.5)
                            ft_fl = max(4.0, float(ft_obj.flute_length or 25.0))
                            ft_hl = max(10.0, float(getattr(ft_obj, "holder_length", None) or 55.0))
                            nc_frames.append(
                                {
                                    "x": float(fr.x) + ox,
                                    "y": float(fr.y) + oy,
                                    "z": float(fr.z) + oz,
                                    "a": float(fr.a_deg),
                                    "b": float(fr.b_deg),
                                    "c": float(fr.c_deg),
                                    "ax": float(fr.tool_axis[0]),
                                    "ay": float(fr.tool_axis[1]),
                                    "az": float(fr.tool_axis[2]),
                                    "op_id": f"final_nc_t{fr.tool_number}",
                                    "frame_index": fi,
                                    "tool_radius_mm": ft_rad,
                                    "holder_radius_mm": ft_hrad,
                                    "flute_length_mm": ft_fl,
                                    "holder_length_mm": ft_hl,
                                }
                            )
                        prim_hd = float(
                            getattr(primary_tool, "holder_diameter", None)
                            or getattr(primary_tool, "holder_size", 25.0)
                            or 25.0
                        )
                        fx_nc = check_fixture_assembly_collisions(
                            setup.fixture_assembly,
                            nc_frames,
                            tool_radius_mm=t_diam * 0.5,
                            holder_radius_mm=max(20.0, t_diam * 0.5 + 4.0, prim_hd * 0.5),
                            safety_margin_mm=0.5,
                            kinematics=machine.five_axis_kinematics,
                        )
                        if not fx_nc.collision_free:
                            msg = fx_nc.hits[0].message if fx_nc.hits else "fixture collision"
                            fail_reasons.append(f"FINAL_GCODE_FIXTURE_COLLISION: {msg}")
            except Exception as exc:
                not_verified_reasons.append(f"FINAL_GCODE_SIM_AUDIT_UNVERIFIED: {exc}")

        return fail_reasons, not_verified_reasons, incomplete_reasons

    def _evaluate_setup_release_gate_pinned(
        self,
        project_id: str,
        sess: _ProjectSession,
        setup: Any,
        raw_stp: SetupToolpath,
        stp: SetupToolpath,
        rep: Any,
        iso_rep: Any,
        *,
        emitted_gcode: str = "",
        verify_dialect: str = "haas",
        machine: Any = None,
        post_cfg: Optional[PostProcessorConfig] = None,
    ) -> tuple[ReleaseGateStatus, list[str], str]:
        """Run digest-pinned simulation + fixture assembly + toolpath warning release gate for a setup."""
        if getattr(setup, "fixture_assembly", None) is not None:
            self._sync_fixture_boxes_from_assembly(setup, setup.fixture_assembly)
        current_digest = self._compute_setup_verification_digest(sess, setup, raw_stp)

        # Version-pinned simulation verification: invalidate stale simulation if setup/toolpath/fixtures changed
        sim_res = sess.simulations.get(setup.id)
        sim_dig = sess.simulation_digests.get(setup.id)
        sim_stale = (
            sim_res is None
            or sim_dig != current_digest
            or getattr(sim_res, "verification_digest", None) != current_digest
        )
        if sim_stale:
            sess.simulations.pop(setup.id, None)
            sess.simulation_digests.pop(setup.id, None)
            try:
                self.simulate(project_id, setup_id=setup.id, include_mesh=False)
                sim_res = sess.simulations.get(setup.id)
                sim_dig = sess.simulation_digests.get(setup.id)
            except Exception:
                sim_res = None
                sim_dig = None

        syntax_errs = [f"{i.code}: {i.message}" for i in rep.issues if i.severity == "error"]
        iso_errs = [f"{d.code}: {d.message}" for d in iso_rep.issues if d.severity == "error"]

        sim_digest_ok = (
            sim_res is not None
            and sim_dig == current_digest
            and getattr(sim_res, "verification_digest", None) == current_digest
        )
        sim_run = sim_digest_ok
        sim_coll_free = True
        sim_coll_msgs: list[str] = []
        sim_gouge_free = True
        sim_gouge_cnt = 0
        sim_max_gouge = 0.0
        upstream_gate: Optional[ReleaseGateStatus] = None
        upstream_reasons: list[str] = []
        if sim_res is not None and sim_digest_ok:
            sim_coll_free = bool(sim_res.collision_free) and len(sim_res.collisions) == 0
            sim_coll_msgs = [f"{c.code}: {c.message}" for c in sim_res.collisions[:10]]
            sim_gouge_free = bool(sim_res.gouge_free)
            if not sim_gouge_free and sim_res.deviation_map is not None:
                sim_gouge_cnt = int(sim_res.deviation_map.gouge_count)
                sim_max_gouge = float(sim_res.deviation_map.max_gouge_mm)
            raw_up = str(getattr(sim_res, "release_gate", "PASS") or "PASS")
            if raw_up in {"PASS", "NOT_VERIFIED", "INCOMPLETE", "UNSUPPORTED", "FAIL"}:
                upstream_gate = raw_up  # type: ignore[assignment]
            else:
                upstream_gate = "NOT_VERIFIED"
            upstream_reasons = list(getattr(sim_res, "release_gate_reasons", []) or [])
            # NEW-P0-03: Enforce explicit native_rust_verified boolean (never rely on string heuristics)
            if not bool(getattr(sim_res, "native_rust_verified", False)):
                sim_run = False
                if upstream_gate != "FAIL":
                    upstream_gate = "NOT_VERIFIED"
                if "NATIVE_RUST_SIM_REQUIRED" not in upstream_reasons:
                    upstream_reasons.append("NATIVE_RUST_SIM_REQUIRED")
            if not bool(getattr(sim_res, "valid", True)) and upstream_gate == "PASS":
                upstream_gate = "FAIL"
                upstream_reasons.append("SIMULATION_INVALID")
            if upstream_gate == "NOT_VERIFIED":
                sim_run = False
        elif not sim_digest_ok:
            upstream_gate = "NOT_VERIFIED"
            upstream_reasons = ["SIMULATION_DIGEST_MISSING_OR_STALE"]

        # Version-pinned fixture collision verification: auto-verify active assemblies & reject stale/custom reports
        has_active_fixture_asm = bool(
            setup.fixture_assembly is not None
            and any(c.enabled for c in setup.fixture_assembly.components)
        )
        fix_rep = sess.fixture_collision_reports.get(setup.id)
        fix_dig = sess.fixture_report_digests.get(setup.id)
        fix_rep_dig = getattr(fix_rep, "verification_digest", None)
        fix_digest_ok = (
            fix_rep is not None
            and bool(getattr(fix_rep, "is_official_setup_report", True))
            and bool(fix_rep_dig)
            and fix_dig == f"{current_digest}:{fix_rep_dig}"
        )
        if has_active_fixture_asm and not fix_digest_ok:
            try:
                self.check_fixture_assembly_collisions_in_setup(project_id, setup.id)
                fix_rep = sess.fixture_collision_reports.get(setup.id)
                fix_dig = sess.fixture_report_digests.get(setup.id)
                fix_rep_dig = getattr(fix_rep, "verification_digest", None)
                fix_digest_ok = (
                    fix_rep is not None
                    and bool(getattr(fix_rep, "is_official_setup_report", True))
                    and bool(fix_rep_dig)
                    and fix_dig == f"{current_digest}:{fix_rep_dig}"
                )
            except Exception:
                fix_rep = None
                fix_digest_ok = False

        fixture_verified = True if not has_active_fixture_asm else fix_digest_ok
        fix_free = True
        fix_msgs: list[str] = []
        if fix_rep is not None and not getattr(fix_rep, "collision_free", True):
            fix_free = False
            fix_msgs = [h.message for h in getattr(fix_rep, "hits", [])[:5]] or ["FIXTURE_ASSEMBLY_COLLISION"]

        extra_fail: list[str] = []
        incomplete_reasons: list[str] = []
        for op_tp in stp.operations:
            if not bool(getattr(op_tp, "collision_free", True)) or bool(getattr(op_tp, "rewind_blocked", False)):
                extra_fail.append(f"{op_tp.operation_id}: REWIND_OR_COLLISION_FLAGGED_ON_TOOLPATH")
            for w in op_tp.warnings:
                wu = w.upper()
                if any(
                    tok in wu
                    for tok in (
                        "BORING_BAR_COLLISION",
                        "UNREACHABLE",
                        "REWIND_COLLISION_BLOCKED",
                        "POST-REWIND CONTINUOUS 5X COLLISION",
                        "LEFT 1 COLLISION",
                        "COLLISION BLOCK(S)",
                    )
                ):
                    extra_fail.append(f"{op_tp.operation_id}: {w}")
                elif "INCOMPLETE" in wu or "RING_LIMIT" in wu:
                    incomplete_reasons.append(f"{op_tp.operation_id}: {w}")

        # NEW-P0-01 / NEW-P0-02: Audit final emitted NC program text (geometry/state match + TriangleBvh + stock + fixtures)
        if emitted_gcode and machine is not None:
            final_nc_fails, final_nc_not_ver, final_nc_incomp = self._audit_final_emitted_gcode_geometry(
                sess, setup, stp, machine, emitted_gcode, verify_dialect, post_cfg
            )
            extra_fail.extend(final_nc_fails)
            incomplete_reasons.extend(final_nc_incomp)
            if final_nc_not_ver:
                sim_run = False
                if upstream_gate != "FAIL":
                    upstream_gate = "NOT_VERIFIED"
                upstream_reasons.extend(final_nc_not_ver)

        setup_gate, setup_reasons = evaluate_release_gate(
            syntax_valid=rep.valid,
            syntax_errors=syntax_errs,
            iso_valid=iso_rep.valid,
            iso_errors=iso_errs,
            simulation_run=sim_run,
            collision_free=sim_coll_free,
            collision_messages=sim_coll_msgs,
            gouge_free=sim_gouge_free,
            gouge_count=sim_gouge_cnt,
            max_gouge_mm=sim_max_gouge,
            fixture_collision_free=fix_free,
            fixture_collision_messages=fix_msgs,
            fixture_verified=fixture_verified,
            incomplete_reasons=incomplete_reasons,
            extra_fail_reasons=extra_fail,
            upstream_gate=upstream_gate,
            upstream_reasons=upstream_reasons,
        )
        return setup_gate, setup_reasons, current_digest

    def postprocess(
        self,
        project_id: str,
        setup_id: Optional[str] = None,
        postprocessor: Optional[str] = None,
        out_dir: Optional[str | Path] = None,
        post_config: Optional[dict[str, Any]] = None,
        preset: Optional[str] = None,
        allow_draft: bool = False,
    ) -> PostprocessResponse:
        allow_draft = self._coerce_bool(allow_draft, False, "allow_draft", strict=True)
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if not sess.toolpaths:
            self.generate_toolpath(project_id)

        post_key = postprocessor or sess.project.postprocessor
        machine = self._resolve_machine(sess.project.machine_key)
        post, verify_dialect = self._resolve_postprocessor(post_key)

        if isinstance(post, DeclarativePostProcessor):
            runtime_dict: dict[str, Any] = {}
            if preset:
                runtime_dict.update(get_post_config_preset(preset).model_dump())
            if sess.project.post_config:
                runtime_dict.update(sess.project.post_config)
            if post_config:
                runtime_dict.update({k: v for k, v in post_config.items() if v is not None})
            cfg = PostProcessorConfig.model_validate(runtime_dict) if runtime_dict else None
        else:
            cfg = get_post_config_preset(preset) if preset else PostProcessorConfig(**(sess.project.post_config or {}))
            if post_config:
                merged = cfg.model_dump()
                merged.update({k: v for k, v in post_config.items() if v is not None})
                cfg = PostProcessorConfig(**merged)

        results: list[PostprocessSetupResult] = []
        all_valid = True
        overall_reasons: list[str] = []
        overall_gate: ReleaseGateStatus = "PASS"
        gate_priority: dict[str, int] = {
            "PASS": 0,
            "NOT_VERIFIED": 1,
            "INCOMPLETE": 2,
            "UNSUPPORTED": 3,
            "FAIL": 4,
        }

        for setup in sess.project.setups:
            if setup_id and setup.id != setup_id:
                continue
            raw_stp = sess.toolpaths[setup.id]
            stp = self._shift_toolpath_for_wcs_datum(raw_stp, setup, machine)
            gcode = post.post_process(stp, machine, wcs_code=setup.wcs.code, config=cfg)
            if not isinstance(post, DeclarativePostProcessor):
                gcode = apply_post_config_transforms(gcode, cfg, dialect=verify_dialect)
            sess.gcodes[f"{setup.id}:{post_key}"] = gcode
            expected_taps = extract_expected_tap_specs(stp)
            rep = verify_gcode(
                gcode,
                dialect=verify_dialect,
                machine=machine,
                expected_tap_specs=expected_taps or None,
            )
            iso_rep = verify_iso6983(gcode, dialect=verify_dialect, machine=machine)

            audit_cfg = post.definition.resolved_config(cfg) if isinstance(post, DeclarativePostProcessor) else cfg
            setup_gate, setup_reasons, current_digest = self._evaluate_setup_release_gate_pinned(
                project_id,
                sess,
                setup,
                raw_stp,
                stp,
                rep,
                iso_rep,
                emitted_gcode=gcode,
                verify_dialect=verify_dialect,
                machine=machine,
                post_cfg=audit_cfg,
            )

            if setup_gate != "PASS":
                all_valid = False
            if gate_priority[setup_gate] > gate_priority[overall_gate]:
                overall_gate = setup_gate
            overall_reasons.extend(f"[{setup.id}] {r}" for r in setup_reasons)

            frame_lines: list[Optional[int]] = []
            if setup.id in sess.simulations:
                frame_lines = bind_frames_to_gcode_lines(
                    sess.simulations[setup.id].frames, gcode, dialect=verify_dialect
                )

            out_file: Optional[str] = None
            if out_dir is not None and (setup_gate == "PASS" or allow_draft):
                p = Path(out_dir) / f"{project_id}_{setup.id}{post.file_extension}"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(gcode, encoding="utf-8")
                out_file = str(p)

            gcode_hash = hashlib.sha256(gcode.encode("utf-8")).hexdigest()
            full_digest = hashlib.sha256(
                f"{current_digest}:{post_key}:{gcode_hash}".encode("utf-8")
            ).hexdigest()
            blocked = (setup_gate != "PASS") and not allow_draft

            results.append(
                PostprocessSetupResult(
                    setup_id=setup.id,
                    program_number=stp.program_number,
                    dialect=post_key,
                    file_extension=post.file_extension,
                    output_file=out_file,
                    verification=rep,
                    iso_verification=iso_rep,
                    release_gate=setup_gate,
                    release_gate_reasons=setup_reasons,
                    verification_digest=full_digest,
                    gcode_blocked=blocked,
                    gcode="" if blocked else gcode,
                    frame_gcode_lines=frame_lines,
                )
            )
        if not results:
            overall_gate = "NOT_VERIFIED"
        return PostprocessResponse(
            project_id=project_id,
            postprocessor=post_key,
            all_valid=all_valid,
            release_gate=overall_gate,
            release_gate_reasons=overall_reasons,
            setups=results,
        )

    def preview_postprocess(
        self,
        project_id: str,
        setup_id: Optional[str] = None,
        postprocessor: Optional[str] = None,
        base_dialect: Optional[str] = None,
        post_config: Optional[dict[str, Any]] = None,
        code_replacements: Optional[dict[str, str]] = None,
        comment_banner: Optional[str] = None,
        allow_draft: bool = False,
    ) -> dict[str, Any]:
        """Generate live G-code preview for the Studio Postprocessor Builder without persisting files."""
        allow_draft = self._coerce_bool(allow_draft, False, "allow_draft", strict=True)
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if not sess.toolpaths:
            self.generate_toolpath(project_id)

        machine = self._resolve_machine(sess.project.machine_key)
        setup = next((s for s in sess.project.setups if not setup_id or s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        raw_stp = sess.toolpaths[setup.id]
        stp = self._shift_toolpath_for_wcs_datum(raw_stp, setup, machine)

        post_key = (postprocessor or sess.project.postprocessor or "haas").strip().lower()
        cfg = PostProcessorConfig.model_validate(post_config or {})

        if base_dialect:
            dialect = base_dialect.strip().lower()
            temp_defn = DeclarativePostDefinition(
                key="preview_profile",
                name="Preview Profile",
                base_dialect=dialect,  # type: ignore[arg-type]
                config=cfg,
                code_replacements=code_replacements or {},
                comment_banner=(comment_banner or None),
            )
            post = DeclarativePostProcessor(temp_defn)
            verify_dialect = dialect
            gcode = post.post_process(stp, machine, wcs_code=setup.wcs.code, config=cfg)
        else:
            post, verify_dialect = self._resolve_postprocessor(post_key)
            if code_replacements or comment_banner:
                temp_defn = DeclarativePostDefinition(
                    key="preview_profile",
                    name="Preview Profile",
                    base_dialect=verify_dialect,  # type: ignore[arg-type]
                    config=cfg,
                    code_replacements=code_replacements or {},
                    comment_banner=(comment_banner or None),
                )
                post = DeclarativePostProcessor(temp_defn)
                gcode = post.post_process(stp, machine, wcs_code=setup.wcs.code, config=cfg)
            else:
                gcode = post.post_process(stp, machine, wcs_code=setup.wcs.code, config=cfg)
                if not isinstance(post, DeclarativePostProcessor):
                    gcode = apply_post_config_transforms(gcode, cfg, dialect=verify_dialect)

        expected_taps = extract_expected_tap_specs(stp)
        rep = verify_gcode(
            gcode,
            dialect=verify_dialect,
            machine=machine,
            expected_tap_specs=expected_taps or None,
        )
        iso_rep = verify_iso6983(gcode, dialect=verify_dialect, machine=machine)
        audit_cfg_prev = post.definition.resolved_config(cfg) if isinstance(post, DeclarativePostProcessor) else cfg
        setup_gate, setup_reasons, current_digest = self._evaluate_setup_release_gate_pinned(
            project_id,
            sess,
            setup,
            raw_stp,
            stp,
            rep,
            iso_rep,
            emitted_gcode=gcode,
            verify_dialect=verify_dialect,
            machine=machine,
            post_cfg=audit_cfg_prev,
        )
        gcode_hash = hashlib.sha256(gcode.encode("utf-8")).hexdigest()
        full_digest = hashlib.sha256(
            f"{current_digest}:{base_dialect or post_key}:{gcode_hash}".encode("utf-8")
        ).hexdigest()
        blocked = (setup_gate != "PASS") and not allow_draft
        emitted_gcode = "" if blocked else gcode
        frame_lines: list[Optional[int]] = []
        if setup.id in sess.simulations and not blocked:
            frame_lines = bind_frames_to_gcode_lines(
                sess.simulations[setup.id].frames, gcode, dialect=verify_dialect
            )

        return {
            "project_id": project_id,
            "setup_id": setup.id,
            "dialect": base_dialect or post_key,
            "base_dialect": verify_dialect,
            "file_extension": post.file_extension,
            "release_gate": setup_gate,
            "release_gate_reasons": setup_reasons,
            "verification_digest": full_digest,
            "gcode_blocked": blocked,
            "gcode": emitted_gcode,
            "line_count": len(emitted_gcode.splitlines()),
            "effective_config": cfg.model_dump(),
            "verification": rep.model_dump(),
            "iso_verification": iso_rep.model_dump(),
            "frame_gcode_lines": frame_lines,
        }

    def batch_variants(
        self,
        out_dir: str | Path,
        variants: Optional[list[dict[str, Any]]] = None,
        count: int = 5,
        render_snapshots: bool = True,
    ) -> BatchReport:
        if variants:
            specs = [BatchVariantSpec(**v) for v in variants]
        else:
            specs = default_25_fitting_variants()[: max(1, min(25, count))]
        return run_batch(specs, out_dir=out_dir, render_snapshots=render_snapshots)

    @staticmethod
    def _build_setup_toolpath_summary(stp: SetupToolpath) -> SetupToolpathSummary:
        return SetupToolpathSummary(
            setup_id=stp.setup_id,
            setup_name=stp.setup_name,
            program_number=stp.program_number,
            operation_count=len(stp.operations),
            total_cutting_length_mm=stp.total_cutting_length_mm,
            total_time_sec=stp.total_time_sec,
            operations=[
                {
                    "id": op.operation_id,
                    "name": op.operation_name,
                    "kind": op.operation_kind,
                    "tool_number": op.tool_number,
                    "live_tool": op.live_tool,
                    "is_polar": op.is_polar,
                    "cutting_length_mm": op.cutting_length_mm,
                    "estimated_time_sec": op.estimated_time_sec,
                    "block_count": len(op.blocks),
                }
                for op in stp.operations
            ],
            feed_optimization=stp.feed_optimization.model_dump() if stp.feed_optimization else None,
        )

    def recalculate_operation(
        self,
        project_id: str,
        setup_id: str,
        op_id: str,
        updated_op: Optional[OperationSpec] = None,
    ) -> RecalculateOperationResponse:
        """Recalculate CLData for a single operation while preserving cached toolpaths of all others."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")

        op_idx = next((i for i, o in enumerate(setup.operations) if o.id == op_id), None)
        if op_idx is None:
            raise KeyError(f"Operation '{op_id}' not found in setup '{setup_id}'")

        if updated_op is not None:
            # Ensure referenced tool exists before mutating setup state
            sess.project.get_tool(updated_op.tool_id)
            if updated_op.id != op_id:
                updated_op = updated_op.model_copy(update={"id": op_id})
            setup.operations[op_idx] = updated_op

        t0 = time.perf_counter()
        mesh = self._parts[sess.part_id].loaded.mesh if (sess.part_id and sess.part_id in self._parts) else None
        mach = self._resolve_machine(sess.project.machine_key)

        existing_stp = sess.toolpaths.get(setup_id)
        recalculated_count = 0
        reused_count = 0

        if existing_stp is None:
            new_stp = calculate_setup(setup, sess.project, mesh=mesh, machine_profile=mach)
            recalculated_count = len(new_stp.operations)
        else:
            existing_by_id: dict[str, OperationToolpath] = {
                op_tp.operation_id: op_tp for op_tp in existing_stp.operations
            }
            existing_fo_by_id = (
                {s.operation_id: s for s in existing_stp.feed_optimization.per_operation}
                if existing_stp.feed_optimization is not None
                else {}
            )
            feed_opt_enabled = bool(sess.project.feed_optimization.enabled)
            new_ops_tp: list[OperationToolpath] = []
            new_fo_summaries = []
            prev_tool_id: Optional[str] = None
            for op in setup.operations:
                if not op.enabled:
                    continue
                same_tool = prev_tool_id == op.tool_id
                if op.id == op_id or op.id not in existing_by_id:
                    tp = calculate_operation(
                        op,
                        setup,
                        sess.project,
                        mesh=mesh,
                        same_tool_as_prev=same_tool,
                        machine_profile=mach,
                        apply_feed_opt=False,
                    )
                    if feed_opt_enabled:
                        tool = sess.project.get_tool(op.tool_id)
                        fo_sum = optimize_operation_feedrates(tp, tool, sess.project.feed_optimization, setup=setup)
                        new_fo_summaries.append(fo_sum)
                    recalculated_count += 1
                else:
                    tp = existing_by_id[op.id]
                    if feed_opt_enabled:
                        if op.id in existing_fo_by_id:
                            new_fo_summaries.append(existing_fo_by_id[op.id])
                        else:
                            tool = sess.project.get_tool(op.tool_id)
                            fo_sum = optimize_operation_feedrates(
                                tp, tool, sess.project.feed_optimization, setup=setup
                            )
                            new_fo_summaries.append(fo_sum)
                    reused_count += 1
                new_ops_tp.append(tp)
                prev_tool_id = op.tool_id
            new_stp = SetupToolpath(
                setup_id=setup.id,
                setup_name=setup.name,
                program_number=setup.program_number,
                operations=new_ops_tp,
                feed_optimization=(
                    aggregate_feed_optimization_stats(new_fo_summaries, enabled=True)
                    if feed_opt_enabled
                    else existing_stp.feed_optimization
                ),
            )

        sess.toolpaths[setup_id] = new_stp
        # Invalidate simulation, fixture-collision and G-code caches for this setup only
        self._invalidate_setup_verification_cache(sess, setup_id)

        recalc_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        setup_summary = self._build_setup_toolpath_summary(new_stp)
        all_summaries = [
            self._build_setup_toolpath_summary(sess.toolpaths[s.id])
            for s in sess.project.setups
            if s.id in sess.toolpaths
        ]
        return RecalculateOperationResponse(
            project_id=project_id,
            setup_id=setup_id,
            op_id=op_id,
            recalc_ms=recalc_ms,
            recalculated_count=recalculated_count,
            reused_count=reused_count,
            project=sess.project,
            setup_summary=setup_summary,
            setups=all_summaries,
        )

    def get_multichannel_gantt(
        self,
        project_id: str,
        setup_id: str,
        ch2_azimuth_deg: float = 180.0,
        min_clearance_mm: float = 1.5,
    ) -> DualTurretGanttResult:
        """Compute time-synchronized CH1/CH2 Gantt timeline & dynamic 3D turret interference analysis."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        if min_clearance_mm < 0.0:
            raise ValueError("min_clearance_mm must be >= 0")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        if setup_id not in sess.toolpaths:
            self.generate_toolpath(project_id)
        stp = sess.toolpaths[setup_id]
        machine = self._resolve_machine(sess.project.machine_key)
        return simulate_dual_turret_gantt(
            stp,
            machine=machine,
            setup=setup,
            ch2_azimuth_deg=ch2_azimuth_deg,
            min_clearance_mm=min_clearance_mm,
        )

    def balance_multichannel_setup(
        self,
        project_id: str,
        setup_id: str,
        ch2_azimuth_deg: float = 180.0,
        min_clearance_mm: float = 1.5,
        apply_result: bool = True,
    ) -> DualTurretBalanceResult:
        """Auto-balance CH1/CH2 operations to minimize dual-turret cycle time with WAITM and 0 collisions."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        if min_clearance_mm < 0.0:
            raise ValueError("min_clearance_mm must be >= 0")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        if setup_id not in sess.toolpaths:
            self.generate_toolpath(project_id)
        stp = sess.toolpaths[setup_id]
        machine = self._resolve_machine(sess.project.machine_key)
        res = auto_balance_dual_turret_setup(
            stp,
            machine=machine,
            setup=setup,
            ch2_azimuth_deg=ch2_azimuth_deg,
            min_clearance_mm=min_clearance_mm,
        )
        if apply_result:
            sess.toolpaths[setup_id] = res.balanced_setup_tp
            self._invalidate_setup_verification_cache(sess, setup_id)
        return res

    def get_manufacturing_economics(
        self,
        project_id: str,
        cost_params: Optional[CostParameters] = None,
        setup_id: Optional[str] = None,
    ) -> ManufacturingEconomicsReport:
        """Compute Taylor tool life & single-part/batch manufacturing cost report for a project."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if setup_id and not any(s.id == setup_id for s in sess.project.setups):
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        if not sess.toolpaths or any(
            s.id not in sess.toolpaths for s in sess.project.setups if not setup_id or s.id == setup_id
        ):
            self.generate_toolpath(project_id)
        machine = self._resolve_machine(sess.project.machine_key)
        mat_map = {m.key.lower(): m for m in self.libraries.list_materials()}
        return estimate_manufacturing_economics(
            sess.project,
            sess.toolpaths,
            params=cost_params,
            setup_id=setup_id,
            machine=machine,
            materials=mat_map,
        )

    def generate_setup_sheet(
        self,
        project_id: str,
        fmt: str = "html",
        setup_id: Optional[str] = None,
        lang: str = "en",
        paper: str = "a4_landscape",
        cost_params: Optional[CostParameters] = None,
    ) -> SetupSheetData | str:
        """Generate industrial printable setup sheet (HTML/PDF-ready or JSON data model)."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        fmt_norm = fmt.strip().lower()
        if fmt_norm not in {"html", "json"}:
            raise ValueError(f"Unsupported setup sheet format '{fmt}'. Choose: html, json")

        sess = self._projects[project_id]
        if setup_id and not any(s.id == setup_id for s in sess.project.setups):
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        if not sess.toolpaths or any(s.id not in sess.toolpaths for s in sess.project.setups if not setup_id or s.id == setup_id):
            self.generate_toolpath(project_id)

        machine = self._resolve_machine(sess.project.machine_key)
        post_key = sess.project.postprocessor
        post, verify_dialect = self._resolve_postprocessor(post_key)
        cfg = (
            PostProcessorConfig.model_validate(sess.project.post_config)
            if sess.project.post_config
            else (None if isinstance(post, DeclarativePostProcessor) else PostProcessorConfig())
        )

        gcode_reports: dict[str, GCodeVerificationReport] = {}
        for s in sess.project.setups:
            if setup_id and s.id != setup_id:
                continue
            stp = sess.toolpaths.get(s.id)
            if stp is None:
                continue
            cache_key = f"{s.id}:{post_key}"
            gcode = sess.gcodes.get(cache_key)
            if gcode is None:
                gcode = post.post_process(stp, machine, wcs_code=s.wcs.code, config=cfg)
                sess.gcodes[cache_key] = gcode
            expected_taps = extract_expected_tap_specs(stp)
            gcode_reports[s.id] = verify_gcode(
                gcode,
                dialect=verify_dialect,
                machine=machine,
                expected_tap_specs=expected_taps or None,
            )

        mat_map = {m.key.lower(): m for m in self.libraries.list_materials()}
        holder_map = {h.id: h for h in self.libraries.list_holders()}

        if fmt_norm == "json":
            return build_setup_sheet_data(
                sess.project,
                sess.toolpaths,
                simulations=sess.simulations,
                gcode_reports=gcode_reports,
                setup_id=setup_id,
                machine=machine,
                materials=mat_map,
                holders=holder_map,
                lang=lang,
                paper=paper,
                cost_params=cost_params,
            )
        return generate_setup_sheet_html(
            sess.project,
            sess.toolpaths,
            simulations=sess.simulations,
            gcode_reports=gcode_reports,
            setup_id=setup_id,
            machine=machine,
            materials=mat_map,
            holders=holder_map,
            lang=lang,
            paper=paper,
            cost_params=cost_params,
        )

    # ------------------------------------------------------------------
    # Swiss-Type Multi-Channel Automatic Lathes (Citizen / Star / Tsugami)
    # ------------------------------------------------------------------
    def list_swiss_presets(self) -> list[dict[str, Any]]:
        """List available Swiss-Type multi-channel machine presets (guide bushing + sub-spindle)."""
        return list_swiss_presets()

    def plan_and_post_swiss(
        self,
        part_spec: SwissPartSpec | dict[str, Any] | None = None,
        *,
        machine_key: str = "citizen_l20_xii",
        dialect_override: Optional[str] = None,
        channels_override: Optional[int] = None,
    ) -> SwissProgramResult:
        """Plan 2/3-channel Swiss-Type turning, synchronization Gantt, and multi-channel NC code."""
        part = (
            part_spec
            if isinstance(part_spec, SwissPartSpec)
            else SwissPartSpec.model_validate(part_spec or {})
        )
        return plan_and_post_swiss(
            part,
            machine_key=machine_key,
            dialect_override=dialect_override,
            channels_override=channels_override,
        )

    def simulate_swiss_multichannel(
        self,
        channel_programs: dict[str, str],
        *,
        dialect: str = "citizen",
        bar_diameter_mm: float = 16.0,
        part_length_mm: float = 58.0,
        guide_bushing_enabled: bool = True,
        guide_bushing_z_mm: float = 2.0,
        max_stickout_mm: Optional[float] = None,
        material: str = "steel_45",
        safety_clearance_mm: float = 2.0,
    ) -> SwissMultichannelSimReport:
        """Simulate 2-3CH Swiss NC programs for sync deadlocks, channel collisions & guide bushing audit."""
        dial = dialect.strip().lower()
        if dial not in {"citizen", "star", "tsugami", "sinumerik"}:
            raise ValueError(f"Unsupported Swiss dialect '{dialect}'. Choose: citizen, star, tsugami, sinumerik")
        return simulate_swiss_multichannel(
            channel_programs,
            dialect=dial,  # type: ignore[arg-type]
            bar_diameter_mm=float(bar_diameter_mm),
            part_length_mm=float(part_length_mm),
            guide_bushing_enabled=bool(guide_bushing_enabled),
            guide_bushing_z_mm=float(guide_bushing_z_mm),
            max_stickout_mm=float(max_stickout_mm) if max_stickout_mm is not None else None,
            material=material,
            safety_clearance_mm=float(safety_clearance_mm),
        )

    # ------------------------------------------------------------------
    # 5-Axis Impeller / Blisk & Internal Curved Port Machining
    # ------------------------------------------------------------------
    def generate_impeller_5axis(
        self,
        spec: ImpellerSpec | dict[str, Any] | None = None,
    ) -> ImpellerMachiningResult:
        """Generate collision-free 5-axis impeller/blisk toolpath audited via Rust TriangleBvh."""
        from opencam.models.cldata import parse_strict_bool

        if isinstance(spec, ImpellerSpec):
            obj = spec.model_copy(
                update={"allow_draft": parse_strict_bool(spec.allow_draft, False, "allow_draft")}
            )
        else:
            obj = ImpellerSpec.model_validate(spec or {})
        return generate_impeller_blade_5axis(obj)

    def generate_port_5axis(
        self,
        spec: PortMachiningSpec | dict[str, Any] | None = None,
    ) -> PortMachiningResult:
        """Generate dual-end 5-axis curved internal port toolpath audited via Rust TriangleBvh."""
        from opencam.models.cldata import parse_strict_bool

        if isinstance(spec, PortMachiningSpec):
            obj = spec.model_copy(
                update={"allow_draft": parse_strict_bool(spec.allow_draft, False, "allow_draft")}
            )
        else:
            obj = PortMachiningSpec.model_validate(spec or {})
        return generate_port_machining_5axis(obj)

    # ------------------------------------------------------------------
    # Special Shop Strategies: 4X Wire EDM, 5X Laser/Plasma, Gear Skiving
    # ------------------------------------------------------------------
    def generate_wire_edm_4axis(
        self,
        spec: WireEdm4AxisSpec | dict[str, Any] | None = None,
    ) -> WireEdm4AxisResult:
        """Generate 4-axis XYUV Wire EDM synchronized path and Fanuc/AgieCharmilles/Mitsubishi/Sodick NC."""
        obj = spec if isinstance(spec, WireEdm4AxisSpec) else WireEdm4AxisSpec.model_validate(spec or {})
        return generate_wire_edm_4axis(obj)

    def simulate_wire_edm_3d(
        self,
        spec: WireEdm4AxisSpec | dict[str, Any] | None = None,
        *,
        cut_tabs: bool = False,
    ) -> dict[str, Any]:
        """Run full 4-axis XYUV Wire EDM 3D simulation: ruled surface cut, workpiece split & slug drop."""
        from opencam.cam.wire_edm import simulate_wire_edm_3d as _sim_edm_3d

        raw = dict(spec or {}) if isinstance(spec, dict) else spec
        eff_cut_tabs = self._coerce_bool(cut_tabs, False, "cut_tabs")
        if isinstance(raw, dict) and "cut_tabs" in raw:
            eff_cut_tabs = self._coerce_bool(raw.pop("cut_tabs"), eff_cut_tabs, "cut_tabs")
        obj = raw if isinstance(raw, WireEdm4AxisSpec) else WireEdm4AxisSpec.model_validate(raw or {})
        return _sim_edm_3d(obj, cut_tabs=eff_cut_tabs).model_dump()

    def generate_surface_comp_3d(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Generate 3D/5X surface finishing NC with 3D cutter radius compensation (G41.2/G42.2/CUT3DF/LN)."""
        from opencam.cam.five_axis_pro import FiveAxisProConfig, generate_flowline_5axis_toolpath
        from opencam.cam.mold_3d import (
            Mold3DConfig,
            generate_spiral_morph_finish_toolpath,
            generate_steep_and_shallow_toolpath,
        )
        from opencam.models.cldata import SetupToolpath
        from opencam.models.machines import get_machine_profile
        from opencam.postprocessors import get_postprocessor
        from opencam.postprocessors.iso_verifier import verify_iso6983
        from opencam.simulation.gcode_simulator import GCodeSimSpec, simulate_gcode_kinematic

        data = dict(payload or {})
        mode = str(data.get("mode") or "3d_spiral").strip().lower()
        if mode not in {"3d_spiral", "3d_steep_shallow", "5axis_flowline"}:
            raise ValueError(f"Unsupported mode '{mode}'. Choose: 3d_spiral, 3d_steep_shallow, 5axis_flowline")
        dialect = str(data.get("dialect") or "fanuc").strip().lower()
        if dialect not in {"fanuc", "haas", "sinumerik", "heidenhain"}:
            raise ValueError(f"Unsupported 3D surface compensation dialect '{dialect}'. Choose: fanuc, haas, sinumerik, heidenhain")
        comp_side = str(data.get("comp_3d_side") or "left").strip().lower()
        if comp_side not in {"left", "right"}:
            raise ValueError("comp_3d_side must be 'left' or 'right'")

        def _req_finite(val: Any, name: str, lo: float, hi: float) -> float:
            fval = float(val)
            if not math.isfinite(fval) or not (lo <= fval <= hi):
                raise ValueError(f"{name} must be a finite number in [{lo}, {hi}]")
            return fval

        tool_d = _req_finite(data.get("tool_diameter_mm", 10.0), "tool_diameter_mm", 0.5, 200.0)
        comp_r_raw = data.get("comp_3d_radius_mm")
        comp_r = (
            tool_d * 0.5
            if comp_r_raw is None
            else _req_finite(comp_r_raw, "comp_3d_radius_mm", 0.0, 100.0)
        )
        amp = _req_finite(data.get("surface_amplitude_mm", 8.0), "surface_amplitude_mm", -60.0, 60.0)
        feed = _req_finite(data.get("feed_mm_min", 1200.0), "feed_mm_min", 20.0, 30000.0)
        rpm = int(_req_finite(data.get("spindle_rpm", 9000), "spindle_rpm", 100.0, 60000.0))

        def _dome_z(x: float, y: float) -> float:
            return -2.0 - amp * (1.0 - math.cos(x / 22.0) * math.cos(y / 22.0)) * 0.5

        if mode == "5axis_flowline":
            def _param_dome(u: float, v: float) -> tuple[float, float, float]:
                px = -25.0 + 50.0 * u
                py = -20.0 + 40.0 * v
                return (px, py, _dome_z(px, py))

            u_steps = int(_req_finite(data.get("u_steps", 14), "u_steps", 2.0, 200.0))
            v_passes = int(_req_finite(data.get("v_passes", 4), "v_passes", 1.0, 100.0))
            cfg5 = FiveAxisProConfig(
                u_steps=u_steps,
                v_passes=v_passes,
                linear_feed_mm_min=feed,
                spindle_rpm=rpm,
                enable_3d_comp=True,
                comp_3d_side=comp_side,  # type: ignore[arg-type]
            )
            op_tp, _stats = generate_flowline_5axis_toolpath(_param_dome, cfg5)
            machine = get_machine_profile("haas_umc750_5axis")
        elif mode == "3d_steep_shallow":
            g_step = _req_finite(data.get("grid_step_mm", 5.5), "grid_step_mm", 0.5, 40.0)
            s_over = _req_finite(data.get("stepover_mm", 6.0), "stepover_mm", 0.5, 40.0)
            cfg3 = Mold3DConfig(
                x_min=-22.0,
                x_max=22.0,
                y_min=-18.0,
                y_max=18.0,
                grid_step_mm=g_step,
                stepover_mm=s_over,
                tool_radius_mm=tool_d * 0.5,
                feed_mm_min=feed,
                spindle_rpm=rpm,
                enable_3d_comp=True,
                comp_3d_side=comp_side,  # type: ignore[arg-type]
            )
            op_tp, _pts = generate_steep_and_shallow_toolpath(_dome_z, cfg3)
            machine = get_machine_profile("haas_vf2_mill")
        else:
            turns = int(_req_finite(data.get("turns", 3), "turns", 1.0, 80.0))
            pts_per_turn = int(_req_finite(data.get("points_per_turn", 16), "points_per_turn", 6.0, 240.0))
            cfg3 = Mold3DConfig(
                x_min=-22.0,
                x_max=22.0,
                y_min=-18.0,
                y_max=18.0,
                tool_radius_mm=tool_d * 0.5,
                feed_mm_min=feed,
                spindle_rpm=rpm,
                enable_3d_comp=True,
                comp_3d_side=comp_side,  # type: ignore[arg-type]
            )
            op_tp = generate_spiral_morph_finish_toolpath(
                _dome_z,
                cfg3,
                turns=turns,
                points_per_turn=pts_per_turn,
            )
            machine = get_machine_profile("haas_vf2_mill")

        setup_tp = SetupToolpath(
            setup_id="surface_comp_3d",
            setup_name=f"3D Surface Comp ({dialect.upper()})",
            program_number=5841,
            operations=[op_tp],
        )
        post = get_postprocessor(dialect)
        gcode = post.post_process(setup_tp, machine, wcs_code="G54")
        iso_rep = verify_iso6983(gcode, dialect=dialect)
        sim_comp = simulate_gcode_kinematic(
            GCodeSimSpec(
                gcode=gcode,
                dialect=dialect,  # type: ignore[arg-type]
                tool_diameter_mm=tool_d,
                comp_3d_radius_mm=comp_r,
                is_ball_end=True,
                run_tri_dexel=False,
            )
        )
        sim_zero = simulate_gcode_kinematic(
            GCodeSimSpec(
                gcode=gcode,
                dialect=dialect,  # type: ignore[arg-type]
                tool_diameter_mm=tool_d,
                comp_3d_radius_mm=0.0,
                is_ball_end=True,
                run_tri_dexel=False,
            )
        )
        shifts = [
            math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
            for a, b in zip(sim_comp.frames, sim_zero.frames)
            if a.comp_3d_active and a.motion != "rapid"
        ]
        normals_count = sum(1 for b in op_tp.blocks if b.surface_normal is not None)
        return {
            "mode": mode,
            "dialect": dialect,
            "comp_3d_side": comp_side,
            "tool_diameter_mm": tool_d,
            "comp_3d_radius_mm": comp_r,
            "surface_normals_count": normals_count,
            "comp_3d_used": sim_comp.comp_3d_used,
            "comp_3d_modes_detected": sim_comp.comp_3d_modes_detected,
            "cutter_comp_balanced": sim_comp.cutter_comp_balanced and iso_rep.cutter_comp_balanced,
            "compensated_frames": len(shifts),
            "mean_normal_shift_mm": round(sum(shifts) / len(shifts), 4) if shifts else 0.0,
            "max_normal_shift_mm": round(max(shifts), 4) if shifts else 0.0,
            "iso_valid": iso_rep.valid,
            "iso_cycles_detected": iso_rep.cycles_detected,
            "iso_errors": [f"L{i.line}: {i.message}" for i in iso_rep.issues if i.severity.lower() == "error"],
            "sim_valid": sim_comp.valid,
            "gcode": gcode,
        }

    def generate_laser_plasma_5axis(
        self,
        spec: LaserPlasma5AxisSpec | dict[str, Any] | None = None,
    ) -> LaserPlasma5AxisResult:
        """Generate 5-axis surface-normal Laser/Plasma cutting path with pierce & dynamic power modulation."""
        obj = spec if isinstance(spec, LaserPlasma5AxisSpec) else LaserPlasma5AxisSpec.model_validate(spec or {})
        return generate_laser_plasma_5axis(obj)

    def generate_gear_skiving(
        self,
        spec: GearSkivingSpec | dict[str, Any] | None = None,
    ) -> GearSkivingResult:
        """Generate GOST 13755-81 involute gear geometry and synchronized multi-pass Gear Skiving NC."""
        obj = spec if isinstance(spec, GearSkivingSpec) else GearSkivingSpec.model_validate(spec or {})
        return generate_gear_skiving(obj)

    # ------------------------------------------------------------------
    # Industrial Robotics CAM (6-8 Axis DH Kinematics, Reachability & Collision)
    # ------------------------------------------------------------------
    def list_robotics_catalog(
        self,
        *,
        brand: Optional[str] = None,
        controller: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """List industrial 6-axis robots from the parametric YAML catalog."""
        from opencam.robotics import list_robots

        return list_robots(brand=brand, controller=controller)

    def solve_robotics_kinematics(
        self,
        robot_key: str,
        poses: list[dict[str, Any]],
        *,
        external_axes: Optional[dict[str, Any]] = None,
        tool_length_mm: float = 140.0,
        optimize_redundancy: bool = True,
        avoid_singularities: bool = True,
        custom_robot: Optional[dict[str, Any]] = None,
        wrist_singularity_threshold_deg: float = 8.0,
    ) -> dict[str, Any]:
        """Solve 6-8X robot FK/IK trajectory with E1+E2 positioner, custom DH & damped singularity avoidance."""
        from opencam.robotics import (
            CustomRobotDHConfig,
            ExternalAxesConfig,
            RobotPose,
            plan_robot_joint_trajectory,
        )

        ext = ExternalAxesConfig.model_validate(external_axes) if external_axes else None
        pose_objs = [RobotPose.model_validate(p) for p in poses]
        custom_spec = CustomRobotDHConfig.model_validate(custom_robot).to_robot_spec() if custom_robot else None
        return plan_robot_joint_trajectory(
            robot_key,
            pose_objs,
            external_axes=ext,
            tool_length_mm=tool_length_mm,
            optimize_redundancy=optimize_redundancy,
            avoid_singularities=avoid_singularities,
            custom_robot=custom_spec,
            wrist_singularity_threshold_deg=wrist_singularity_threshold_deg,
        ).model_dump()

    def solve_robotics_custom_dh(
        self,
        custom_robot: dict[str, Any],
        poses: list[dict[str, Any]],
        *,
        external_axes: Optional[dict[str, Any]] = None,
        tool_length_mm: float = 140.0,
        tool_radius_mm: float = 24.0,
        obstacle_boxes: Optional[list[dict[str, Any]]] = None,
        optimize_redundancy: bool = True,
        avoid_singularities: bool = True,
        wrist_singularity_threshold_deg: float = 8.0,
        check_collisions: bool = True,
    ) -> dict[str, Any]:
        """Solve custom 6-8X DH kinematics (non-ortho / offset wrist + E1/E2 positioner) + Rust BVH audit."""
        from opencam.robotics import (
            CustomRobotDHConfig,
            ExternalAxesConfig,
            ObstacleBoxSpec,
            RobotPose,
            check_robot_trajectory_collisions,
            plan_robot_joint_trajectory,
        )

        if not math.isfinite(float(tool_radius_mm)) or float(tool_radius_mm) <= 0.0:
            raise ValueError("tool_radius_mm must be finite and > 0.")
        spec = CustomRobotDHConfig.model_validate(custom_robot).to_robot_spec()
        ext = ExternalAxesConfig.model_validate(external_axes) if external_axes else None
        pose_objs = [RobotPose.model_validate(p) for p in poses]
        traj = plan_robot_joint_trajectory(
            spec.key,
            pose_objs,
            external_axes=ext,
            tool_length_mm=tool_length_mm,
            optimize_redundancy=optimize_redundancy,
            avoid_singularities=avoid_singularities,
            custom_robot=spec,
            wrist_singularity_threshold_deg=wrist_singularity_threshold_deg,
        )
        col_rep = None
        if check_collisions and traj.waypoints:
            boxes = [ObstacleBoxSpec.model_validate(b) for b in (obstacle_boxes or [])]
            col_rep = check_robot_trajectory_collisions(
                spec.key,
                [w.joints_deg for w in traj.waypoints],
                e1_trajectory_mm=[w.e1_mm for w in traj.waypoints],
                external_axes=ext,
                tool_length_mm=tool_length_mm,
                tool_radius_mm=tool_radius_mm,
                obstacle_boxes=boxes,
                custom_robot=spec,
            ).model_dump()
        return {
            "robot_spec": spec.model_dump(),
            "trajectory": traj.model_dump(),
            "collisions": col_rep,
        }

    def compute_robotics_reachability(
        self,
        robot_key: str,
        *,
        center_mm: tuple[float, float, float] = (1100.0, 0.0, 650.0),
        span_mm: tuple[float, float, float] = (900.0, 900.0, 600.0),
        grid_counts: tuple[int, int, int] = (5, 5, 4),
        tool_orientation_deg: tuple[float, float, float] = (0.0, 180.0, 0.0),
        tool_length_mm: float = 140.0,
        external_axes: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Compute 3D workspace reachability and Yoshikawa manipulability map for a robot."""
        from opencam.robotics import ExternalAxesConfig, compute_reachability_map

        ext = ExternalAxesConfig.model_validate(external_axes) if external_axes else None
        return compute_reachability_map(
            robot_key,
            center_mm=center_mm,
            span_mm=span_mm,
            grid_counts=grid_counts,
            tool_orientation_deg=tool_orientation_deg,
            tool_length_mm=tool_length_mm,
            external_axes=ext,
        ).model_dump()

    def check_robotics_collisions(
        self,
        robot_key: str,
        joint_trajectory: list[list[float]],
        *,
        e1_trajectory_mm: Optional[list[float]] = None,
        external_axes: Optional[dict[str, Any]] = None,
        tool_length_mm: float = 140.0,
        tool_radius_mm: float = 24.0,
        obstacle_boxes: Optional[list[dict[str, Any]]] = None,
        check_self_collision: bool = True,
        custom_robot: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Audit robot link capsules against cell fixtures, E1+E2 positioner & self via native Rust TriangleBvh."""
        from opencam.robotics import (
            CustomRobotDHConfig,
            ExternalAxesConfig,
            ObstacleBoxSpec,
            check_robot_trajectory_collisions,
        )

        ext = ExternalAxesConfig.model_validate(external_axes) if external_axes else None
        boxes = [ObstacleBoxSpec.model_validate(b) for b in (obstacle_boxes or [])]
        custom_spec = CustomRobotDHConfig.model_validate(custom_robot).to_robot_spec() if custom_robot else None
        return check_robot_trajectory_collisions(
            robot_key,
            joint_trajectory,
            e1_trajectory_mm=e1_trajectory_mm,
            external_axes=ext,
            tool_length_mm=tool_length_mm,
            tool_radius_mm=tool_radius_mm,
            obstacle_boxes=boxes,
            check_self_collision=check_self_collision,
            custom_robot=custom_spec,
        ).model_dump()

    def plan_and_post_robotics(self, spec: dict[str, Any] | None = None) -> dict[str, Any]:
        """Plan 6-8X robotic strategy (milling/welding/WAAM/grinding/painting), check collisions, and post."""
        from opencam.robotics import RoboticsProcessSpec, plan_and_post_robotics

        obj = RoboticsProcessSpec.model_validate(spec or {})
        return plan_and_post_robotics(obj).model_dump()

    def plan_waam_thermal_and_overhang(self, spec: dict[str, Any] | None = None) -> dict[str, Any]:
        """Compute WAAM/DED interpass thermal history, automatic G04/WAIT cooling pauses & 5X overhang tilts."""
        from opencam.robotics import WaamThermalOverhangSpec, plan_waam_thermal_and_overhang

        obj = WaamThermalOverhangSpec.model_validate(spec or {})
        return plan_waam_thermal_and_overhang(obj).model_dump()

    def verify_robotics_program(
        self,
        code: str,
        dialect: str,
        *,
        secondary_files: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """Independently validate generated robot code (KRL, RAPID, Fanuc LS, INFORM, URScript)."""
        from opencam.robotics import verify_robot_program

        dial = dialect.strip().lower()
        if dial not in {"krl", "rapid", "fanuc_ls", "inform", "urscript"}:
            raise ValueError(f"Unsupported robot dialect '{dialect}'. Choose: krl, rapid, fanuc_ls, inform, urscript")
        return verify_robot_program(code, dial, secondary_files=secondary_files).model_dump()  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Built-in Parametric 2D/3D CAD Modeler (OpenCASCADE)
    # ------------------------------------------------------------------
    def list_cad_presets(self) -> list[dict[str, Any]]:
        """List built-in parametric 2D/3D CAD presets."""
        from opencam.cad import list_cad_presets

        return list_cad_presets()

    def build_cad_model(self, document: dict[str, Any] | None = None, *, preset_key: Optional[str] = None) -> dict[str, Any]:
        """Evaluate parametric 2D sketches and 3D OpenCASCADE feature tree into a solid mesh & metrics."""
        from opencam.cad import CadDocument, build_cad_document, get_cad_presets

        if preset_key and not document:
            presets = get_cad_presets()
            if preset_key not in presets:
                raise KeyError(f"Unknown CAD preset '{preset_key}'. Available: {', '.join(sorted(presets))}")
            doc = presets[preset_key]
        else:
            doc = CadDocument.model_validate(document or get_cad_presets()["flange_bracket"].model_dump())
        return build_cad_document(doc).model_dump()

    def export_cad_model(
        self,
        document: dict[str, Any] | None = None,
        *,
        preset_key: Optional[str] = None,
        fmt: str = "step",
    ) -> dict[str, Any]:
        """Build parametric CAD document and export STEP, IGES, or STL content + file path."""
        from opencam.cad import CadDocument, build_cad_shape, export_cad_shape, get_cad_presets

        if preset_key and not document:
            presets = get_cad_presets()
            if preset_key not in presets:
                raise KeyError(f"Unknown CAD preset '{preset_key}'")
            doc = presets[preset_key]
        else:
            doc = CadDocument.model_validate(document or get_cad_presets()["flange_bracket"].model_dump())

        shape, res = build_cad_shape(doc)
        if shape is None or not res.valid:
            raise ValueError(f"CAD build failed: {'; '.join(res.errors)}")
        f_norm = fmt.strip().lower()
        if f_norm not in {"step", "iges", "stl"}:
            raise ValueError(f"Unsupported CAD export format '{fmt}'. Choose: step, iges, stl")
        ext_map = {"step": ".step", "iges": ".iges", "stl": ".stl"}
        out_path = self.workspace_dir / f"cad_{uuid.uuid4().hex[:8]}{ext_map[f_norm]}"
        export_cad_shape(shape, out_path, fmt=f_norm)  # type: ignore[arg-type]
        content = out_path.read_text(encoding="utf-8", errors="replace")
        return {
            "format": f_norm,
            "filename": out_path.name,
            "file_path": str(out_path),
            "bytes": out_path.stat().st_size,
            "content": content,
            "build": res.model_dump(exclude={"mesh_vertices", "mesh_indices"}),
        }

    def cad_to_cam_project(
        self,
        document: dict[str, Any] | None = None,
        *,
        preset_key: Optional[str] = None,
        machine_key: str = "auto",
        postprocessor: Optional[str] = None,
        material: str = "steel_45",
        auto_calculate: bool = True,
    ) -> dict[str, Any]:
        """One-click CAD -> CAM bridge: build OpenCASCADE B-Rep, export STEP, import, AFR, plan & calculate."""
        exp = self.export_cad_model(document, preset_key=preset_key, fmt="step")
        imp = self.import_part(exp["file_path"])
        planned = self.plan_operations(
            imp.part_id,
            machine_key=machine_key,
            postprocessor=postprocessor,
        )
        if material and planned.project_id in self._projects:
            for st in self._projects[planned.project_id].project.setups:
                st.stock.material = material
        calc_summary: Optional[dict[str, Any]] = None
        if auto_calculate:
            calc_summary = self.generate_toolpath(planned.project_id).model_dump()
        return {
            "part_id": imp.part_id,
            "project_id": planned.project_id,
            "step_file": exp["file_path"],
            "cad_build": exp["build"],
            "analysis": imp.analysis.model_dump(),
            "project": planned.project.model_dump(),
            "calculation": calc_summary,
        }

    # ------------------------------------------------------------------
    # Cutting Physics Engine (Kienzle / Tool Deflection / Altintas SLD / Constant Load)
    # ------------------------------------------------------------------
    def analyze_cutting_physics(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Compute Kienzle forces/power, cantilever tool deflection, and Altintas SLD stability lobes."""
        from opencam.cam.cutting_physics import CuttingPhysicsSpec, analyze_cutting_physics

        spec = CuttingPhysicsSpec.model_validate(payload or {})
        return analyze_cutting_physics(spec).model_dump()

    def optimize_cutting_load(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run iMachining / VoluMill constant-load feedrate optimization across engagement segments."""
        from opencam.cam.cutting_physics import LoadOptimizationSpec, optimize_feed_constant_load

        req = LoadOptimizationSpec.model_validate(payload or {})
        return optimize_feed_constant_load(req).model_dump()

    # ------------------------------------------------------------------
    # CNC Probing (Renishaw / Sinumerik / Heidenhain / Blum / Balt-System)
    # ------------------------------------------------------------------
    def list_probing_systems(self) -> list[dict[str, Any]]:
        """List supported CNC touch-probe systems and available WCS auto-alignment cycles."""
        from opencam.cam.probing import list_probing_systems

        return [s.model_dump() for s in list_probing_systems()]

    def generate_probing_program(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Generate and independently verify a CNC probing & G54-G59 WCS auto-alignment program."""
        from opencam.cam.probing import ProbingProgramSpec, generate_probing_program

        spec = ProbingProgramSpec.model_validate(payload or {})
        return generate_probing_program(spec).model_dump()

    # ------------------------------------------------------------------
    # 2D True-Shape Polygonal Nesting (NFP / Clipper2)
    # ------------------------------------------------------------------
    def run_true_shape_nesting(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run 2D true-shape NFP/Clipper2 polygonal nesting with micro-tabs and verified laser/milling NC."""
        from opencam.cam.true_shape_nesting import TrueShapeNestingSpec, run_true_shape_nesting

        spec = TrueShapeNestingSpec.model_validate(payload or {})
        return run_true_shape_nesting(spec).model_dump()

    # ------------------------------------------------------------------
    # G-code-Driven 9-Controller Kinematic Simulator + Fanuc Macro B + 5X Tri-Dexel IPW
    # ------------------------------------------------------------------
    def expand_gcode_macro_b(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Expand Fanuc Macro B expressions (#100..#531, IF/GOTO/THEN, WHILE/DO/END, G65) into plain ISO G-code."""
        from opencam.simulation.gcode_simulator import expand_macro_b

        data = payload or {}
        gcode = str(data.get("gcode") or "")
        raw_vars = data.get("initial_variables") or data.get("initial_vars") or {}
        init_vars = {int(str(k).lstrip("#")): float(v) for k, v in raw_vars.items()} if isinstance(raw_vars, dict) else None
        max_blocks = int(data.get("max_expanded_blocks") or data.get("max_steps") or 12_000)
        return expand_macro_b(gcode, initial_variables=init_vars, max_expanded_blocks=max_blocks).model_dump()

    def simulate_gcode_kinematic(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run G-code-driven kinematic & 5X Tri-Dexel IPW simulation across all 9 CNC controllers."""
        from opencam.simulation.gcode_simulator import GCodeSimSpec, simulate_gcode_kinematic

        spec = GCodeSimSpec.model_validate(payload or {})
        return simulate_gcode_kinematic(spec).model_dump()

    # ------------------------------------------------------------------
    # HSM Adaptive Clearing (Kienzle) & Multistage 3D IPW Rest Machining
    # ------------------------------------------------------------------
    def generate_adaptive_clearing(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Generate constant-engagement Adaptive Clearing (<=45-60 deg) coupled with Kienzle physics."""
        from opencam.cam.adaptive_rest import (
            AdaptiveClearingSpec,
            generate_adaptive_clearing_kienzle,
        )

        spec = AdaptiveClearingSpec.model_validate(payload or {})
        return generate_adaptive_clearing_kienzle(spec).model_dump()

    def generate_multistage_ipw_rest(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Generate progressive multi-tool IPW rest machining (D20->D10->D4) with Rust Tri-Dexel IPW."""
        from opencam.cam.adaptive_rest import MultistageIpwRestSpec, generate_multistage_ipw_rest

        spec = MultistageIpwRestSpec.model_validate(payload or {})
        return generate_multistage_ipw_rest(spec).model_dump()

    # ------------------------------------------------------------------
    # STEP Doctor (OpenCASCADE B-Rep Healing) & 2D Projections (DXF / SVG)
    # ------------------------------------------------------------------
    def _resolve_step_source_for_doctor(self, data: dict[str, Any]) -> tuple[Path, str]:
        """Resolve a STEP file path from file_path, part_id, raw step_content, or CAD preset_key."""
        if data.get("file_path"):
            p = Path(str(data["file_path"]))
            return p, str(data.get("part_name") or p.stem)
        if data.get("part_id"):
            pid = str(data["part_id"])
            if pid not in self._parts:
                raise KeyError(f"Unknown part_id '{pid}'")
            ps = self._parts[pid]
            ps_path = Path(str(getattr(ps, "file_path", None) or ps.loaded.path))
            return ps_path, str(data.get("part_name") or ps_path.stem)
        if data.get("step_content"):
            tmp_p = self.workspace_dir / f"step_doctor_in_{uuid.uuid4().hex[:8]}.step"
            tmp_p.write_text(str(data["step_content"]), encoding="utf-8")
            return tmp_p, str(data.get("part_name") or "uploaded_part")
        # Default fallback: build a built-in CAD preset to STEP
        preset_key = str(data.get("preset_key") or "flange_bracket")
        exp = self.export_cad_model(None, preset_key=preset_key, fmt="step")
        return Path(exp["file_path"]), str(data.get("part_name") or preset_key)

    def run_step_doctor(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Diagnose and heal a STEP B-Rep model via OpenCASCADE ShapeFix_Shape & BRepBuilderAPI_Sewing."""
        from opencam.cad.step_doctor import diagnose_and_heal_step

        data = payload or {}
        src_path, _ = self._resolve_step_source_for_doctor(data)
        out_dir = self.workspace_dir / "step_doctor"
        unify = bool(data.get("unify_same_domain", False))
        return diagnose_and_heal_step(src_path, output_dir=out_dir, unify_same_domain=unify).model_dump()

    def export_2d_projections(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Generate ESKD 3-view 2D engineering projections with dimensions in SVG and DXF."""
        from opencam.cad.step_doctor import export_2d_projections_dxf_svg

        data = payload or {}
        src_path, pname = self._resolve_step_source_for_doctor(data)
        out_dir = self.workspace_dir / "drawings_2d"
        return export_2d_projections_dxf_svg(step_path=src_path, part_name=pname, output_dir=out_dir).model_dump()

    # ------------------------------------------------------------------
    # CIMCO Edit / VERICUT Light Mode (9-Controller Backplot, Telemetry & Diff)
    # ------------------------------------------------------------------
    def cimco_inspect_nc(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Inspect and 3D-backplot any external NC file (.nc/.tap/.mpf/.h) with live telemetry."""
        from opencam.simulation.cimco_light import CimcoInspectSpec, inspect_external_nc

        spec = CimcoInspectSpec.model_validate(payload or {})
        return inspect_external_nc(spec).model_dump()

    def cimco_import_nc_file(
        self,
        file_path: str | Path,
        *,
        dialect: str = "auto",
        material_key: str = "steel_45",
        tool_diameter_mm: float = 10.0,
        run_tri_dexel: bool = True,
    ) -> dict[str, Any]:
        """Load an external .nc/.tap/.mpf/.h file from disk and run CIMCO Light inspection."""
        p = Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"NC file not found: {p}")
        text = p.read_text(encoding="utf-8", errors="replace")
        return self.cimco_inspect_nc(
            {
                "gcode": text,
                "filename": p.name,
                "dialect": dialect,
                "material_key": material_key,
                "tool_diameter_mm": tool_diameter_mm,
                "run_tri_dexel": run_tri_dexel,
            }
        )

    def cimco_diff_nc(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Compare two NC programs across text, cycle time, spindle power, and 3D trajectory deviation."""
        from opencam.simulation.cimco_light import CimcoDiffSpec, diff_nc_programs

        spec = CimcoDiffSpec.model_validate(payload or {})
        return diff_nc_programs(spec).model_dump()

    def cimco_live_edit_nc(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Re-evaluate manually edited G-code with instant backplot, ISO audit, Tri-Dexel collisions & deltas."""
        from opencam.simulation.cimco_light import CimcoLiveEditSpec, live_edit_nc

        spec = CimcoLiveEditSpec.model_validate(payload or {})
        return live_edit_nc(spec).model_dump()

    # ------------------------------------------------------------------
    # ISO-1832 Indexable Inserts, 3D Holders & Rust Collision Verification
    # ------------------------------------------------------------------
    def get_iso1832_catalog(
        self,
        *,
        iso_group: Optional[str] = None,
        interface_type: Optional[str] = None,
        operation_kind: Optional[str] = None,
        query: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return ISO-1832 inserts and 3D holders (BT40/HSK-A63/VDI40/CAPTO C6) with optional filtering."""
        from opencam.models.iso1832_tooling import (
            get_iso1832_catalog_summary,
            list_3d_holders,
            list_iso1832_inserts,
        )

        summary = get_iso1832_catalog_summary()
        if any(v is not None and str(v).strip() != "" for v in (iso_group, interface_type, operation_kind, query)):
            summary["inserts"] = list_iso1832_inserts(
                iso_group=iso_group, operation_kind=operation_kind, query=query
            )
            summary["holders"] = list_3d_holders(
                interface_type=interface_type, operation_kind=operation_kind, query=query
            )
            summary["insert_count"] = len(summary["inserts"])
            summary["holder_count"] = len(summary["holders"])
        return summary

    def recommend_iso1832_tooling(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Auto-select optimal ISO-1832 insert, 3D holder, and GOST cutting regime via Kienzle physics."""
        from opencam.models.iso1832_tooling import Iso1832RecommendSpec, recommend_iso1832_tooling

        spec = Iso1832RecommendSpec.model_validate(payload or {})
        return recommend_iso1832_tooling(spec).model_dump()

    def check_iso1832_holder_collision(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Verify 3D holder assembly (BT40/HSK-A63/VDI40/CAPTO C6) inside Rust MachineCollisionTree."""
        from opencam.models.iso1832_tooling import (
            HolderCollisionCheckSpec,
            check_holder_assembly_collision,
        )

        spec = HolderCollisionCheckSpec.model_validate(payload or {})
        return check_holder_assembly_collision(spec).model_dump()

    def export_iso1832_toolset(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Export ISO-1832 tool assemblies to .tools.json or .csv."""
        from opencam.models.iso1832_tooling import Iso1832ToolsetItem, export_iso1832_toolset

        data = payload or {}
        fmt = str(data.get("format", "tools_json")).strip().lower()
        if fmt not in {"tools_json", "csv"}:
            raise ValueError(f"Unsupported export format '{fmt}'. Expected 'tools_json' or 'csv'.")
        raw_items = data.get("items") or []
        items = [Iso1832ToolsetItem.model_validate(x) for x in raw_items]
        return export_iso1832_toolset(items, fmt=fmt)

    def import_iso1832_toolset(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Import and validate .tools.json or .csv ISO-1832 tool assemblies."""
        from opencam.models.iso1832_tooling import import_iso1832_toolset

        data = payload or {}
        content = str(data.get("content", ""))
        fmt = str(data.get("format", "auto")).strip().lower()
        if fmt not in {"auto", "tools_json", "csv"}:
            raise ValueError(f"Unsupported import format '{fmt}'. Expected 'auto', 'tools_json', or 'csv'.")
        return import_iso1832_toolset(content, fmt=fmt)

    # ------------------------------------------------------------------
    # 10 Built-in End-to-End Tutorial Projects
    # ------------------------------------------------------------------
    def list_tutorials(self, *, category: Optional[str] = None) -> dict[str, Any]:
        """List all 10 built-in end-to-end OpenCAM tutorial projects."""
        from opencam.tutorials.catalog import list_tutorials

        items = list_tutorials(category=category)
        return {"count": len(items), "tutorials": items}

    def run_tutorial(self, tutorial_id: str) -> dict[str, Any]:
        """Run one of the 10 built-in end-to-end tutorial projects through the live pipeline."""
        from opencam.tutorials.catalog import run_tutorial

        return run_tutorial(self, tutorial_id).model_dump()

    # ------------------------------------------------------------------
    # Manual Shop-Floor 3D Editing: Entry Point Drag, Keep-Out Clamps & G54->G55 IPW Transfer
    # ------------------------------------------------------------------
    def set_operation_entry_point(
        self,
        project_id: str,
        setup_id: str,
        op_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Save user-dragged 3D entry point on an operation and recalculate toolpath & G-code."""
        from opencam.cam.shopfloor_edit import EntryPointEditSpec

        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found")
        op = next((o for o in setup.operations if o.id == op_id), None)
        if op is None:
            raise KeyError(f"Operation '{op_id}' not found in setup '{setup_id}'")

        data_ep = dict(payload or {})
        allow_draft = self._coerce_bool(data_ep.pop("allow_draft", None), False, "allow_draft", strict=True)
        spec = EntryPointEditSpec.model_validate(data_ep)
        min_safe_z = self._compute_setup_min_safe_z(sess, setup)
        if spec.safe_z is not None and float(spec.safe_z) < min_safe_z - 1e-6:
            raise ValueError(
                f"Unsafe entry safe_z={float(spec.safe_z):.3f} mm is below required clearance {min_safe_z:.3f} mm"
            )
        op.params["manual_entry_point"] = spec.model_dump()
        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        sim_resp = self.simulate(project_id, setup_id=setup_id, include_mesh=False)
        post_resp = self.postprocess(project_id, setup_id=setup_id, allow_draft=allow_draft)
        st_res = post_resp.setups[0] if post_resp.setups else None
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "operation_id": op_id,
            "entry_point": [spec.entry_x, spec.entry_y, spec.entry_z],
            "lead_mode": spec.lead_mode,
            "release_gate": post_resp.release_gate,
            "release_gate_reasons": post_resp.release_gate_reasons,
            "gcode_blocked": bool(st_res.gcode_blocked) if st_res is not None else (post_resp.release_gate != "PASS"),
            "draft_preview": bool(allow_draft and post_resp.release_gate != "PASS"),
            "toolpath": tp_resp.model_dump(),
            "simulation": sim_resp.model_dump(),
            "gcode": st_res.gcode if st_res is not None else "",
        }

    def list_keep_out_zones(self, project_id: str, setup_id: str) -> dict[str, Any]:
        """List all 3D clamp/vise keep-out volumes configured for a setup."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if not any(s.id == setup_id for s in sess.project.setups):
            raise KeyError(f"Setup '{setup_id}' not found")
        zones_map = sess.project.metadata.get("keep_out_zones") or {}
        zones = list(zones_map.get(setup_id) or [])
        return {"project_id": project_id, "setup_id": setup_id, "count": len(zones), "zones": zones}

    def upsert_keep_out_zone(
        self,
        project_id: str,
        setup_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Create/update a 3D clamp/vise keep-out volume and recalculate toolpath with auto-avoidance."""
        from opencam.cam.shopfloor_edit import KeepOutZoneSpec

        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found")

        data_ko = dict(payload or {})
        allow_draft = self._coerce_bool(data_ko.pop("allow_draft", None), False, "allow_draft", strict=True)
        zone = KeepOutZoneSpec.model_validate(data_ko)
        zones_map = dict(sess.project.metadata.get("keep_out_zones") or {})
        cur_list = [z for z in (zones_map.get(setup_id) or []) if str(z.get("id")) != zone.id]
        cur_list.append(zone.model_dump())
        zones_map[setup_id] = cur_list
        sess.project.metadata["keep_out_zones"] = zones_map

        # Sync keep-out volumes into setup.fixture_boxes for Rust BVH verification
        existing_fx = [f for f in (setup.fixture_boxes or []) if not str(f.get("name", "")).startswith("keepout_")]
        for z in cur_list:
            if z.get("enabled", True):
                existing_fx.append({"name": f"keepout_{z['id']}", "bmin": list(z["bmin"]), "bmax": list(z["bmax"])})
        setup.fixture_boxes = existing_fx

        tp_resp = self.generate_toolpath(project_id, setup_id=setup_id)
        post_resp = self.postprocess(project_id, setup_id=setup_id, allow_draft=allow_draft)
        st_res = post_resp.setups[0] if post_resp.setups else None
        rep = ((sess.project.metadata.get("shopfloor_overrides_last") or {}).get("keep_out_reports") or {}).get(setup_id, {})
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "zone": zone.model_dump(),
            "zones": cur_list,
            "release_gate": post_resp.release_gate,
            "release_gate_reasons": post_resp.release_gate_reasons,
            "gcode_blocked": bool(st_res.gcode_blocked) if st_res is not None else (post_resp.release_gate != "PASS"),
            "draft_preview": bool(allow_draft and post_resp.release_gate != "PASS"),
            "avoidance_report": rep,
            "toolpath": tp_resp.model_dump(),
            "gcode": st_res.gcode if st_res is not None else "",
        }

    def delete_keep_out_zone(self, project_id: str, setup_id: str, zone_id: str) -> dict[str, Any]:
        """Remove a 3D keep-out zone and recalculate setup toolpath."""
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found")

        zones_map = dict(sess.project.metadata.get("keep_out_zones") or {})
        before = list(zones_map.get(setup_id) or [])
        after = [z for z in before if str(z.get("id")) != zone_id]
        zones_map[setup_id] = after
        sess.project.metadata["keep_out_zones"] = zones_map
        setup.fixture_boxes = [f for f in (setup.fixture_boxes or []) if f.get("name") != f"keepout_{zone_id}"]

        self.generate_toolpath(project_id, setup_id=setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "deleted": len(after) < len(before),
            "zones": after,
        }

    def transfer_ipw_g54_to_g55(self, project_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Transfer real 3D Rust Tri-Dexel IPW from Setup 1 (G54) to Setup 2 (G55) across 180-deg part flip."""
        from opencam.cam.shopfloor_edit import IpwTransferSpec, compute_ipw_transfer_g54_to_g55

        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        if not sess.project.setups:
            raise ValueError("Project has no setups for IPW transfer")

        spec = IpwTransferSpec.model_validate(payload or {})
        src_setup = next((s for s in sess.project.setups if s.id == spec.source_setup_id), None)
        if src_setup is None:
            src_setup = sess.project.setups[0]
            spec.source_setup_id = src_setup.id
            if spec.target_setup_id == src_setup.id:
                spec.target_setup_id = f"{src_setup.id}_flip"

        if src_setup.id not in sess.toolpaths:
            self.generate_toolpath(project_id, setup_id=src_setup.id)

        # Ensure target Setup 2 (G55) exists so flipped IPW carry-over is attached to a real setup
        tgt_setup = next((s for s in sess.project.setups if s.id == spec.target_setup_id), None)
        if tgt_setup is None:
            tgt_setup = src_setup.model_copy(deep=True)
            tgt_setup.id = spec.target_setup_id
            tgt_setup.name = f"Установ 2 ({spec.target_wcs} переворот {spec.flip_axis})"
            tgt_setup.wcs.code = spec.target_wcs
            tgt_setup.wcs.flipped = not src_setup.wcs.flipped
            tgt_setup.program_number = int(src_setup.program_number) + 1
            sess.project.setups.append(tgt_setup)
        else:
            tgt_setup.wcs.code = spec.target_wcs
            tgt_setup.wcs.flipped = not src_setup.wcs.flipped

        tool_diams = {int(t.number): float(t.diameter) for t in sess.project.tools}
        result = compute_ipw_transfer_g54_to_g55(
            src_setup,
            sess.toolpaths[src_setup.id],
            spec,
            tool_diameters_by_number=tool_diams,
        )
        sess.project.metadata["ipw_transfer_g54_g55"] = result
        return {"project_id": project_id, "setup_count": len(sess.project.setups), **result}

    def apply_hole_caps(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Detect internal cylindrical holes in a STEP file and create technological caps for 3D milling."""
        from opencam.cad.step_doctor import detect_and_cap_holes_step

        data = payload or {}
        step_path_raw = str(data.get("step_path") or "").strip()
        from_project = False
        if not step_path_raw:
            project_id = str(data.get("project_id") or "").strip()
            if project_id:
                if project_id not in self._projects:
                    raise KeyError(f"Unknown project_id '{project_id}'")
                sess = self._projects[project_id]
                if sess.part_id and sess.part_id in self._parts:
                    step_path_raw = str(self._parts[sess.part_id].loaded.path)
                    from_project = True
                if not step_path_raw:
                    cand = sess.project.part_file or getattr(sess.project, "step_path", "") or ""
                    if cand:
                        step_path_raw = str(cand)
                        from_project = True
        if not step_path_raw:
            raise ValueError("Provide step_path or a project_id with an attached STEP model.")

        if any(ch in step_path_raw for ch in ("\x00", "\r", "\n")):
            raise ValueError("Invalid control characters in step_path.")
        raw_p = Path(step_path_raw)
        if not from_project and ".." in raw_p.parts:
            raise ValueError("Path traversal '..' is not permitted in step_path.")
        if raw_p.suffix.lower() not in {".step", ".stp"}:
            raise ValueError("Only .step or .stp files are supported for hole capping.")

        ws_root = self.workspace_dir.resolve()
        if not raw_p.is_absolute():
            step_p = (ws_root / raw_p).resolve()
            if not step_p.is_relative_to(ws_root):
                raise ValueError("Relative step_path escapes workspace directory.")
        else:
            step_p = raw_p.resolve()
        if not step_p.is_file():
            raise FileNotFoundError(f"STEP file not found: {step_p.name}")

        axis_filter = str(data.get("axis_filter") or "all").strip().lower()
        if axis_filter not in {"all", "z_only"}:
            raise ValueError(f"Invalid axis_filter '{axis_filter}'; expected 'all' or 'z_only'.")

        def _num(key: str, default: float) -> float:
            raw_v = data.get(key)
            val = default if raw_v is None else float(raw_v)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite parameter '{key}'")
            return val

        min_d = _num("min_hole_diameter_mm", 1.0)
        max_d = _num("max_hole_diameter_mm", 80.0)
        cap_t = _num("cap_thickness_mm", 0.5)
        rec = _num("recess_mm", 0.02)

        out_p: Optional[Path] = None
        if data.get("export_capped_step", True):
            out_dir = ws_root / "hole_caps"
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", step_p.stem).strip("._") or "part"
            out_p = out_dir / f"{safe_stem}_capped.step"

        res = detect_and_cap_holes_step(
            step_p,
            output_path=out_p,
            min_hole_diameter_mm=min_d,
            max_hole_diameter_mm=max_d,
            cap_thickness_mm=cap_t,
            axis_filter=axis_filter,  # type: ignore[arg-type]
            recess_mm=rec,
        )
        return res.model_dump()

    def run_5axis_tilt_rewind(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run 5-axis collision-free auto-tilt and A/B/C rotary-limit rewind & retract on an operation."""
        from opencam.cam.five_axis import (
            ToolAxisOptimizationConfig,
            auto_tilt_and_rewind_5axis,
        )
        from opencam.models.machines import get_machine_profile
        from opencam.models.tools import ToolCategory, ToolSpec

        data = payload or {}
        project_id = str(data.get("project_id") or "").strip()
        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup_id = str(data.get("setup_id") or (sess.project.setups[0].id if sess.project.setups else ""))
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Unknown setup_id '{setup_id}'")
        if setup.id not in sess.toolpaths:
            self.generate_toolpath(project_id, setup_id=setup.id)
        stp = sess.toolpaths[setup.id]
        op_id = str(data.get("operation_id") or (stp.operations[0].operation_id if stp.operations else ""))
        op_idx = next((i for i, o in enumerate(stp.operations) if o.operation_id == op_id), None)
        if op_idx is None:
            raise KeyError(f"Unknown operation_id '{op_id}'")
        op_tp = stp.operations[op_idx]
        tool = next(
            (t for t in sess.project.tools if t.id == op_tp.tool_id),
            next((t for t in sess.project.tools if t.number == op_tp.tool_number), None),
        )
        if tool is None:
            tool = (
                sess.project.tools[0]
                if sess.project.tools
                else ToolSpec(id="t_default", number=1, offset=1, name="Endmill D10", category=ToolCategory.ENDMILL)
            )
        machine = get_machine_profile(sess.project.machine_key)
        part_mesh = (
            self._parts[sess.part_id].loaded.mesh
            if (sess.part_id and sess.part_id in self._parts)
            else None
        )

        def _opt_num(key: str, default: float) -> float:
            raw_v = data.get(key)
            return default if raw_v is None else float(raw_v)

        cfg = ToolAxisOptimizationConfig(
            max_tilt_change_deg=_opt_num("max_tilt_change_deg", 60.0),
            max_step_deg=_opt_num("max_step_deg", 12.0),
            safety_margin_mm=_opt_num("safety_margin_mm", 0.75),
            enable_rewind_retract=self._coerce_bool(
                data.get("enable_rewind_retract"), True, "enable_rewind_retract"
            ),
            rewind_retract_distance_mm=_opt_num("rewind_retract_distance_mm", 15.0),
            rewind_clearance_z_mm=_opt_num("rewind_clearance_z_mm", 10.0),
            max_rotary_jump_deg=_opt_num("max_rotary_jump_deg", 90.0),
        )
        opt_tp, rep = auto_tilt_and_rewind_5axis(
            op_tp, setup, tool, machine, part_mesh=part_mesh, config=cfg
        )
        stp.operations[op_idx] = opt_tp
        self._invalidate_setup_verification_cache(sess, setup.id)
        return {
            "project_id": project_id,
            "setup_id": setup.id,
            "operation_id": op_id,
            "blocks_after": len(opt_tp.blocks),
            "report": rep.model_dump(),
        }

    def check_boring_bar(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate boring bar shank clearance, retract space, and L/D chatter ratio inside a bore."""
        from opencam.cam.turning import check_boring_bar_clearance
        from opencam.models.tools import ToolCategory, ToolSpec

        data = payload or {}

        def _fval(key: str, default: float) -> float:
            raw_v = data.get(key)
            val = default if raw_v is None else float(raw_v)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite parameter '{key}'")
            return val

        tool_diam = _fval("tool_diameter_mm", 12.0)
        if tool_diam <= 0.0:
            raise ValueError("tool_diameter_mm must be > 0")
        overhang_opt = float(data["overhang_mm"]) if data.get("overhang_mm") is not None else None
        if overhang_opt is not None and (not math.isfinite(overhang_opt) or overhang_opt <= 0.0):
            raise ValueError("overhang_mm must be finite and > 0")
        shank_opt = float(data["shank_diameter_mm"]) if data.get("shank_diameter_mm") is not None else None
        if shank_opt is not None and (not math.isfinite(shank_opt) or shank_opt <= 0.0):
            raise ValueError("shank_diameter_mm must be finite and > 0")

        tool = ToolSpec(
            id=str(data.get("tool_id") or "boring_bar_check"),
            number=int(1 if data.get("tool_number") is None else data.get("tool_number")),
            offset=int(1 if data.get("tool_offset") is None else data.get("tool_offset")),
            name=str(data.get("tool_name") or "Расточной резец"),
            category=ToolCategory.BORING,
            diameter=tool_diam,
            flute_length=overhang_opt if overhang_opt is not None else 35.0,
        )
        return check_boring_bar_clearance(
            tool,
            min_bore_diameter_mm=_fval("min_bore_diameter_mm", 18.0),
            bore_depth_mm=_fval("bore_depth_mm", 25.0),
            shank_diameter_mm=shank_opt,
            overhang_mm=overhang_opt,
            min_radial_clearance_mm=_fval("min_radial_clearance_mm", 0.75),
            max_ld_ratio=_fval("max_ld_ratio", 5.0),
            retract_radial_mm=_fval("retract_radial_mm", 0.5),
        )

    def trim_operation_toolpath_segments(
        self,
        project_id: str,
        setup_id: str,
        op_id: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Manually trim/remove selected toolpath segments from an operation with safe rapid reconnects."""
        from opencam.cam.shopfloor_edit import ToolpathTrimSpec, trim_toolpath_segments

        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Unknown setup_id '{setup_id}'")
        if setup.id not in sess.toolpaths:
            self.generate_toolpath(project_id, setup_id=setup.id)
        stp = sess.toolpaths[setup.id]
        op_idx = next((i for i, o in enumerate(stp.operations) if o.operation_id == op_id), None)
        if op_idx is None:
            raise KeyError(f"Unknown operation_id '{op_id}'")

        spec = ToolpathTrimSpec.model_validate(payload or {})
        min_safe_z = self._compute_setup_min_safe_z(sess, setup)
        fallback_z = max(35.0, float(setup.stock.height) + 15.0, min_safe_z + 10.0)
        trimmed, stats = trim_toolpath_segments(
            stp.operations[op_idx],
            spec,
            fallback_safe_z=fallback_z,
            min_safe_z=min_safe_z,
        )
        stp.operations[op_idx] = trimmed

        # Persist trim edit in project operation params so save_project() & generate_toolpath() retain it
        op_spec = next((o for o in setup.operations if o.id == op_id), None)
        if op_spec is not None:
            saved_trims = op_spec.params.get("trim_specs")
            if not isinstance(saved_trims, list):
                saved_trims = []
            saved_trims.append(spec.model_dump())
            op_spec.params["trim_specs"] = saved_trims

        # Invalidate all stale derived simulation, fixture-collision & G-code caches for this setup
        self._invalidate_setup_verification_cache(sess, setup_id)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "operation_id": op_id,
            **stats,
        }

    # ------------------------------------------------------------------
    # Multi-STEP 3D Fixture Assembly Builder, Snapping & Collision Guard
    # ------------------------------------------------------------------
    def list_fixture_presets(self) -> list[dict[str, Any]]:
        """List built-in industrial workholding presets (vise, jaws, 3-jaw chuck, strap clamps, jig plate)."""
        from opencam.models.fixture_assembly import list_fixture_presets

        return list_fixture_presets()

    def _ensure_setup_fixture_assembly(self, project_id: str, setup_id: str) -> tuple[Any, Any, Any]:
        from opencam.models.fixture_assembly import FixtureAssemblySpec

        if project_id not in self._projects:
            raise KeyError(f"Unknown project_id '{project_id}'")
        sess = self._projects[project_id]
        setup = next((s for s in sess.project.setups if s.id == setup_id), None)
        if setup is None:
            raise KeyError(f"Setup '{setup_id}' not found in project '{project_id}'")
        if setup.fixture_assembly is None:
            table_z = 0.0
            if sess.part_id and sess.part_id in self._parts:
                table_z = round(float(self._parts[sess.part_id].loaded.bbox_min[2]), 3)
            setup.fixture_assembly = FixtureAssemblySpec(setup_id=setup_id, table_z_mm=table_z, components=[])
        return sess, setup, setup.fixture_assembly

    def _compute_setup_min_safe_z(self, sess: _ProjectSession, setup: Any) -> float:
        """Compute minimum safe Z clearance above workpiece/stock and active fixtures for trim bridges."""
        from opencam.models.project import StockKind

        face_allow = float(getattr(setup.stock, "face_allowance", 0.0) or 0.0)
        top_z = 0.0
        if setup.stock.kind != StockKind.CYLINDER:
            if sess.part_id and sess.part_id in self._parts:
                p_rec = self._parts[sess.part_id]
                top_z = max(top_z, float(p_rec.loaded.bbox_max[2]))
            top_z = max(top_z, face_allow)
        if setup.fixture_assembly is not None:
            for comp in setup.fixture_assembly.components:
                if not comp.enabled:
                    continue
                try:
                    _bmin, bmax = comp.world_aabb()
                    top_z = max(top_z, float(bmax[2]))
                except Exception:
                    pass
        return round(top_z + 1.0, 3)

    def _invalidate_setup_verification_cache(self, sess: _ProjectSession, setup_id: Optional[str] = None) -> None:
        """Invalidate derived simulation, fixture-collision and G-code caches for one setup or the whole session."""
        if setup_id is None:
            sess.simulations.clear()
            sess.simulation_digests.clear()
            sess.fixture_collision_reports.clear()
            sess.fixture_report_digests.clear()
            sess.gcodes.clear()
            return
        sess.simulations.pop(setup_id, None)
        sess.simulation_digests.pop(setup_id, None)
        sess.fixture_collision_reports.pop(setup_id, None)
        sess.fixture_report_digests.pop(setup_id, None)
        for cache_key in [k for k in sess.gcodes if k == setup_id or k.startswith(f"{setup_id}:")]:
            sess.gcodes.pop(cache_key, None)

    def _compute_setup_verification_digest(
        self,
        sess: _ProjectSession,
        setup: Any,
        stp: Optional[SetupToolpath],
    ) -> str:
        """NEW-P0-02: Compute full canonical SHA-256 fingerprint over ALL cycle/block fields, mesh vertex bytes, and fixtures."""
        h = hashlib.sha256()
        tools_payload = [t.model_dump(mode="json") for t in sess.project.tools]
        asm_payload: list[dict[str, Any]] = []
        if setup.fixture_assembly is not None:
            for c in setup.fixture_assembly.components:
                if not c.enabled:
                    continue
                ch_m = hashlib.sha256()
                if c.mesh_vertices:
                    ch_m.update(np.ascontiguousarray(c.mesh_vertices, dtype=np.float32).tobytes())
                if c.mesh_indices:
                    ch_m.update(np.ascontiguousarray(c.mesh_indices, dtype=np.uint32).tobytes())
                asm_payload.append(
                    {
                        "id": c.id,
                        "kind": c.kind,
                        "source": c.source,
                        "pos_mm": [round(float(v), 4) for v in c.pos_mm],
                        "rot_deg": [round(float(v), 4) for v in c.rot_deg],
                        "dimensions_mm": [round(float(v), 4) for v in c.dimensions_mm],
                        "nv": len(c.mesh_vertices),
                        "ni": len(c.mesh_indices),
                        "mesh_sha256": ch_m.hexdigest(),
                    }
                )
        tp_payload: list[dict[str, Any]] = []
        if stp is not None:
            for op in stp.operations:
                # Include EVERY OperationToolpath field (incl. tool_offset!) + every block field
                op_meta = op.model_dump(mode="json", exclude={"blocks"})
                blks = [b.model_dump(mode="json") for b in op.blocks]
                op_meta["blocks"] = blks
                tp_payload.append(op_meta)
        part_sig: Any = None
        if sess.part_id and sess.part_id in self._parts:
            ps_loaded = self._parts[sess.part_id].loaded
            mp = self.get_part_mesh_payload(sess.part_id)
            raw_v = mp.get("vertices") or []
            raw_i = mp.get("indices") or []
            ph = hashlib.sha256()
            if raw_v:
                ph.update(np.ascontiguousarray(raw_v, dtype=np.float32).tobytes())
            if raw_i:
                ph.update(np.ascontiguousarray(raw_i, dtype=np.uint32).tobytes())
            # Also hash loaded.mesh vertex/face buffers directly so mutating loaded.mesh.vertices on a STEP part
            # (where render_vertices is cached separately!) ALWAYS invalidates the verification digest!
            if ps_loaded.mesh is not None and len(ps_loaded.mesh.vertices) > 0:
                ph.update(np.ascontiguousarray(ps_loaded.mesh.vertices, dtype=np.float32).tobytes())
                ph.update(np.ascontiguousarray(ps_loaded.mesh.faces, dtype=np.uint32).tobytes())
            part_sig = {
                "part_id": sess.part_id,
                "nv": len(raw_v),
                "ni": len(raw_i),
                "mesh_sha256": ph.hexdigest(),
            }
        canonical = {
            "setup_id": setup.id,
            "machine_key": sess.project.machine_key,
            "wcs": setup.wcs.model_dump(mode="json"),
            "stock": setup.stock.model_dump(mode="json"),
            "tools": tools_payload,
            "fixture_boxes": setup.fixture_boxes,
            "fixture_assembly": asm_payload,
            "part": part_sig,
            "toolpath": tp_payload,
        }
        h.update(json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))
        return h.hexdigest()

    def _sync_fixture_boxes_from_assembly(self, setup: Any, assembly: Any) -> None:
        from opencam.models.fixture_assembly import component_world_aabb

        preserved = [
            f
            for f in (setup.fixture_boxes or [])
            if isinstance(f, dict) and f.get("source") != "fixture_assembly"
        ]
        boxes: list[dict[str, Any]] = list(preserved)
        for comp in assembly.components:
            if not comp.enabled:
                continue
            bmin, bmax = component_world_aabb(comp)
            boxes.append(
                {
                    "name": comp.name,
                    "id": comp.id,
                    "source": "fixture_assembly",
                    "bmin": list(bmin),
                    "bmax": list(bmax),
                }
            )
        setup.fixture_boxes = boxes

    def _serialize_fixture_assembly(self, project_id: str, setup_id: str, assembly: Any) -> dict[str, Any]:
        from opencam.models.fixture_assembly import component_world_aabb, ensure_component_mesh

        comps_out: list[dict[str, Any]] = []
        for comp in assembly.components:
            ensure_component_mesh(comp)
            bmin, bmax = component_world_aabb(comp)
            d = comp.model_dump()
            d["world_aabb_min"] = list(bmin)
            d["world_aabb_max"] = list(bmax)
            d["triangle_count"] = len(comp.mesh_indices) // 3
            comps_out.append(d)
        return {
            "project_id": project_id,
            "setup_id": setup_id,
            "table_z_mm": assembly.table_z_mm,
            "component_count": len(comps_out),
            "components": comps_out,
        }

    def get_fixture_assembly(self, project_id: str, setup_id: str) -> dict[str, Any]:
        """Return the multi-component 3D fixture assembly attached to a setup."""
        _, _, asm = self._ensure_setup_fixture_assembly(project_id, setup_id)
        return self._serialize_fixture_assembly(project_id, setup_id, asm)

    def upsert_fixture_component(
        self,
        project_id: str,
        setup_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Add or update a 3D fixture component (built-in preset or external STEP file) with 6-DOF transform."""
        from opencam.models.fixture_assembly import (
            MAX_FIXTURE_COMPONENTS,
            FixtureComponentSpec,
            ensure_component_mesh,
            list_fixture_presets,
            load_fixture_step_mesh,
        )

        def _vec3(raw_val: Any, field_name: str, *, positive: bool = False, max_abs: float = 100_000.0) -> tuple[float, float, float]:
            if not isinstance(raw_val, (list, tuple)) or len(raw_val) != 3:
                raise ValueError(f"'{field_name}' must be a 3-element coordinate array.")
            out_vals: list[float] = []
            for v in raw_val:
                fv = float(v)
                if not math.isfinite(fv) or abs(fv) > max_abs or (positive and fv <= 0.0):
                    raise ValueError(f"Invalid non-finite or out-of-range value in '{field_name}': {v!r}")
                out_vals.append(round(fv, 3))
            return (out_vals[0], out_vals[1], out_vals[2])

        _, setup, asm = self._ensure_setup_fixture_assembly(project_id, setup_id)
        data = dict(payload or {})
        comp_id = str(data.get("id") or "").strip()
        existing = next((c for c in asm.components if c.id == comp_id), None) if comp_id else None
        if existing is None and len(asm.components) >= MAX_FIXTURE_COMPONENTS:
            raise ValueError(
                f"Fixture assembly reached maximum limit of {MAX_FIXTURE_COMPONENTS} components."
            )

        if existing is not None and not data.get("step_content") and not data.get("step_path"):
            if "name" in data and data["name"]:
                existing.name = str(data["name"])
            if "pos_mm" in data and data["pos_mm"] is not None:
                existing.pos_mm = _vec3(data["pos_mm"], "pos_mm")
            if "rot_deg" in data and data["rot_deg"] is not None:
                existing.rot_deg = _vec3(data["rot_deg"], "rot_deg")
            if "enabled" in data and data["enabled"] is not None:
                existing.enabled = bool(data["enabled"])
            if "color_hex" in data and data["color_hex"]:
                existing.color_hex = str(data["color_hex"])
            if "dimensions_mm" in data and data["dimensions_mm"] is not None and existing.source == "preset":
                existing.dimensions_mm = _vec3(data["dimensions_mm"], "dimensions_mm", positive=True)
                existing.mesh_vertices = []
                existing.mesh_indices = []
                ensure_component_mesh(existing)
            self._sync_fixture_boxes_from_assembly(setup, asm)
            self._invalidate_setup_verification_cache(self._projects[project_id], setup.id)
            res = self._serialize_fixture_assembly(project_id, setup_id, asm)
            res["active_component_id"] = existing.id
            return res

        # New component (preset or STEP file/content)
        step_content = data.get("step_content")
        step_path_raw = data.get("step_path")
        if step_content or step_path_raw:
            safe_step_path: Optional[Path] = None
            if step_path_raw and not step_content:
                raw_s = str(step_path_raw).strip()
                if not raw_s or any(ch in raw_s for ch in ("\x00", "\r", "\n")):
                    raise ValueError("Invalid fixture step_path.")
                raw_p = Path(raw_s)
                if ".." in raw_p.parts:
                    raise ValueError("Path traversal '..' is not permitted in fixture step_path.")
                ws_root = self.workspace_dir.resolve()
                cand_p = (ws_root / raw_p).resolve() if not raw_p.is_absolute() else raw_p.resolve()
                if not cand_p.is_relative_to(ws_root):
                    raise ValueError("Fixture STEP path must reside within the OpenCAM workspace directory.")
                safe_step_path = cand_p
            verts, idxs, dims = load_fixture_step_mesh(
                step_path=safe_step_path,
                step_content=str(step_content) if step_content else None,
                normalize_base_z=bool(data.get("normalize_base_z", True)),
            )
            fname = str(data.get("step_filename") or (safe_step_path.name if safe_step_path else "fixture.step"))
            comp = FixtureComponentSpec(
                id=comp_id or f"step_{uuid.uuid4().hex[:6]}",
                name=str(data.get("name") or Path(fname).stem),
                kind=data.get("kind") or "custom_step",
                source="inline_step" if step_content else "step_file",
                preset_key=None,
                step_filename=fname,
                dimensions_mm=dims,
                pos_mm=_vec3(data.get("pos_mm") if data.get("pos_mm") is not None else [0.0, 0.0, asm.table_z_mm], "pos_mm"),
                rot_deg=_vec3(data.get("rot_deg") if data.get("rot_deg") is not None else [0.0, 0.0, 0.0], "rot_deg"),
                color_hex=str(data.get("color_hex") or "#3b82f6"),
                enabled=bool(data.get("enabled", True)),
                mesh_vertices=verts,
                mesh_indices=idxs,
            )
        else:
            pkey = str(data.get("preset_key") or "machine_vise_125")
            presets = {p["key"]: p for p in list_fixture_presets()}
            pmeta = presets.get(pkey, presets["machine_vise_125"])
            dims_raw = data.get("dimensions_mm") if data.get("dimensions_mm") is not None else pmeta["dimensions_mm"]
            comp = FixtureComponentSpec(
                id=comp_id or f"fix_{uuid.uuid4().hex[:6]}",
                name=str(data.get("name") or pmeta["name"]),
                kind=data.get("kind") or pmeta["kind"],
                source="preset",
                preset_key=pmeta["key"],
                dimensions_mm=_vec3(dims_raw, "dimensions_mm", positive=True),
                pos_mm=_vec3(data.get("pos_mm") if data.get("pos_mm") is not None else [0.0, 0.0, asm.table_z_mm], "pos_mm"),
                rot_deg=_vec3(data.get("rot_deg") if data.get("rot_deg") is not None else [0.0, 0.0, 0.0], "rot_deg"),
                color_hex=str(data.get("color_hex") or pmeta["color_hex"]),
                enabled=bool(data.get("enabled", True)),
            )
            ensure_component_mesh(comp)

        if existing is not None:
            idx = asm.components.index(existing)
            asm.components[idx] = comp
        else:
            asm.components.append(comp)
        self._sync_fixture_boxes_from_assembly(setup, asm)
        self._invalidate_setup_verification_cache(self._projects[project_id], setup.id)
        res = self._serialize_fixture_assembly(project_id, setup_id, asm)
        res["active_component_id"] = comp.id
        return res

    def delete_fixture_component(
        self,
        project_id: str,
        setup_id: str,
        component_id: str,
    ) -> dict[str, Any]:
        """Remove a component from a setup's 3D fixture assembly."""
        _, setup, asm = self._ensure_setup_fixture_assembly(project_id, setup_id)
        before = len(asm.components)
        asm.components = [c for c in asm.components if c.id != component_id]
        if len(asm.components) == before:
            raise KeyError(f"Fixture component '{component_id}' not found in setup '{setup_id}'")
        self._sync_fixture_boxes_from_assembly(setup, asm)
        self._invalidate_setup_verification_cache(self._projects[project_id], setup.id)
        return self._serialize_fixture_assembly(project_id, setup_id, asm)

    def snap_fixture_component_in_setup(
        self,
        project_id: str,
        setup_id: str,
        component_id: str,
        mode: str,
        *,
        side: str = "auto",
        face_id: Optional[int] = None,
        clearance_mm: float = 0.0,
        table_z_mm: Optional[float] = None,
    ) -> dict[str, Any]:
        """Snap a fixture component using `mate_to_table`, `clamp_to_stock`, or `snap_to_part_face`."""
        from opencam.models.fixture_assembly import snap_fixture_component

        sess, setup, asm = self._ensure_setup_fixture_assembly(project_id, setup_id)
        stock_min: Optional[tuple[float, float, float]] = None
        stock_max: Optional[tuple[float, float, float]] = None
        part_face_dict: Optional[dict[str, Any]] = None

        if sess.part_id and sess.part_id in self._parts:
            loaded = self._parts[sess.part_id].loaded
            stock_min = tuple(float(v) for v in loaded.bbox_min)  # type: ignore[assignment]
            stock_max = tuple(float(v) for v in loaded.bbox_max)  # type: ignore[assignment]
            if mode == "snap_to_part_face":
                if face_id is None:
                    raise ValueError("face_id is required for snap_to_part_face.")
                f_obj = next((f for f in loaded.face_catalog if f.face_id == int(face_id)), None)
                if f_obj is None:
                    raise KeyError(f"B-Rep face_id {face_id} not found in part '{sess.part_id}'")
                part_face_dict = f_obj.model_dump()
        else:
            st = setup.stock
            if st.kind == StockKind.BOX:
                stock_min = (-st.width * 0.5, -st.depth * 0.5, 0.0)
                stock_max = (st.width * 0.5, st.depth * 0.5, st.height)
            else:
                r = st.diameter * 0.5
                stock_min = (-r, -r, -st.length)
                stock_max = (r, r, 0.0)

        snapped = snap_fixture_component(
            asm,
            component_id,
            mode,  # type: ignore[arg-type]
            stock_bbox_min=stock_min,
            stock_bbox_max=stock_max,
            part_face=part_face_dict,
            side=side,
            clearance_mm=float(clearance_mm),
            table_z_mm=float(table_z_mm) if table_z_mm is not None else None,
        )
        self._sync_fixture_boxes_from_assembly(setup, asm)
        self._invalidate_setup_verification_cache(sess, setup.id)
        res = self._serialize_fixture_assembly(project_id, setup_id, asm)
        res["snapped_component"] = snapped.model_dump()
        return res

    def check_fixture_assembly_collisions_in_setup(
        self,
        project_id: str,
        setup_id: str,
        *,
        safety_margin_mm: float = 0.5,
        tool_radius_mm: Optional[float] = None,
        holder_radius_mm: Optional[float] = None,
        custom_frames: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Compile setup's 3D fixture assembly into Rust MachineCollisionTree & check toolpath collisions."""
        from opencam.models.fixture_assembly import (
            check_fixture_assembly_collisions,
            expand_arc_segment_points,
        )

        sess, setup, asm = self._ensure_setup_fixture_assembly(project_id, setup_id)
        self._sync_fixture_boxes_from_assembly(setup, asm)

        frames: list[dict[str, Any]] = []
        stp_for_digest: Optional[SetupToolpath] = None
        params_weakened = float(safety_margin_mm) < 0.5 - 1e-6
        if custom_frames is not None:
            frames = list(custom_frames)
        else:
            if setup.id not in sess.toolpaths:
                self.generate_toolpath(project_id, setup_id=setup.id)
            stp = sess.toolpaths.get(setup.id)
            stp_for_digest = stp
            if stp is not None:
                cx, cy, cz = 0.0, 0.0, 50.0
                f_idx = 0
                for op_tp in stp.operations:
                    real_op_tr = 5.0
                    real_op_hr = 20.0
                    op_fl = 25.0
                    op_hl = 55.0
                    try:
                        op_tool = sess.project.get_tool(op_tp.tool_id)
                        real_op_tr = max(0.5, float(op_tool.diameter) * 0.5)
                        raw_hd = float(
                            getattr(op_tool, "holder_diameter", None)
                            or getattr(op_tool, "holder_size", 25.0)
                            or 25.0
                        )
                        real_op_hr = max(20.0, real_op_tr + 4.0, raw_hd * 0.5)
                        if float(op_tool.flute_length or 0.0) > 0.0:
                            op_fl = max(4.0, float(op_tool.flute_length))
                        raw_hl = float(getattr(op_tool, "holder_length", None) or 0.0)
                        if raw_hl > 0.0:
                            op_hl = max(10.0, raw_hl)
                    except Exception:
                        pass
                    if tool_radius_mm is not None and float(tool_radius_mm) < real_op_tr - 1e-6:
                        params_weakened = True
                    if holder_radius_mm is not None and float(holder_radius_mm) < real_op_hr - 1e-6:
                        params_weakened = True
                    op_tr = float(tool_radius_mm) if tool_radius_mm is not None else real_op_tr
                    op_hr = float(holder_radius_mm) if holder_radius_mm is not None else real_op_hr
                    from opencam.simulation.kinematics import forward_tool_axis

                    mach_fx = self._resolve_machine(sess.project.machine_key)
                    ca, cb, cc = 0.0, 0.0, 0.0
                    cta: tuple[float, float, float] = (0.0, 0.0, 1.0)
                    in_tilted = False
                    t_orig = (0.0, 0.0, 0.0)
                    t_u = (1.0, 0.0, 0.0)
                    t_v = (0.0, 1.0, 0.0)
                    t_n = (0.0, 0.0, 1.0)
                    loc_x, loc_y = 0.0, 0.0
                    for b in op_tp.blocks:
                        if b.motion == MotionType.TOOL_CHANGE:
                            ca, cb, cc = 0.0, 0.0, 0.0
                            cta = (0.0, 0.0, 1.0)
                            in_tilted = False
                            continue
                        if b.motion == MotionType.TILTED_PLANE_ON:
                            in_tilted = True
                            t_orig = (
                                float(b.plane_origin[0]) if b.plane_origin else 0.0,
                                float(b.plane_origin[1]) if b.plane_origin else 0.0,
                                float(b.plane_origin[2]) if b.plane_origin else 0.0,
                            )
                            if b.tool_axis is not None:
                                cta = (float(b.tool_axis[0]), float(b.tool_axis[1]), float(b.tool_axis[2]))
                            elif b.a is not None or b.b is not None or b.c is not None:
                                ca = ca if b.a is None else float(b.a)
                                cb = cb if b.b is None else float(b.b)
                                cc = cc if b.c is None else float(b.c)
                                cta = forward_tool_axis(ca, cb, cc, kinematics=mach_fx.five_axis_kinematics)
                            from opencam.postprocessors.base import tilted_plane_basis

                            t_u, t_v, t_n = tilted_plane_basis(cta)
                            continue
                        if b.motion == MotionType.TILTED_PLANE_OFF:
                            in_tilted = False
                            cta = (0.0, 0.0, 1.0)
                            continue
                        # RE-P0-06: Expand DRILL_CYCLE / TAP_CYCLE (G81..G85) into full vertical/axial segments
                        # so drilling or tapping straight through a fixture clamp is ALWAYS detected!
                        if (
                            (b.motion == MotionType.DRILL_CYCLE and b.drill_cycle is not None)
                            or (b.motion == MotionType.TAP_CYCLE and b.tap_cycle is not None)
                        ):
                            cyc_z_bot = float(b.drill_cycle.z_bottom) if b.drill_cycle is not None else float(b.tap_cycle.z_bottom)  # type: ignore[union-attr]
                            cyc_r_pl = float(b.drill_cycle.r_plane) if b.drill_cycle is not None else float(b.tap_cycle.r_plane)  # type: ignore[union-attr]
                            if in_tilted:
                                hx = loc_x if b.x is None else float(b.x)
                                hy = loc_y if b.y is None else float(b.y)
                                loc_x, loc_y = hx, hy
                                p_top = (
                                    t_orig[0] + hx * t_u[0] + hy * t_v[0] + cyc_r_pl * t_n[0],
                                    t_orig[1] + hx * t_u[1] + hy * t_v[1] + cyc_r_pl * t_n[1],
                                    t_orig[2] + hx * t_u[2] + hy * t_v[2] + cyc_r_pl * t_n[2],
                                )
                                p_bot = (
                                    t_orig[0] + hx * t_u[0] + hy * t_v[0] + cyc_z_bot * t_n[0],
                                    t_orig[1] + hx * t_u[1] + hy * t_v[1] + cyc_z_bot * t_n[1],
                                    t_orig[2] + hx * t_u[2] + hy * t_v[2] + cyc_z_bot * t_n[2],
                                )
                                ax_d = t_n
                            else:
                                hx = cx if b.x is None else float(b.x)
                                hy = cy if b.y is None else float(b.y)
                                p_top = (hx, hy, cyc_r_pl)
                                p_bot = (hx, hy, cyc_z_bot)
                                ax_d = cta
                            for px_d, py_d, pz_d in (p_top, p_bot, p_top):
                                frames.append(
                                    {
                                        "x": px_d,
                                        "y": py_d,
                                        "z": pz_d,
                                        "a": ca,
                                        "b": cb,
                                        "c": cc,
                                        "ax": float(ax_d[0]),
                                        "ay": float(ax_d[1]),
                                        "az": float(ax_d[2]),
                                        "op_id": op_tp.operation_id,
                                        "frame_index": f_idx,
                                        "tool_radius_mm": op_tr,
                                        "holder_radius_mm": op_hr,
                                        "flute_length_mm": op_fl,
                                        "holder_length_mm": op_hl,
                                    }
                                )
                                f_idx += 1
                            cx, cy, cz = p_top
                            continue
                        if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                            continue
                        prev_x, prev_y, prev_z = cx, cy, cz
                        prev_a, prev_b, prev_c = ca, cb, cc
                        cx = cx if b.x is None else float(b.x)
                        cy = cy if b.y is None else float(b.y)
                        cz = cz if b.z is None else float(b.z)
                        rot_updated = (b.a is not None) or (b.b is not None) or (b.c is not None)
                        ca = ca if b.a is None else float(b.a)
                        cb = cb if b.b is None else float(b.b)
                        cc = cc if b.c is None else float(b.c)
                        if b.tool_axis is not None:
                            cta = (float(b.tool_axis[0]), float(b.tool_axis[1]), float(b.tool_axis[2]))
                        elif rot_updated or abs(ca) > 1e-4 or abs(cb) > 1e-4 or abs(cc) > 1e-4:
                            cta = forward_tool_axis(ca, cb, cc, kinematics=mach_fx.five_axis_kinematics)
                        ta = cta
                        if b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW} and (
                            b.i is not None or b.j is not None or b.r is not None
                        ):
                            arc_pts = expand_arc_segment_points(
                                (prev_x, prev_y, prev_z),
                                (cx, cy, cz),
                                is_cw=(b.motion == MotionType.ARC_CW),
                                i_off=float(b.i) if b.i is not None else None,
                                j_off=float(b.j) if b.j is not None else None,
                                radius=float(b.r) if b.r is not None else None,
                                step_mm=max(0.25, min(2.0, 0.5 * op_tr)),
                            )
                            n_ap = len(arc_pts)
                            for k_ap, (ax_p, ay_p, az_p) in enumerate(arc_pts, start=1):
                                t_ap = k_ap / n_ap
                                frames.append(
                                    {
                                        "x": ax_p,
                                        "y": ay_p,
                                        "z": az_p,
                                        "a": prev_a + t_ap * (ca - prev_a),
                                        "b": prev_b + t_ap * (cb - prev_b),
                                        "c": prev_c + t_ap * (cc - prev_c),
                                        "ax": float(ta[0]),
                                        "ay": float(ta[1]),
                                        "az": float(ta[2]),
                                        "op_id": op_tp.operation_id,
                                        "frame_index": f_idx,
                                        "tool_radius_mm": op_tr,
                                        "holder_radius_mm": op_hr,
                                        "flute_length_mm": op_fl,
                                        "holder_length_mm": op_hl,
                                    }
                                )
                            f_idx += 1
                            continue
                        frames.append(
                            {
                                "x": cx,
                                "y": cy,
                                "z": cz,
                                "a": ca,
                                "b": cb,
                                "c": cc,
                                "ax": float(ta[0]),
                                "ay": float(ta[1]),
                                "az": float(ta[2]),
                                "op_id": op_tp.operation_id,
                                "frame_index": f_idx,
                                "tool_radius_mm": op_tr,
                                "holder_radius_mm": op_hr,
                                "flute_length_mm": op_fl,
                                "holder_length_mm": op_hl,
                            }
                        )
                        f_idx += 1

        # Pick fallback tool radius / holder radius for custom_frames when not embedded per frame
        eff_tool_r = float(tool_radius_mm) if tool_radius_mm is not None else 5.0
        eff_holder_r = float(holder_radius_mm) if holder_radius_mm is not None else 20.0
        if tool_radius_mm is None and setup.operations:
            try:
                t0 = sess.project.get_tool(setup.operations[0].tool_id)
                eff_tool_r = max(1.0, float(t0.diameter) * 0.5)
                eff_holder_r = max(eff_tool_r + 4.0, float(t0.holder_diameter) * 0.5)
            except Exception:
                pass

        mach_kin = self._resolve_machine(sess.project.machine_key).five_axis_kinematics
        rep = check_fixture_assembly_collisions(
            asm,
            frames,
            tool_radius_mm=eff_tool_r,
            holder_radius_mm=eff_holder_r,
            safety_margin_mm=float(safety_margin_mm),
            kinematics=mach_kin,
        )
        is_official = (custom_frames is None) and (not params_weakened)
        setup_digest = self._compute_setup_verification_digest(sess, setup, stp_for_digest)
        # Include exact collision-audit parameters (tool/holder radii, safety margin, custom flag) in report digest
        fix_params_digest = hashlib.sha256(
            json.dumps(
                {
                    "setup_digest": setup_digest,
                    "safety_margin_mm": round(float(safety_margin_mm), 6),
                    "tool_radius_mm": None if tool_radius_mm is None else round(float(tool_radius_mm), 6),
                    "holder_radius_mm": None if holder_radius_mm is None else round(float(holder_radius_mm), 6),
                    "eff_tool_radius_mm": round(float(eff_tool_r), 6),
                    "eff_holder_radius_mm": round(float(eff_holder_r), 6),
                    "custom_frames": custom_frames is not None,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if is_official:
            rep.verification_digest = fix_params_digest
            rep.is_official_setup_report = True
            sess.fixture_collision_reports[setup.id] = rep
            sess.fixture_report_digests[setup.id] = f"{setup_digest}:{fix_params_digest}"
        else:
            rep.verification_digest = fix_params_digest
            rep.is_official_setup_report = False
        out = rep.model_dump()
        out["project_id"] = project_id
        return out
