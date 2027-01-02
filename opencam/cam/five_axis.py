"""5-Axis (3+2 indexed, continuous RTCP surface & swarf) and Multi-Channel (2-turret + sub-spindle) CAM engine."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import trimesh
from pydantic import BaseModel, ConfigDict, Field

from opencam.models.cldata import (
    CoolantMode,
    CycleDrillData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import MachineProfile
from opencam.models.project import OperationSpec, SetupSpec
from opencam.models.tools import HolderSpec, ToolSpec, compute_cutting_conditions
from opencam.simulation.kinematics import (
    HAS_RUST_BVH,
    BoxFixture,
    _rust_sim,
    boxes_to_mesh,
    build_machine_assembly,
    evaluate_tool_assembly_clearances_batch,
    evaluate_trunnion_clearances_batch,
    forward_tool_axis,
    trunnion_cradle_mesh,
)


def _unwrap_angle(target_deg: float, prev_deg: float) -> float:
    """Choose the shortest continuous rotary angle equivalent to target_deg relative to prev_deg."""
    diff = (target_deg - prev_deg + 180.0) % 360.0 - 180.0
    return round(prev_deg + diff, 3)


def solve_5axis_ik(
    tool_axis: tuple[float, float, float],
    kinematics: str = "AC_TABLE",
    prev_a: float = 0.0,
    prev_b: float = 0.0,
    prev_c: float = 0.0,
) -> tuple[Optional[float], Optional[float], float]:
    """Inverse kinematics for 5-axis tool orientation vector (I, J, K) with singularity & unwrap handling.

    Returns (A_deg | None, B_deg | None, C_deg).
    """
    vx, vy, vz = float(tool_axis[0]), float(tool_axis[1]), float(tool_axis[2])
    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
        vx, vy, vz = 0.0, 0.0, 1.0
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if not math.isfinite(norm) or norm < 1e-9:
        vx, vy, vz = 0.0, 0.0, 1.0
    else:
        vx, vy, vz = vx / norm, vy / norm, vz / norm

    vz_clamped = max(-1.0, min(1.0, vz))
    tilt_rad = math.acos(vz_clamped)
    tilt_deg = round(math.degrees(tilt_rad), 3)
    horiz = math.hypot(vx, vy)

    if kinematics == "AC_TABLE":
        # A tilts around X, C rotates around Z
        if horiz < 1e-4:
            return 0.0, None, round(prev_c, 3)
        raw_c = math.degrees(math.atan2(vx, -vy))
        c_deg = _unwrap_angle(raw_c, prev_c)
        return tilt_deg, None, c_deg

    if kinematics in {"BC_TABLE", "BC_HEAD_TABLE"}:
        # B tilts around Y, C rotates around Z
        if horiz < 1e-4:
            return None, 0.0, round(prev_c, 3)
        raw_c = math.degrees(math.atan2(vy, vx))
        c_deg = _unwrap_angle(raw_c, prev_c)
        return None, tilt_deg, c_deg

    # B_HEAD_TURNMILL: B tilts milling head in XZ plane, C indexes workpiece spindle around Z
    if horiz < 1e-4:
        return None, 0.0, round(prev_c, 3)
    raw_c = math.degrees(math.atan2(vy, vx))
    c_deg = _unwrap_angle(raw_c, prev_c)
    return None, tilt_deg, c_deg


class ToolAxisOptimizationConfig(BaseModel):
    """Parameters controlling automatic 5-axis collision-free tool-axis tilt optimization."""

    model_config = ConfigDict(allow_inf_nan=False)

    max_tilt_change_deg: float = Field(default=60.0, ge=1.0, le=135.0)
    max_step_deg: float = Field(default=12.0, ge=0.5, le=90.0)
    safety_margin_mm: float = Field(default=0.75, ge=0.0, le=15.0)
    smoothing_passes: int = Field(default=3, ge=0, le=10)
    check_part_collisions: bool = True
    check_fixture_collisions: bool = True
    check_spindle_head: bool = True
    enforce_axis_limits: bool = True
    enable_rewind_retract: bool = True
    rewind_retract_distance_mm: float = Field(default=15.0, ge=2.0, le=150.0)
    rewind_clearance_z_mm: float = Field(default=10.0, ge=0.0, le=200.0)
    max_rotary_jump_deg: float = Field(default=90.0, ge=15.0, le=350.0)
    swarf_gouge_guard: bool = False
    swarf_max_side_tilt_deg: float = Field(default=6.0, ge=0.0, le=45.0)
    swarf_max_gouge_mm: float = Field(default=0.05, ge=0.0, le=2.0)


class ToolAxisOptimizationReport(BaseModel):
    """Diagnostic summary returned by `optimize_5axis_tool_axes`."""

    blocks_checked: int = 0
    blocks_adjusted: int = 0
    collision_fixes: int = 0
    limit_fixes: int = 0
    smoothed_blocks: int = 0
    rewind_events: int = 0
    rewind_blocks_inserted: int = 0
    swarf_gouge_guarded_blocks: int = 0
    max_swarf_side_deviation_deg: float = 0.0
    max_tilt_change_deg: float = 0.0
    max_angular_step_deg: float = 0.0
    remaining_collisions: int = 0
    remaining_limit_violations: int = 0
    warnings: list[str] = Field(default_factory=list)


def _normalize_vec3(v: tuple[float, float, float]) -> tuple[float, float, float]:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
        return (0.0, 0.0, 1.0)
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if not math.isfinite(norm) or norm < 1e-9:
        return (0.0, 0.0, 1.0)
    return (vx / norm, vy / norm, vz / norm)


def _angle_between_deg(u: tuple[float, float, float], v: tuple[float, float, float]) -> float:
    dot = max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1] + u[2] * v[2]))
    return math.degrees(math.acos(dot))


def _is_rotary_within_limits(
    a_deg: Optional[float],
    b_deg: Optional[float],
    c_deg: float,
    machine: MachineProfile,
    tol: float = 1e-3,
) -> bool:
    lim = machine.axis_limits
    if a_deg is not None and (a_deg < lim.a_min - tol or a_deg > lim.a_max + tol):
        return False
    if b_deg is not None and (b_deg < lim.b_min - tol or b_deg > lim.b_max + tol):
        return False
    if (not lim.c_continuous) and abs(c_deg) > 360.0 + tol:
        return False
    return True


def _c_candidates(raw_c: float, prev_c: float, c_continuous: bool) -> list[float]:
    unwrapped = _unwrap_angle(raw_c, prev_c)
    if c_continuous:
        return [unwrapped]
    cands = [unwrapped]
    for shift in (-360.0, 360.0):
        cand = round(unwrapped + shift, 3)
        if abs(cand) <= 360.0 + 1e-3:
            cands.append(cand)
    norm_c = ((raw_c + 180.0) % 360.0) - 180.0
    cands.append(round(norm_c, 3))
    return cands


def solve_5axis_ik_within_limits(
    tool_axis: tuple[float, float, float],
    machine: MachineProfile,
    prev_a: float = 0.0,
    prev_b: float = 0.0,
    prev_c: float = 0.0,
) -> tuple[Optional[float], Optional[float], float, bool]:
    """Solve 5-axis IK considering both equivalent kinematic branches (+tilt, C) and (-tilt, C+180).

    Selects the in-limit branch with minimal angular travel from (prev_a, prev_b, prev_c).
    Returns (a_deg, b_deg, c_deg, within_limits).
    """
    vx, vy, vz = _normalize_vec3(tool_axis)
    vz_c = max(-1.0, min(1.0, vz))
    tilt_deg = round(math.degrees(math.acos(vz_c)), 3)
    horiz = math.hypot(vx, vy)
    kin = machine.five_axis_kinematics
    c_cont = machine.axis_limits.c_continuous

    candidates: list[tuple[Optional[float], Optional[float], float]] = []
    if kin == "AC_TABLE":
        if horiz < 1e-4:
            candidates.append((0.0, None, round(prev_c, 3)))
        else:
            raw_c = math.degrees(math.atan2(vx, -vy))
            for c_val in _c_candidates(raw_c, prev_c, c_cont):
                candidates.append((tilt_deg, None, c_val))
            for c_val in _c_candidates(raw_c + 180.0, prev_c, c_cont):
                candidates.append((-tilt_deg, None, c_val))
    elif kin in {"BC_TABLE", "BC_HEAD_TABLE"}:
        if horiz < 1e-4:
            candidates.append((None, 0.0, round(prev_c, 3)))
        else:
            raw_c = math.degrees(math.atan2(vy, vx))
            for c_val in _c_candidates(raw_c, prev_c, c_cont):
                candidates.append((None, tilt_deg, c_val))
            for c_val in _c_candidates(raw_c + 180.0, prev_c, c_cont):
                candidates.append((None, -tilt_deg, c_val))
    else:
        # B_HEAD_TURNMILL: B tilts milling head, C rotates workpiece spindle around Z
        if horiz < 1e-4:
            candidates.append((None, 0.0, round(prev_c, 3)))
        else:
            raw_c = math.degrees(math.atan2(vy, vx))
            for c_val in _c_candidates(raw_c, prev_c, c_cont):
                candidates.append((None, tilt_deg, c_val))
            for c_val in _c_candidates(raw_c + 180.0, prev_c, c_cont):
                candidates.append((None, -tilt_deg, c_val))
            if machine.axis_limits.b_max >= 180.0 and tilt_deg > 0.0:
                for c_val in _c_candidates(raw_c + 180.0, prev_c, c_cont):
                    candidates.append((None, round(360.0 - tilt_deg, 3), c_val))

    valid = [c for c in candidates if _is_rotary_within_limits(c[0], c[1], c[2], machine)]
    if valid:
        best = min(
            valid,
            key=lambda cand: (
                abs((cand[0] if cand[0] is not None else 0.0) - prev_a)
                + abs((cand[1] if cand[1] is not None else 0.0) - prev_b)
                + 0.35 * abs(cand[2] - prev_c)
            ),
        )
        return best[0], best[1], best[2], True

    # Fall back to primary IK branch and report out-of-limit
    a0, b0, c0 = solve_5axis_ik((vx, vy, vz), kin, prev_a, prev_b, prev_c)
    return a0, b0, c0, False


def _clamp_axis_to_machine_cone(
    axis: tuple[float, float, float],
    machine: MachineProfile,
) -> tuple[float, float, float]:
    """Project an out-of-limit tool axis (e.g. steep/inverted cone) back into the machine's reachable tilt cone."""
    vx, vy, vz = _normalize_vec3(axis)
    kin = machine.five_axis_kinematics
    lim = machine.axis_limits
    if kin == "AC_TABLE":
        max_tilt = max(abs(lim.a_min), abs(lim.a_max))
    elif kin in {"BC_TABLE", "BC_HEAD_TABLE"}:
        max_tilt = max(abs(lim.b_min), abs(lim.b_max))
    else:
        max_tilt = max(abs(lim.b_min), abs(lim.b_max))

    max_tilt = min(179.0, max(1.0, max_tilt - 0.5))
    cur_tilt = math.degrees(math.acos(max(-1.0, min(1.0, vz))))
    if cur_tilt <= max_tilt:
        return (vx, vy, vz)
    horiz = math.hypot(vx, vy)
    if horiz < 1e-6:
        hx, hy = 1.0, 0.0
    else:
        hx, hy = vx / horiz, vy / horiz
    tr = math.radians(max_tilt)
    return _normalize_vec3((math.sin(tr) * hx, math.sin(tr) * hy, math.cos(tr)))


def _generate_candidate_axes(
    orig_axis: tuple[float, float, float],
    prev_axis: Optional[tuple[float, float, float]],
    machine: MachineProfile,
    max_tilt_change_deg: float,
) -> list[tuple[float, float, float]]:
    """Build concentric angular search candidates around orig_axis, machine-cone clamp, and +Z escape."""
    orig = _normalize_vec3(orig_axis)
    clamped = _clamp_axis_to_machine_cone(orig, machine)
    cands: list[tuple[float, float, float]] = [clamped]
    if prev_axis is not None:
        cands.append(_clamp_axis_to_machine_cone(prev_axis, machine))

    # Build orthonormal frame (u, v, n) around base direction
    base = clamped
    ref = (1.0, 0.0, 0.0) if abs(base[0]) < 0.85 else (0.0, 1.0, 0.0)
    ux = base[1] * ref[2] - base[2] * ref[1]
    uy = base[2] * ref[0] - base[0] * ref[2]
    uz = base[0] * ref[1] - base[1] * ref[0]
    u = _normalize_vec3((ux, uy, uz))
    v = (
        base[1] * u[2] - base[2] * u[1],
        base[2] * u[0] - base[0] * u[2],
        base[0] * u[1] - base[1] * u[0],
    )

    ring_angles = [
        a
        for a in (1.0, 2.5, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0, 32.0, 42.0, 52.0, 62.0, 75.0)
        if a <= max_tilt_change_deg + 1e-3
    ]
    if max_tilt_change_deg not in ring_angles and max_tilt_change_deg > 1.0:
        ring_angles.append(float(max_tilt_change_deg))

    n_az = 24
    for deg in ring_angles:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        for k in range(n_az):
            phi = 2.0 * math.pi * k / n_az
            cp, sp = math.cos(phi), math.sin(phi)
            cand = (
                base[0] * ca + (u[0] * cp + v[0] * sp) * sa,
                base[1] * ca + (u[1] * cp + v[1] * sp) * sa,
                base[2] * ca + (u[2] * cp + v[2] * sp) * sa,
            )
            cands.append(_normalize_vec3(cand))

    # Add interpolation steps toward +Z (vertical escape) and concentric rings around +Z
    z_up = (0.0, 0.0, 1.0)
    cands.append(z_up)
    ang_to_z = _angle_between_deg(orig, z_up)
    if ang_to_z > 1.0:
        for frac in (0.25, 0.5, 0.75, 1.0):
            if frac * ang_to_z <= max_tilt_change_deg + 15.0:
                blend = (
                    (1.0 - frac) * orig[0],
                    (1.0 - frac) * orig[1],
                    (1.0 - frac) * orig[2] + frac,
                )
                cands.append(_normalize_vec3(blend))

    for deg in (8.0, 16.0, 24.0, 34.0, 44.0, 54.0, 64.0, 74.0):
        if deg > max_tilt_change_deg + 15.0:
            break
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        for k in range(n_az):
            phi = 2.0 * math.pi * k / n_az
            cand = (sa * math.cos(phi), sa * math.sin(phi), ca)
            if _angle_between_deg(cand, base) <= max_tilt_change_deg + 1e-3:
                cands.append(cand)

    return cands


def _estimate_swarf_wall_normal(
    entries: list[dict[str, Any]],
    idx: int,
    orig_axis: tuple[float, float, float],
) -> Optional[tuple[float, float, float]]:
    """Estimate outward ruled-wall normal perpendicular to tool axis and feed tangent."""
    cur_tip = entries[idx]["tip"]
    tangent: Optional[tuple[float, float, float]] = None
    if idx + 1 < len(entries) and entries[idx + 1]["is_cut"]:
        nt = entries[idx + 1]["tip"]
        dx, dy, dz = nt[0] - cur_tip[0], nt[1] - cur_tip[1], nt[2] - cur_tip[2]
        if dx * dx + dy * dy + dz * dz > 1e-6:
            tangent = _normalize_vec3((dx, dy, dz))
    if tangent is None and idx > 0 and entries[idx - 1]["is_cut"]:
        pt = entries[idx - 1]["tip"]
        dx, dy, dz = cur_tip[0] - pt[0], cur_tip[1] - pt[1], cur_tip[2] - pt[2]
        if dx * dx + dy * dy + dz * dz > 1e-6:
            tangent = _normalize_vec3((dx, dy, dz))
    if tangent is None:
        return None
    # wall_n = normalize(tangent x orig_axis)
    nx = tangent[1] * orig_axis[2] - tangent[2] * orig_axis[1]
    ny = tangent[2] * orig_axis[0] - tangent[0] * orig_axis[2]
    nz = tangent[0] * orig_axis[1] - tangent[1] * orig_axis[0]
    n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
    if n_len < 1e-6:
        return None
    wn = (nx / n_len, ny / n_len, nz / n_len)
    # Orient outward away from spindle/part radial center (0, 0) when tip is radially offset
    radial_dot = wn[0] * cur_tip[0] + wn[1] * cur_tip[1]
    if radial_dot < -1e-4:
        wn = (-wn[0], -wn[1], -wn[2])
    return wn


def _swarf_candidate_allowed(
    cand: tuple[float, float, float],
    orig_axis: tuple[float, float, float],
    wall_normal: Optional[tuple[float, float, float]],
    contact_length_mm: float,
    max_side_tilt_deg: float,
    max_gouge_mm: float,
) -> tuple[bool, float]:
    """Check whether a candidate Swarf tool axis stays gouge-safe against the ruled flank wall.

    Returns (allowed, lateral_side_deviation_deg).
    - Tilting inward toward the wall (-wall_normal) is strictly bounded so `contact_length * (-n_comp) <= max_gouge_mm`.
    - Tilting away from the wall (+wall_normal) is bounded by `max_side_tilt_deg` so flank contact is preserved.
    """
    if wall_normal is None:
        dev = _angle_between_deg(cand, orig_axis)
        return (dev <= max_side_tilt_deg + 1e-3), dev

    # Orthogonalize wall_normal against orig_axis just in case
    dot_o = wall_normal[0] * orig_axis[0] + wall_normal[1] * orig_axis[1] + wall_normal[2] * orig_axis[2]
    wn = _normalize_vec3(
        (
            wall_normal[0] - dot_o * orig_axis[0],
            wall_normal[1] - dot_o * orig_axis[1],
            wall_normal[2] - dot_o * orig_axis[2],
        )
    )
    n_comp = cand[0] * wn[0] + cand[1] * wn[1] + cand[2] * wn[2]
    side_deg = math.degrees(math.asin(max(-1.0, min(1.0, abs(n_comp)))))

    # Reject inward tilt that would gouge the ruled wall beyond max_gouge_mm
    if n_comp < 0.0:
        est_gouge = contact_length_mm * (-n_comp)
        if est_gouge > max_gouge_mm + 1e-6:
            return False, side_deg

    # Reject excessive lateral deviation from the ruled flank
    if side_deg > max_side_tilt_deg + 1e-3:
        return False, side_deg

    return True, side_deg


def optimize_5axis_tool_axes(
    op_tp: OperationToolpath,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    *,
    part_mesh: Optional[tuple[list[float], list[int]] | trimesh.Trimesh] = None,
    extra_fixture_boxes: Optional[list[BoxFixture]] = None,
    holder: Optional[HolderSpec] = None,
    config: Optional[ToolAxisOptimizationConfig] = None,
    swarf_wall_normals: Optional[dict[int, tuple[float, float, float]]] = None,
    swarf_contact_length_mm: Optional[float] = None,
) -> tuple[OperationToolpath, ToolAxisOptimizationReport]:
    """Automatically tilt & smooth 5-axis tool-axis vectors to eliminate BVH collisions and rotary-limit excursions.

    Uses single-call native Rust `TriangleBvh.check_capsules_batch` acceleration across all candidate
    poses, and enforces optional Swarf ruled-wall gouge-guard limits when `swarf_gouge_guard=True`.
    """
    cfg = config or ToolAxisOptimizationConfig()
    optimized = op_tp.model_copy(deep=True)
    report = ToolAxisOptimizationReport()

    if not optimized.blocks:
        return optimized, report

    # Auto-enable Swarf gouge-guard if explicitly configured or on Swarf operations when requested
    use_swarf_guard = bool(cfg.swarf_gouge_guard)

    # Build BVH obstacles matching simulation/kinematics.py 1-to-1
    assembly = build_machine_assembly(machine, setup)
    all_boxes = list(assembly.fixture_boxes)
    if extra_fixture_boxes:
        all_boxes.extend(extra_fixture_boxes)

    fix_bvh = None
    part_bvh = None
    trunnion_bvh = None
    check_trunnion = bool(
        cfg.check_fixture_collisions
        and assembly.has_trunnion
        and assembly.five_axis_kinematics in {"AC_TABLE", "BC_TABLE", "BC_HEAD_TABLE"}
    )
    if HAS_RUST_BVH:
        if cfg.check_fixture_collisions and all_boxes:
            fv, fi = boxes_to_mesh(all_boxes)
            if fi:
                fix_bvh = _rust_sim.TriangleBvh(fv, fi)
        if check_trunnion:
            tv, ti = trunnion_cradle_mesh(assembly)
            if ti:
                trunnion_bvh = _rust_sim.TriangleBvh(tv, ti)
        if cfg.check_part_collisions and part_mesh is not None:
            if isinstance(part_mesh, trimesh.Trimesh):
                pv = np.asarray(part_mesh.vertices, dtype=np.float64).ravel().tolist()
                pi = np.asarray(part_mesh.faces, dtype=np.int64).ravel().tolist()
            else:
                pv, pi = part_mesh
            if pv and pi:
                part_bvh = _rust_sim.TriangleBvh(pv, pi)

    if holder is not None:
        flute_len = float(tool.flute_length) if tool.flute_length > 0 else assembly.flute_length_mm
        h_len = float(holder.gauge_length_mm)
        h_rad = 0.5 * max(float(holder.body_diameter_mm), float(holder.collet_diameter_mm))
        collet_r: Optional[float] = 0.5 * float(holder.collet_diameter_mm)
    else:
        flute_len = float(tool.flute_length) if tool.flute_length > 0 else assembly.flute_length_mm
        h_len = assembly.holder_length_mm
        h_rad = assembly.holder_radius_mm
        collet_r = None
    cutter_r = max(0.5, float(tool.diameter) * 0.5)
    head_r = assembly.spindle_head_radius_mm
    head_h = assembly.spindle_head_height_mm
    contact_len = float(swarf_contact_length_mm) if swarf_contact_length_mm is not None else max(8.0, min(flute_len, 24.0))

    def _eval_batch(
        poses: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
        margin: float,
    ) -> list[tuple[bool, float, str]]:
        if not poses:
            return []
        if fix_bvh is None and part_bvh is None and not check_trunnion:
            return [(False, 0.0, "") for _ in poses]
        base_res = (
            evaluate_tool_assembly_clearances_batch(
                poses,
                fix_bvh=fix_bvh,
                part_bvh=part_bvh,
                flute_length_mm=flute_len,
                holder_length_mm=h_len,
                holder_radius_mm=h_rad,
                collet_radius_mm=collet_r,
                spindle_head_radius_mm=head_r,
                spindle_head_height_mm=head_h,
                safety_margin_mm=margin,
                check_part_holder=cfg.check_part_collisions,
                check_spindle_head=cfg.check_spindle_head,
            )
            if (fix_bvh is not None or part_bvh is not None)
            else [(False, 0.0, "") for _ in poses]
        )
        if not check_trunnion:
            return base_res

        trunnion_poses: list[tuple[tuple[float, float, float], float, float, float]] = []
        for tip_p, ax_p in poses:
            a_p, b_p, c_p, _ = solve_5axis_ik_within_limits(ax_p, machine)
            trunnion_poses.append(
                (tip_p, float(a_p or 0.0), float(b_p or 0.0), float(c_p or 0.0))
            )
        tr_res = evaluate_trunnion_clearances_batch(
            trunnion_poses,
            assembly,
            trunnion_bvh=trunnion_bvh,
            cutter_radius_mm=cutter_r,
            flute_length_mm=flute_len,
            holder_length_mm=h_len,
            holder_radius_mm=h_rad,
            safety_margin_mm=margin,
        )
        merged: list[tuple[bool, float, str]] = []
        for (h1, p1, c1), (h2, p2, c2) in zip(base_res, tr_res):
            if h1 and h2:
                merged.append((True, max(p1, p2), c1 if p1 >= p2 else c2))
            elif h2:
                merged.append((True, p2, c2))
            else:
                merged.append((h1, p1, c1))
        return merged

    # Pre-pass: subdivide long 5-axis motion segments (>10 mm) whenever an intermediate point collides with BVH
    # Uses a single native batch BVH check across all candidate intermediate poses!
    if fix_bvh is not None or part_bvh is not None:
        z_top_pre = setup.wcs.origin_z + max(setup.stock.height, setup.stock.length, 20.0)
        px, py, pz = 0.0, 0.0, z_top_pre + 22.0
        pa, pb, pc = 0.0, 0.0, 0.0
        pax = (0.0, 0.0, 1.0)
        have_prev_5ax = False
        prev_b_idx_pre: Optional[int] = None
        in_rtcp_pre = False
        seg_samples: list[tuple[int, Optional[int], list[tuple[tuple[float, float, float], tuple[float, float, float]]]]] = []
        flat_pre_poses: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        pre_ranges: list[tuple[int, int, int]] = []  # (block_idx, start_in_flat, count)

        for b_idx_pre, b in enumerate(optimized.blocks):
            if b.motion == MotionType.RTCP_ON:
                in_rtcp_pre = True
                have_prev_5ax = False
                prev_b_idx_pre = None
                continue
            if b.motion == MotionType.RTCP_OFF:
                in_rtcp_pre = False
                have_prev_5ax = False
                prev_b_idx_pre = None
                continue
            if b.motion == MotionType.TOOL_CHANGE:
                pz = z_top_pre + 22.0
                pax = (0.0, 0.0, 1.0)
                have_prev_5ax = False
                prev_b_idx_pre = None
                continue
            if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                continue

            nx = px if b.x is None else float(b.x)
            ny = py if b.y is None else float(b.y)
            nz = pz if b.z is None else float(b.z)
            na = pa if b.a is None else float(b.a)
            nb = pb if b.b is None else float(b.b)
            nc = pc if b.c is None else float(b.c)
            has_5ax = (
                b.tool_axis is not None
                or b.a is not None
                or b.b is not None
                or (in_rtcp_pre and optimized.is_5axis)
            )
            if b.tool_axis is not None:
                nax = _normalize_vec3(b.tool_axis)
            elif has_5ax:
                nax = _normalize_vec3(forward_tool_axis(na, nb, nc, machine.five_axis_kinematics))
            else:
                nax = pax

            if has_5ax and have_prev_5ax and b.motion in {MotionType.LINEAR, MotionType.RAPID}:
                seg_dist = math.sqrt((nx - px) ** 2 + (ny - py) ** 2 + (nz - pz) ** 2)
                if seg_dist > 10.0:
                    n_sub = min(20, max(2, int(math.ceil(seg_dist / 6.0))))
                    s_list: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
                    for sk in range(1, n_sub):
                        t_s = sk / n_sub
                        st = (px + t_s * (nx - px), py + t_s * (ny - py), pz + t_s * (nz - pz))
                        sa_v = _normalize_vec3(
                            (
                                (1.0 - t_s) * pax[0] + t_s * nax[0],
                                (1.0 - t_s) * pax[1] + t_s * nax[1],
                                (1.0 - t_s) * pax[2] + t_s * nax[2],
                            )
                        )
                        s_list.append((st, sa_v))
                    start_f = len(flat_pre_poses)
                    flat_pre_poses.extend(s_list)
                    pre_ranges.append((b_idx_pre, start_f, len(s_list)))
                    seg_samples.append((b_idx_pre, prev_b_idx_pre, s_list))

            px, py, pz = nx, ny, nz
            pa, pb, pc = na, nb, nc
            pax = nax
            have_prev_5ax = has_5ax
            prev_b_idx_pre = b_idx_pre if has_5ax else None

        if flat_pre_poses:
            pre_res = _eval_batch(flat_pre_poses, margin=cfg.safety_margin_mm)
            hits_by_blk: dict[int, tuple[Optional[int], list[tuple[tuple[float, float, float], tuple[float, float, float]]]]] = {}
            samples_map = {bi: (pbi, sl) for bi, pbi, sl in seg_samples}
            for b_idx_pre, start_f, cnt in pre_ranges:
                if any(pre_res[k][0] for k in range(start_f, start_f + cnt)):
                    hits_by_blk[b_idx_pre] = samples_map[b_idx_pre]
            if hits_by_blk:
                remapped_normals: dict[int, tuple[float, float, float]] = {}
                subdivided_blocks: list[ToolpathBlock] = []
                for orig_idx, b in enumerate(optimized.blocks):
                    if orig_idx in hits_by_blk:
                        prev_idx_hit, s_list = hits_by_blk[orig_idx]
                        n_sub_hit = len(s_list) + 1
                        prev_wn = (
                            swarf_wall_normals.get(prev_idx_hit)
                            if (swarf_wall_normals and prev_idx_hit is not None)
                            else None
                        )
                        orig_wn = swarf_wall_normals.get(orig_idx) if swarf_wall_normals else None
                        for sk_idx, (st, sa_v) in enumerate(s_list):
                            mid_blk = b.model_copy(deep=True)
                            mid_blk.x = round(st[0], 3)
                            mid_blk.y = round(st[1], 3)
                            mid_blk.z = round(st[2], 3)
                            mid_blk.tool_axis = (round(sa_v[0], 6), round(sa_v[1], 6), round(sa_v[2], 6))
                            if sk_idx > 0:
                                mid_blk.coolant = None
                            if prev_wn is not None and orig_wn is not None:
                                t_s = (sk_idx + 1) / n_sub_hit
                                remapped_normals[len(subdivided_blocks)] = _normalize_vec3(
                                    (
                                        (1.0 - t_s) * prev_wn[0] + t_s * orig_wn[0],
                                        (1.0 - t_s) * prev_wn[1] + t_s * orig_wn[1],
                                        (1.0 - t_s) * prev_wn[2] + t_s * orig_wn[2],
                                    )
                                )
                            elif orig_wn is not None:
                                remapped_normals[len(subdivided_blocks)] = orig_wn
                            subdivided_blocks.append(mid_blk)
                        b_tail = b.model_copy(deep=True)
                        b_tail.coolant = None
                        if orig_wn is not None:
                            remapped_normals[len(subdivided_blocks)] = orig_wn
                        subdivided_blocks.append(b_tail)
                    else:
                        if swarf_wall_normals and orig_idx in swarf_wall_normals:
                            remapped_normals[len(subdivided_blocks)] = swarf_wall_normals[orig_idx]
                        subdivided_blocks.append(b)
                optimized.blocks = subdivided_blocks
                if swarf_wall_normals is not None:
                    swarf_wall_normals = remapped_normals

    # Track modal position and collect 5-axis motion entries
    z_top = setup.wcs.origin_z + max(setup.stock.height, setup.stock.length, 20.0)
    cur_x, cur_y, cur_z = 0.0, 0.0, z_top + 22.0
    cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
    cur_ax = (0.0, 0.0, 1.0)
    in_rtcp = False

    entries: list[dict[str, Any]] = []
    for b_idx, b in enumerate(optimized.blocks):
        if b.motion == MotionType.RTCP_ON:
            in_rtcp = True
            continue
        if b.motion == MotionType.RTCP_OFF:
            in_rtcp = False
            continue
        if b.motion == MotionType.TOOL_CHANGE:
            cur_z = z_top + 22.0
            cur_ax = (0.0, 0.0, 1.0)
            continue
        if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
            continue

        nx = cur_x if b.x is None else float(b.x)
        ny = cur_y if b.y is None else float(b.y)
        nz = cur_z if b.z is None else float(b.z)
        na = cur_a if b.a is None else float(b.a)
        nb = cur_b if b.b is None else float(b.b)
        nc = cur_c if b.c is None else float(b.c)

        has_5ax_info = (
            b.tool_axis is not None
            or b.a is not None
            or b.b is not None
            or (in_rtcp and optimized.is_5axis)
        )
        if b.tool_axis is not None:
            nax = _normalize_vec3(b.tool_axis)
        elif has_5ax_info:
            nax = _normalize_vec3(forward_tool_axis(na, nb, nc, machine.five_axis_kinematics))
        else:
            nax = cur_ax

        if has_5ax_info:
            entries.append(
                {
                    "b_idx": b_idx,
                    "is_cut": b.motion != MotionType.RAPID,
                    "tip": (nx, ny, nz),
                    "orig_axis": nax,
                    "axis": nax,
                    "wall_normal": swarf_wall_normals.get(b_idx) if swarf_wall_normals else None,
                    "adjusted": False,
                    "safe_with_margin": False,
                }
            )

        cur_x, cur_y, cur_z = nx, ny, nz
        cur_a, cur_b, cur_c = na, nb, nc
        cur_ax = nax

    report.blocks_checked = len(entries)
    if not entries:
        return optimized, report

    # Fill estimated ruled-wall normals for Swarf gouge-guard if not explicitly supplied
    if use_swarf_guard:
        for i, ent in enumerate(entries):
            if ent["is_cut"] and ent["wall_normal"] is None:
                ent["wall_normal"] = _estimate_swarf_wall_normal(entries, i, ent["orig_axis"])

    # Stage 1: Single batch BVH check across ALL original poses (margin=0 and safety_margin_mm)
    orig_poses = [(e["tip"], e["orig_axis"]) for e in entries]
    orig_clear_zero = _eval_batch(orig_poses, margin=0.0)
    orig_clear_margin = (
        _eval_batch(orig_poses, margin=cfg.safety_margin_mm)
        if cfg.safety_margin_mm > 0.0
        else orig_clear_zero
    )

    # Stage 2: Per-frame collision & rotary-limit optimization with single-call batch BVH candidate evaluation
    prev_a, prev_b, prev_c = 0.0, 0.0, 0.0
    prev_axis: Optional[tuple[float, float, float]] = None

    for ent_idx, ent in enumerate(entries):
        tip = ent["tip"]
        orig_axis = ent["orig_axis"]
        a_try, b_try, c_try, in_lim = solve_5axis_ik_within_limits(orig_axis, machine, prev_a, prev_b, prev_c)
        lim_bad = cfg.enforce_axis_limits and (not in_lim)
        coll_bad = orig_clear_zero[ent_idx][0]

        if not lim_bad and not coll_bad:
            ent["axis"] = orig_axis
            ent["safe_with_margin"] = not orig_clear_margin[ent_idx][0]
            if a_try is not None:
                prev_a = a_try
            if b_try is not None:
                prev_b = b_try
            prev_c = c_try
            prev_axis = orig_axis
            continue

        # Build candidate pool; enforce Swarf gouge-guard on cutting blocks before BVH batch query
        eff_max_tilt = cfg.max_tilt_change_deg if ent["is_cut"] else min(85.0, cfg.max_tilt_change_deg + 25.0)
        raw_cands = _generate_candidate_axes(orig_axis, prev_axis, machine, eff_max_tilt)

        # Pre-filter candidates by IK limits & Swarf gouge-guard so only admissible orientations enter BVH batch
        admissible: list[tuple[tuple[float, float, float], Optional[float], Optional[float], float]] = []
        swarf_rejected = 0
        for cand in raw_cands:
            if use_swarf_guard and ent["is_cut"]:
                ok_swarf, _ = _swarf_candidate_allowed(
                    cand,
                    orig_axis,
                    ent["wall_normal"],
                    contact_len,
                    cfg.swarf_max_side_tilt_deg,
                    cfg.swarf_max_gouge_mm,
                )
                if not ok_swarf:
                    swarf_rejected += 1
                    continue
            ac, bc, cc, ok_lim = solve_5axis_ik_within_limits(cand, machine, prev_a, prev_b, prev_c)
            if cfg.enforce_axis_limits and not ok_lim:
                continue
            admissible.append((cand, ac, bc, cc))

        if swarf_rejected > 0 and use_swarf_guard and ent["is_cut"]:
            report.swarf_gouge_guarded_blocks += 1

        cand_poses = [(tip, c[0]) for c in admissible]
        best_axis: Optional[tuple[float, float, float]] = None
        best_ik: Optional[tuple[Optional[float], Optional[float], float]] = None
        best_score = float("inf")
        found_with_margin = False

        margins = [cfg.safety_margin_mm, 0.0] if cfg.safety_margin_mm > 0.0 else [0.0]
        last_batch_res: list[tuple[bool, float, str]] = []
        for margin in margins:
            if not cand_poses:
                break
            batch_res = _eval_batch(cand_poses, margin=margin)
            last_batch_res = batch_res
            for (cand, ac, bc, cc), (hit, _, _) in zip(admissible, batch_res):
                if hit:
                    continue
                dev_orig = _angle_between_deg(cand, orig_axis)
                dev_prev = _angle_between_deg(cand, prev_axis) if prev_axis is not None else 0.0
                rot_step = (
                    abs((ac if ac is not None else 0.0) - prev_a)
                    + abs((bc if bc is not None else 0.0) - prev_b)
                    + 0.25 * abs(cc - prev_c)
                )
                score = dev_orig + 0.65 * dev_prev + 0.15 * rot_step
                if score < best_score:
                    best_score = score
                    best_axis = cand
                    best_ik = (ac, bc, cc)
            if best_axis is not None:
                found_with_margin = margin >= cfg.safety_margin_mm and cfg.safety_margin_mm > 0.0
                break

        if best_axis is None:
            # Fallback: pick minimum-penetration gouge-safe in-limit candidate (never violate Swarf gouge-guard!)
            if admissible:
                res_zero = last_batch_res if (margins[-1] == 0.0 and len(last_batch_res) == len(admissible)) else _eval_batch(cand_poses, margin=0.0)
                min_pen = float("inf")
                for (cand, ac, bc, cc), (_, pen, _) in zip(admissible, res_zero):
                    if pen < min_pen:
                        min_pen = pen
                        best_axis = cand
                        best_ik = (ac, bc, cc)
            if best_axis is None:
                best_axis = orig_axis if (use_swarf_guard and ent["is_cut"]) else _clamp_axis_to_machine_cone(orig_axis, machine)
                ac, bc, cc, _ = solve_5axis_ik_within_limits(best_axis, machine, prev_a, prev_b, prev_c)
                best_ik = (ac, bc, cc)

        ent["axis"] = best_axis
        ent["adjusted"] = True
        ent["safe_with_margin"] = found_with_margin
        report.blocks_adjusted += 1
        if coll_bad:
            report.collision_fixes += 1
        if lim_bad:
            report.limit_fixes += 1

        if best_ik is not None:
            if best_ik[0] is not None:
                prev_a = best_ik[0]
            if best_ik[1] is not None:
                prev_b = best_ik[1]
            prev_c = best_ik[2]
        prev_axis = best_axis

    # Stage 3: Collision-verified spherical Laplacian smoothing (batched per pass)
    if cfg.smoothing_passes > 0 and len(entries) >= 3:
        for _ in range(cfg.smoothing_passes):
            proposals: list[tuple[int, tuple[float, float, float], float]] = []
            for i in range(1, len(entries) - 1):
                if not (entries[i - 1]["is_cut"] and entries[i]["is_cut"] and entries[i + 1]["is_cut"]):
                    continue
                v_prev = entries[i - 1]["axis"]
                v_cur = entries[i]["axis"]
                v_next = entries[i + 1]["axis"]
                avg = _normalize_vec3(
                    (
                        0.25 * v_prev[0] + 0.5 * v_cur[0] + 0.25 * v_next[0],
                        0.25 * v_prev[1] + 0.5 * v_cur[1] + 0.25 * v_next[1],
                        0.25 * v_prev[2] + 0.5 * v_cur[2] + 0.25 * v_next[2],
                    )
                )
                if _angle_between_deg(avg, entries[i]["orig_axis"]) > cfg.max_tilt_change_deg + 1e-3:
                    continue
                if use_swarf_guard:
                    ok_sw, _ = _swarf_candidate_allowed(
                        avg,
                        entries[i]["orig_axis"],
                        entries[i]["wall_normal"],
                        contact_len,
                        cfg.swarf_max_side_tilt_deg,
                        cfg.swarf_max_gouge_mm,
                    )
                    if not ok_sw:
                        continue
                eff_m = cfg.safety_margin_mm if entries[i]["safe_with_margin"] else 0.0
                proposals.append((i, avg, eff_m))

            # Batch BVH check split into margin=0 and margin=safety_margin_mm groups
            safe_map: dict[int, bool] = {}
            for m_val in ({cfg.safety_margin_mm, 0.0} if cfg.safety_margin_mm > 0.0 else {0.0}):
                grp = [(i, avg) for i, avg, em in proposals if abs(em - m_val) < 1e-9]
                if not grp:
                    continue
                res_g = _eval_batch([(entries[i]["tip"], avg) for i, avg in grp], margin=m_val)
                for (i, _), (hit, _, _) in zip(grp, res_g):
                    safe_map[i] = not hit

            prop_by_i = {i: avg for i, avg, _ in proposals}
            proposed = [e["axis"] for e in entries]
            s_prev_a, s_prev_b, s_prev_c = 0.0, 0.0, 0.0
            for i in range(len(entries)):
                if i in prop_by_i and safe_map.get(i, False):
                    avg = prop_by_i[i]
                    sa, sb, sc, ok_lim = solve_5axis_ik_within_limits(avg, machine, s_prev_a, s_prev_b, s_prev_c)
                    if (not cfg.enforce_axis_limits) or ok_lim:
                        if _angle_between_deg(avg, entries[i]["axis"]) > 0.05:
                            report.smoothed_blocks += 1
                        proposed[i] = avg
                        if sa is not None:
                            s_prev_a = sa
                        if sb is not None:
                            s_prev_b = sb
                        s_prev_c = sc
                        continue
                sa, sb, sc, _ = solve_5axis_ik_within_limits(proposed[i], machine, s_prev_a, s_prev_b, s_prev_c)
                if sa is not None:
                    s_prev_a = sa
                if sb is not None:
                    s_prev_b = sb
                s_prev_c = sc
            for i, vec in enumerate(proposed):
                entries[i]["axis"] = vec

    # Stage 4: Slew-rate clamping between adjacent cutting frames (when safe and within tilt & Swarf bounds)
    if len(entries) >= 2 and cfg.max_step_deg > 0.0:
        s_prev_a, s_prev_b, s_prev_c = 0.0, 0.0, 0.0
        for i in range(len(entries)):
            if i > 0 and entries[i - 1]["is_cut"] and entries[i]["is_cut"]:
                v_prev = entries[i - 1]["axis"]
                v_cur = entries[i]["axis"]
                ang = _angle_between_deg(v_prev, v_cur)
                if ang > cfg.max_step_deg:
                    frac = cfg.max_step_deg / max(ang, 1e-6)
                    cand = _normalize_vec3(
                        (
                            (1.0 - frac) * v_prev[0] + frac * v_cur[0],
                            (1.0 - frac) * v_prev[1] + frac * v_cur[1],
                            (1.0 - frac) * v_prev[2] + frac * v_cur[2],
                        )
                    )
                    swarf_ok = True
                    if use_swarf_guard:
                        swarf_ok, _ = _swarf_candidate_allowed(
                            cand,
                            entries[i]["orig_axis"],
                            entries[i]["wall_normal"],
                            contact_len,
                            cfg.swarf_max_side_tilt_deg,
                            cfg.swarf_max_gouge_mm,
                        )
                    if swarf_ok and _angle_between_deg(cand, entries[i]["orig_axis"]) <= cfg.max_tilt_change_deg + 1e-3:
                        sa, sb, sc, ok_lim = solve_5axis_ik_within_limits(cand, machine, s_prev_a, s_prev_b, s_prev_c)
                        eff_m = cfg.safety_margin_mm if entries[i]["safe_with_margin"] else 0.0
                        hit, _, _ = _eval_batch([(entries[i]["tip"], cand)], margin=eff_m)[0]
                        if (not cfg.enforce_axis_limits or ok_lim) and not hit:
                            entries[i]["axis"] = cand
                            if sa is not None:
                                s_prev_a = sa
                            if sb is not None:
                                s_prev_b = sb
                            s_prev_c = sc
                            continue
            sa, sb, sc, _ = solve_5axis_ik_within_limits(entries[i]["axis"], machine, s_prev_a, s_prev_b, s_prev_c)
            if sa is not None:
                s_prev_a = sa
            if sb is not None:
                s_prev_b = sb
            s_prev_c = sc

    # Final continuous IK solve, write-back, and single-batch post-verification metrics
    final_poses = [(e["tip"], _normalize_vec3(e["axis"])) for e in entries]
    final_clear = _eval_batch(final_poses, margin=0.0)

    prev_a, prev_b, prev_c = 0.0, 0.0, 0.0
    prev_final_axis: Optional[tuple[float, float, float]] = None
    max_tilt_chg = 0.0
    max_step = 0.0
    max_swarf_side = 0.0

    for ent_idx, ent in enumerate(entries):
        vec = final_poses[ent_idx][1]
        af, bf, cf, ok_lim = solve_5axis_ik_within_limits(vec, machine, prev_a, prev_b, prev_c)
        hit, _, _ = final_clear[ent_idx]
        if hit:
            report.remaining_collisions += 1
        if cfg.enforce_axis_limits and not ok_lim:
            report.remaining_limit_violations += 1

        blk = optimized.blocks[ent["b_idx"]]
        blk.tool_axis = (round(vec[0], 6), round(vec[1], 6), round(vec[2], 6))
        blk.a = af
        blk.b = bf
        blk.c = cf

        tilt_chg = _angle_between_deg(vec, ent["orig_axis"])
        if tilt_chg > max_tilt_chg:
            max_tilt_chg = tilt_chg
        if use_swarf_guard and ent["is_cut"]:
            _, side_d = _swarf_candidate_allowed(
                vec,
                ent["orig_axis"],
                ent["wall_normal"],
                contact_len,
                cfg.swarf_max_side_tilt_deg,
                cfg.swarf_max_gouge_mm,
            )
            if side_d > max_swarf_side:
                max_swarf_side = side_d
        if prev_final_axis is not None and ent["is_cut"]:
            step_ang = _angle_between_deg(vec, prev_final_axis)
            if step_ang > max_step:
                max_step = step_ang

        if af is not None:
            prev_a = af
        if bf is not None:
            prev_b = bf
        prev_c = cf
        prev_final_axis = vec

    report.max_tilt_change_deg = round(max_tilt_chg, 3)
    report.max_angular_step_deg = round(max_step, 3)
    report.max_swarf_side_deviation_deg = round(max_swarf_side, 3)
    if report.remaining_collisions > 0:
        guard_note = (
            f" (Swarf gouge-guard active: max side tilt {cfg.swarf_max_side_tilt_deg} deg, max gouge {cfg.swarf_max_gouge_mm} mm)"
            if use_swarf_guard
            else ""
        )
        msg = (
            f"5-axis tilt optimizer left {report.remaining_collisions} collision block(s) "
            f"within max_tilt_change_deg={cfg.max_tilt_change_deg}{guard_note}."
        )
        report.warnings.append(msg)
        optimized.warnings.append(msg)
    if report.remaining_limit_violations > 0:
        msg = f"5-axis tilt optimizer left {report.remaining_limit_violations} rotary-limit violation(s)."
        report.warnings.append(msg)
        optimized.warnings.append(msg)

    if cfg.enable_rewind_retract:
        optimized, rw_events, rw_blocks = _insert_and_verify_collision_free_rewind(
            optimized,
            setup,
            tool,
            machine,
            part_mesh=part_mesh,
            extra_fixture_boxes=extra_fixture_boxes,
            tridexel_stock=None,
            holder=holder,
            cfg=cfg,
            report=report,
        )
        report.rewind_events = rw_events
        report.rewind_blocks_inserted = rw_blocks

    optimized.recompute_metrics()
    return optimized, report


def check_tool_assembly_against_tridexel(
    tip: tuple[float, float, float],
    axis: tuple[float, float, float],
    tool: ToolSpec,
    tridexel_stock: Any,
    *,
    holder: Optional[HolderSpec] = None,
    safety_margin_mm: float = 0.75,
    axial_steps: int = 5,
    radial_samples: int = 8,
) -> tuple[bool, float]:
    """Check tool holder / shank clearance against a Rust `TriDexelStock` IPW.

    Samples concentric rings along the holder/collet envelope starting above the flute length.
    Returns (has_collision, deepest_penetration_mm).
    """
    if tridexel_stock is None or not hasattr(tridexel_stock, "is_point_inside"):
        return False, 0.0
    tx, ty, tz = float(tip[0]), float(tip[1]), float(tip[2])
    if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz) and math.isfinite(float(safety_margin_mm))):
        raise ValueError("Non-finite tip coordinates or safety_margin_mm in check_tool_assembly_against_tridexel")
    tip = (tx, ty, tz)

    ax = _normalize_vec3(axis)
    # Build orthonormal basis (u, v) perpendicular to tool axis
    ref = (1.0, 0.0, 0.0) if abs(ax[0]) < 0.85 else (0.0, 1.0, 0.0)
    ux = ax[1] * ref[2] - ax[2] * ref[1]
    uy = ax[2] * ref[0] - ax[0] * ref[2]
    uz = ax[0] * ref[1] - ax[1] * ref[0]
    u = _normalize_vec3((ux, uy, uz))
    v = _normalize_vec3(
        (
            ax[1] * u[2] - ax[2] * u[1],
            ax[2] * u[0] - ax[0] * u[2],
            ax[0] * u[1] - ax[1] * u[0],
        )
    )

    flute_len = max(4.0, float(tool.flute_length) if tool.flute_length > 0 else 20.0)
    if holder is not None:
        h_len = max(12.0, float(holder.gauge_length_mm))
        h_r = 0.5 * max(float(holder.body_diameter_mm), float(holder.collet_diameter_mm)) + safety_margin_mm
    else:
        h_len = max(18.0, float(getattr(tool, "holder_length", 35.0) or 35.0))
        h_r = max(10.0, float(getattr(tool, "holder_diameter", 26.0) or 26.0) * 0.5) + safety_margin_mm

    n_ax = max(2, int(axial_steps))
    n_rad = max(4, int(radial_samples))
    hit = False
    max_pen = 0.0

    for si in range(n_ax):
        d = flute_len + (h_len * (si + 0.5)) / n_ax
        cx = tip[0] + d * ax[0]
        cy = tip[1] + d * ax[1]
        cz = tip[2] + d * ax[2]
        if tridexel_stock.is_point_inside(cx, cy, cz):
            hit = True
            max_pen = max(max_pen, h_r)
            continue
        for ri in range(n_rad):
            ang = (2.0 * math.pi * ri) / n_rad
            ca, sa = math.cos(ang), math.sin(ang)
            px = cx + h_r * (ca * u[0] + sa * v[0])
            py = cy + h_r * (ca * u[1] + sa * v[1])
            pz = cz + h_r * (ca * u[2] + sa * v[2])
            if tridexel_stock.is_point_inside(px, py, pz):
                hit = True
                # Estimate radial penetration conservatively
                max_pen = max(max_pen, safety_margin_mm + 0.5)
    return hit, round(max_pen, 3)


def _wrap_axis_into_limits(val: float, lim_min: float, lim_max: float) -> tuple[float, bool]:
    """Wrap a rotary angle (deg) by +/-360 multiples into [lim_min, lim_max] if reachable."""
    if lim_min - 1e-6 <= val <= lim_max + 1e-6:
        return round(val, 3), False
    best = val
    best_dist = float("inf")
    found = False
    for k in range(-6, 7):
        cand = val + 360.0 * k
        if lim_min - 1e-6 <= cand <= lim_max + 1e-6:
            d = abs(cand)
            if d < best_dist:
                best_dist = d
                best = cand
                found = True
    if found:
        return round(best, 3), True
    return round(max(lim_min, min(lim_max, val)), 3), True


def insert_5axis_rewind_retract_moves(
    op_tp: OperationToolpath,
    machine: MachineProfile,
    *,
    retract_distance_mm: float = 15.0,
    clearance_z_mm: float = 10.0,
    max_axis_jump_deg: float = 90.0,
    min_safe_z_mm: Optional[float] = None,
    setup: Optional[SetupSpec] = None,
    tool: Optional[ToolSpec] = None,
    extra_fixture_boxes: Optional[list[BoxFixture]] = None,
    fixture_boxes: Optional[list[Any]] = None,
    part_mesh: Optional[tuple[list[float], list[int]] | trimesh.Trimesh] = None,
    tridexel_stock: Any = None,
    holder: Optional[HolderSpec] = None,
    safety_margin_mm: float = 2.0,
    strict: bool = False,
) -> tuple[OperationToolpath, int, int]:
    """Detect A/B/C rotary-limit excursions or large flips and insert safe retract -> rewind -> return moves.

    Always elevates transverse G00 rewind transitions above the full retract + clearance envelope
    (`max_z_seen + retract_distance_mm + clearance_z_mm`) AND above any supplied setup/extra fixtures,
    part mesh, or stock via continuous swept verification so direct calls never rapid through clamps.

    Returns (updated_toolpath, rewind_events_count, inserted_blocks_count).
    """
    if not op_tp.blocks:
        return op_tp, 0, 0
    for pname, pval in (
        ("retract_distance_mm", retract_distance_mm),
        ("clearance_z_mm", clearance_z_mm),
        ("max_axis_jump_deg", max_axis_jump_deg),
        ("safety_margin_mm", safety_margin_mm),
    ):
        if not math.isfinite(float(pval)):
            raise ValueError(f"Non-finite {pname} in insert_5axis_rewind_retract_moves")
    if min_safe_z_mm is not None and not math.isfinite(float(min_safe_z_mm)):
        raise ValueError("Non-finite min_safe_z_mm in insert_5axis_rewind_retract_moves")
    retract_distance_mm = max(1.0, float(retract_distance_mm))
    clearance_z_mm = max(0.0, float(clearance_z_mm))
    max_axis_jump_deg = max(5.0, float(max_axis_jump_deg))
    safety_margin_mm = max(0.0, float(safety_margin_mm))

    lim = machine.axis_limits
    c_min = -360.0 if not lim.c_continuous else min(-360.0, float(lim.a_min) - 360.0)
    c_max = 360.0 if not lim.c_continuous else max(360.0, float(lim.a_max) + 360.0)
    if not lim.c_continuous:
        c_min = float(getattr(lim, "c_min", -360.0))
        c_max = float(getattr(lim, "c_max", 360.0))

    max_z_seen = max(
        (float(b.z) for b in op_tp.blocks if b.z is not None),
        default=25.0,
    )
    # Full 5-axis rotary rewind clearance: retract withdrawal + clearance above highest machined Z
    # ensures tilted/inverted rotary transfers clear overhead clamps (e.g. Z=20 clamp above Z=10 cuts).
    safe_z_floor = max_z_seen + retract_distance_mm + clearance_z_mm
    if min_safe_z_mm is not None:
        safe_z_floor = max(safe_z_floor, float(min_safe_z_mm))

    # Collect obstacle boxes from setup, extra_fixture_boxes, fixture_boxes, and part_mesh
    obs_boxes: list[BoxFixture] = []
    if setup is not None:
        try:
            obs_boxes.extend(build_machine_assembly(machine, setup).fixture_boxes)
        except Exception:
            pass
    if extra_fixture_boxes:
        obs_boxes.extend(extra_fixture_boxes)
    if fixture_boxes:
        for fb in fixture_boxes:
            if isinstance(fb, BoxFixture):
                obs_boxes.append(fb)
            elif isinstance(fb, dict) and "bmin" in fb and "bmax" in fb:
                bmn = tuple(float(v) for v in fb["bmin"])
                bmx = tuple(float(v) for v in fb["bmax"])
                obs_boxes.append(
                    BoxFixture(
                        name=str(fb.get("name") or "fixture"),
                        bmin=(bmn[0], bmn[1], bmn[2]),
                        bmax=(bmx[0], bmx[1], bmx[2]),
                    )
                )

    cutter_r = max(3.0, float(tool.diameter) * 0.5) if tool is not None else 5.0
    max_obs_z = max((float(bx.bmax[2]) for bx in obs_boxes), default=float("-inf"))
    if part_mesh is not None:
        if isinstance(part_mesh, trimesh.Trimesh) and len(part_mesh.vertices) > 0:
            max_obs_z = max(max_obs_z, float(np.max(part_mesh.vertices[:, 2])))
        elif isinstance(part_mesh, tuple) and part_mesh[0]:
            max_obs_z = max(max_obs_z, float(max(part_mesh[0][2::3])))
    if math.isfinite(max_obs_z):
        safe_z_floor = max(safe_z_floor, max_obs_z + cutter_r + safety_margin_mm + max(clearance_z_mm, 5.0))

    def _build_with_floor(z_floor: float) -> tuple[OperationToolpath, int, int]:
        out_blocks: list[ToolpathBlock] = []
        rewind_events = 0
        inserted_blocks = 0

        px, py, pz = 0.0, 0.0, z_floor
        pa, pb, pc = 0.0, 0.0, 0.0
        p_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
        have_motion = False
        cur_feed = 600.0

        for b in op_tp.blocks:
            if b.feed is not None and b.feed > 0:
                cur_feed = float(b.feed)
            if b.motion == MotionType.TOOL_CHANGE:
                out_blocks.append(b)
                have_motion = False
                pa, pb, pc = 0.0, 0.0, 0.0
                p_axis = (0.0, 0.0, 1.0)
                continue
            if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                out_blocks.append(b)
                continue

            nx = px if b.x is None else float(b.x)
            ny = py if b.y is None else float(b.y)
            nz = pz if b.z is None else float(b.z)
            na = pa if b.a is None else float(b.a)
            nb = pb if b.b is None else float(b.b)
            nc = pc if b.c is None else float(b.c)
            if not all(math.isfinite(v) for v in (nx, ny, nz, na, nb, nc)):
                raise ValueError("Non-finite coordinate or rotary angle in 5-axis toolpath block")
            has_rotary = (b.a is not None) or (b.b is not None) or (b.c is not None)
            if b.tool_axis is not None:
                n_axis = _normalize_vec3(b.tool_axis)
            elif has_rotary:
                n_axis = _normalize_vec3(forward_tool_axis(na, nb, nc, machine.five_axis_kinematics))
            else:
                n_axis = p_axis

            need_rewind = False
            tilt_clamped = False
            reason_parts: list[str] = []

            if b.c is not None and not lim.c_continuous and (nc < c_min - 1e-3 or nc > c_max + 1e-3):
                wrapped_c, _ = _wrap_axis_into_limits(nc, c_min, c_max)
                nc = wrapped_c
                need_rewind = True
                reason_parts.append("C-limit")

            if b.a is not None and (na < float(lim.a_min) - 1e-3 or na > float(lim.a_max) + 1e-3):
                na = round(max(float(lim.a_min), min(float(lim.a_max), na)), 3)
                need_rewind = True
                tilt_clamped = True
                reason_parts.append("A-limit")

            if b.b is not None and (nb < float(lim.b_min) - 1e-3 or nb > float(lim.b_max) + 1e-3):
                nb = round(max(float(lim.b_min), min(float(lim.b_max), nb)), 3)
                need_rewind = True
                tilt_clamped = True
                reason_parts.append("B-limit")

            if tilt_clamped:
                n_axis = _normalize_vec3(forward_tool_axis(na, nb, nc, machine.five_axis_kinematics))

            if have_motion and b.motion == MotionType.LINEAR:
                dc = abs(nc - pc) if b.c is not None else 0.0
                da = abs(na - pa) if b.a is not None else 0.0
                db = abs(nb - pb) if b.b is not None else 0.0
                if max(dc, da, db) > float(max_axis_jump_deg):
                    need_rewind = True
                    reason_parts.append(f"jump={round(max(dc, da, db), 1)}deg")

            if need_rewind and have_motion:
                rx = px + float(retract_distance_mm) * p_axis[0]
                ry = py + float(retract_distance_mm) * p_axis[1]
                rz_pure = pz + float(retract_distance_mm) * p_axis[2]
                rz_safe = max(z_floor, rz_pure)
                ax_x = nx + float(retract_distance_mm) * n_axis[0]
                ax_y = ny + float(retract_distance_mm) * n_axis[1]
                ax_z_pure = nz + float(retract_distance_mm) * n_axis[2]
                ax_z_safe = max(z_floor, ax_z_pure)

                tag = ",".join(reason_parts) or "rewind"
                out_blocks.append(
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        x=round(rx, 3),
                        y=round(ry, 3),
                        z=round(rz_pure, 3),
                        a=round(pa, 3) if b.a is not None else None,
                        b=round(pb, 3) if b.b is not None else None,
                        c=round(pc, 3) if b.c is not None else None,
                        tool_axis=p_axis if b.tool_axis is not None else None,
                        comment=f"5X REWIND RETRACT ({tag})",
                    )
                )
                added_here = 1
                if rz_safe > rz_pure + 1e-3:
                    out_blocks.append(
                        ToolpathBlock(
                            motion=MotionType.RAPID,
                            x=round(rx, 3),
                            y=round(ry, 3),
                            z=round(rz_safe, 3),
                            a=round(pa, 3) if b.a is not None else None,
                            b=round(pb, 3) if b.b is not None else None,
                            c=round(pc, 3) if b.c is not None else None,
                            tool_axis=p_axis if b.tool_axis is not None else None,
                        )
                    )
                    added_here += 1
                out_blocks.append(
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        x=round(ax_x, 3),
                        y=round(ax_y, 3),
                        z=round(ax_z_safe, 3),
                        a=round(na, 3) if b.a is not None else None,
                        b=round(nb, 3) if b.b is not None else None,
                        c=round(nc, 3) if b.c is not None else None,
                        tool_axis=n_axis if b.tool_axis is not None else None,
                        comment=f"5X REWIND ROTATE ({tag})",
                    )
                )
                added_here += 1
                if ax_z_safe > ax_z_pure + 1e-3:
                    out_blocks.append(
                        ToolpathBlock(
                            motion=MotionType.RAPID,
                            x=round(ax_x, 3),
                            y=round(ax_y, 3),
                            z=round(ax_z_pure, 3),
                            a=round(na, 3) if b.a is not None else None,
                            b=round(nb, 3) if b.b is not None else None,
                            c=round(nc, 3) if b.c is not None else None,
                            tool_axis=n_axis if b.tool_axis is not None else None,
                        )
                    )
                    added_here += 1
                rewind_events += 1
                inserted_blocks += added_here

                b_new = b.model_copy(
                    update={
                        "x": round(nx, 3),
                        "y": round(ny, 3),
                        "z": round(nz, 3),
                        "a": round(na, 3) if b.a is not None else None,
                        "b": round(nb, 3) if b.b is not None else None,
                        "c": round(nc, 3) if b.c is not None else None,
                        "tool_axis": (round(n_axis[0], 6), round(n_axis[1], 6), round(n_axis[2], 6))
                        if (b.tool_axis is not None or tilt_clamped)
                        else None,
                        "feed": b.feed if b.feed is not None else cur_feed,
                        "comment": b.comment or "5X REWIND RETURN",
                    }
                )
                out_blocks.append(b_new)
            else:
                if need_rewind:
                    b = b.model_copy(
                        update={
                            "a": round(na, 3) if b.a is not None else None,
                            "b": round(nb, 3) if b.b is not None else None,
                            "c": round(nc, 3) if b.c is not None else None,
                            "tool_axis": (round(n_axis[0], 6), round(n_axis[1], 6), round(n_axis[2], 6))
                            if (b.tool_axis is not None or tilt_clamped)
                            else None,
                        }
                    )
                out_blocks.append(b)

            px, py, pz = nx, ny, nz
            pa, pb, pc = na, nb, nc
            p_axis = n_axis
            have_motion = True

        updated = op_tp.model_copy(update={"blocks": out_blocks})
        if rewind_events > 0:
            updated.recompute_metrics()
        return updated, rewind_events, inserted_blocks

    # If obstacle geometry was supplied directly, continuously audit G00 rewind transitions & elevate if needed
    has_obs = bool(obs_boxes or part_mesh is not None or tridexel_stock is not None)
    if has_obs:
        from opencam.models.tools import ToolCategory

        eff_setup = setup or SetupSpec(id="direct_rewind", name="Direct Rewind")
        eff_tool = tool or ToolSpec(
            id=op_tp.tool_id or "T1",
            number=op_tp.tool_number or 1,
            offset=op_tp.tool_offset or 1,
            name="Default 5X Tool",
            category=ToolCategory.BALLMILL,
            diameter=cutter_r * 2.0,
            flute_length=25.0,
            holder_diameter=max(cutter_r * 4.0, 24.0),
            holder_length=45.0,
        )
        eff_cfg = ToolAxisOptimizationConfig(
            safety_margin_mm=safety_margin_mm,
            rewind_retract_distance_mm=retract_distance_mm,
            rewind_clearance_z_mm=clearance_z_mm,
            max_rotary_jump_deg=max_axis_jump_deg,
        )
        best_res = _build_with_floor(safe_z_floor)
        if best_res[1] == 0:
            return best_res
        best_rapid_hits = 10**9
        best_total_hits = 10**9
        for extra_lift in (0.0, 15.0, 35.0, 70.0, 120.0):
            cand = _build_with_floor(safe_z_floor + extra_lift)
            total_hits, rapid_hits, _ = _audit_5axis_continuous_trajectory(
                cand[0],
                eff_setup,
                eff_tool,
                machine,
                part_mesh=part_mesh,
                extra_fixture_boxes=obs_boxes,
                tridexel_stock=tridexel_stock,
                holder=holder,
                cfg=eff_cfg,
            )
            if (rapid_hits, total_hits) < (best_rapid_hits, best_total_hits):
                best_rapid_hits = rapid_hits
                best_total_hits = total_hits
                best_res = cand
            if rapid_hits == 0 and total_hits == 0:
                break
        if best_rapid_hits > 0 or best_total_hits > 0:
            warn_msg = (
                f"REWIND_COLLISION_BLOCKED: 5-axis rewind retract still collides with obstacle/fixture "
                f"across all tested clearance heights (rapid_hits={best_rapid_hits}, total_hits={best_total_hits})"
            )
            if strict:
                raise ValueError(warn_msg)
            flagged_tp = best_res[0].model_copy(
                update={
                    "collision_free": False,
                    "rewind_blocked": True,
                    "warnings": [*best_res[0].warnings, warn_msg],
                }
            )
            return flagged_tp, best_res[1], best_res[2]
        return best_res

    return _build_with_floor(safe_z_floor)


def _audit_5axis_continuous_trajectory(
    op_tp: OperationToolpath,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    *,
    part_mesh: Optional[tuple[list[float], list[int]] | trimesh.Trimesh] = None,
    extra_fixture_boxes: Optional[list[BoxFixture]] = None,
    tridexel_stock: Any = None,
    holder: Optional[HolderSpec] = None,
    cfg: ToolAxisOptimizationConfig,
) -> tuple[int, int, float]:
    """Continuously verify ALL 5-axis trajectory segments (including G00 rapid moves) against
    fixtures, part mesh, trunnion, and optional TriDexel stock.

    Returns (total_colliding_blocks, rapid_colliding_blocks, max_obstacle_z_mm).
    """
    assembly = build_machine_assembly(machine, setup)
    all_boxes = list(assembly.fixture_boxes)
    if extra_fixture_boxes:
        all_boxes.extend(extra_fixture_boxes)

    max_obs_z = max((float(bx.bmax[2]) for bx in all_boxes), default=float(setup.wcs.origin_z))

    fix_bvh = None
    part_bvh = None
    trunnion_bvh = None
    check_trunnion = bool(
        cfg.check_fixture_collisions
        and assembly.has_trunnion
        and assembly.five_axis_kinematics in {"AC_TABLE", "BC_TABLE", "BC_HEAD_TABLE"}
    )
    if HAS_RUST_BVH:
        if cfg.check_fixture_collisions and all_boxes:
            fv, fi = boxes_to_mesh(all_boxes)
            if fi:
                fix_bvh = _rust_sim.TriangleBvh(fv, fi)
        if check_trunnion:
            tv, ti = trunnion_cradle_mesh(assembly)
            if ti:
                trunnion_bvh = _rust_sim.TriangleBvh(tv, ti)
        if cfg.check_part_collisions and part_mesh is not None:
            if isinstance(part_mesh, trimesh.Trimesh):
                pv = np.asarray(part_mesh.vertices, dtype=np.float64).ravel().tolist()
                pi = np.asarray(part_mesh.faces, dtype=np.int64).ravel().tolist()
            else:
                pv, pi = part_mesh
            if pv and pi:
                part_bvh = _rust_sim.TriangleBvh(pv, pi)
                pv_z = pv[2::3]
                if pv_z:
                    max_obs_z = max(max_obs_z, float(max(pv_z)))

    if fix_bvh is None and part_bvh is None and trunnion_bvh is None and tridexel_stock is None:
        return 0, 0, max_obs_z

    if holder is not None:
        flute_len = float(tool.flute_length) if tool.flute_length > 0 else assembly.flute_length_mm
        h_len = float(holder.gauge_length_mm)
        h_rad = 0.5 * max(float(holder.body_diameter_mm), float(holder.collet_diameter_mm))
        collet_r: Optional[float] = 0.5 * float(holder.collet_diameter_mm)
    else:
        flute_len = float(tool.flute_length) if tool.flute_length > 0 else assembly.flute_length_mm
        h_len = assembly.holder_length_mm
        h_rad = assembly.holder_radius_mm
        collet_r = None
    cutter_r = max(0.5, float(tool.diameter) * 0.5)
    head_r = assembly.spindle_head_radius_mm
    head_h = assembly.spindle_head_height_mm
    lin_step = max(0.5, min(2.0, cutter_r * 0.5))

    # Build continuous samples for EVERY motion segment (including RAPID G00 moves)
    z_top = setup.wcs.origin_z + max(setup.stock.height, setup.stock.length, 20.0)
    px, py, pz = 0.0, 0.0, z_top + 22.0
    pa, pb, pc = 0.0, 0.0, 0.0
    pax = (0.0, 0.0, 1.0)
    have_prev = False

    sample_poses: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    sample_meta: list[tuple[int, bool]] = []  # (block_idx, is_rapid)

    for b_idx, b in enumerate(op_tp.blocks):
        if b.motion == MotionType.TOOL_CHANGE:
            pz = z_top + 22.0
            pax = (0.0, 0.0, 1.0)
            have_prev = False
            continue
        if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
            continue
        nx = px if b.x is None else float(b.x)
        ny = py if b.y is None else float(b.y)
        nz = pz if b.z is None else float(b.z)
        na = pa if b.a is None else float(b.a)
        nb = pb if b.b is None else float(b.b)
        nc = pc if b.c is None else float(b.c)
        has_rot = (b.a is not None) or (b.b is not None) or (b.c is not None)
        if b.tool_axis is not None:
            nax = _normalize_vec3(b.tool_axis)
        elif has_rot:
            nax = _normalize_vec3(forward_tool_axis(na, nb, nc, machine.five_axis_kinematics))
        else:
            nax = pax

        is_rapid = b.motion == MotionType.RAPID
        if have_prev:
            dist = math.sqrt((nx - px) ** 2 + (ny - py) ** 2 + (nz - pz) ** 2)
            ang = max(abs(na - pa), abs(nb - pb), abs(nc - pc), _angle_between_deg(pax, nax))
            n_sub = max(1, int(math.ceil(dist / lin_step)), int(math.ceil(ang / 5.0)))
            n_sub = min(n_sub, 256)
            for s in range(1, n_sub + 1):
                t = s / n_sub
                st = (px + t * (nx - px), py + t * (ny - py), pz + t * (nz - pz))
                if has_rot and b.tool_axis is None:
                    sa = _normalize_vec3(
                        forward_tool_axis(
                            pa + t * (na - pa),
                            pb + t * (nb - pb),
                            pc + t * (nc - pc),
                            machine.five_axis_kinematics,
                        )
                    )
                else:
                    sa = _normalize_vec3(
                        (
                            (1.0 - t) * pax[0] + t * nax[0],
                            (1.0 - t) * pax[1] + t * nax[1],
                            (1.0 - t) * pax[2] + t * nax[2],
                        )
                    )
                sample_poses.append((st, sa))
                sample_meta.append((b_idx, is_rapid))
        else:
            sample_poses.append(((nx, ny, nz), nax))
            sample_meta.append((b_idx, is_rapid))

        px, py, pz = nx, ny, nz
        pa, pb, pc = na, nb, nc
        pax = nax
        have_prev = True

    if not sample_poses:
        return 0, 0, max_obs_z

    colliding_blocks: set[int] = set()
    rapid_colliding_blocks: set[int] = set()

    # 1) Holder + spindle-head collision check against fixtures & part mesh
    if fix_bvh is not None or part_bvh is not None:
        base_res = evaluate_tool_assembly_clearances_batch(
            sample_poses,
            fix_bvh=fix_bvh,
            part_bvh=part_bvh,
            flute_length_mm=flute_len,
            holder_length_mm=h_len,
            holder_radius_mm=h_rad,
            collet_radius_mm=collet_r,
            spindle_head_radius_mm=head_r,
            spindle_head_height_mm=head_h,
            safety_margin_mm=cfg.safety_margin_mm,
            check_part_holder=cfg.check_part_collisions,
            check_spindle_head=cfg.check_spindle_head,
        )
        for (b_idx, is_rap), (hit, _, _) in zip(sample_meta, base_res):
            if hit:
                colliding_blocks.add(b_idx)
                if is_rap:
                    rapid_colliding_blocks.add(b_idx)

    # 2) Full cutter-body (tip -> flute_len) continuous check against fixtures (all moves) & part (rapid G00)
    if fix_bvh is not None:
        cutter_caps = [
            (
                (t[0], t[1], t[2]),
                (t[0] + ax[0] * flute_len, t[1] + ax[1] * flute_len, t[2] + ax[2] * flute_len),
                cutter_r + cfg.safety_margin_mm,
            )
            for t, ax in sample_poses
        ]
        fix_cut_res = fix_bvh.check_capsules_batch(cutter_caps)
        for (b_idx, is_rap), (hit, _, _) in zip(sample_meta, fix_cut_res):
            if hit:
                colliding_blocks.add(b_idx)
                if is_rap:
                    rapid_colliding_blocks.add(b_idx)

    if part_bvh is not None:
        rapid_indices = [k for k, (_, is_rap) in enumerate(sample_meta) if is_rap]
        if rapid_indices:
            rap_caps = [
                (
                    (sample_poses[k][0][0], sample_poses[k][0][1], sample_poses[k][0][2]),
                    (
                        sample_poses[k][0][0] + sample_poses[k][1][0] * flute_len,
                        sample_poses[k][0][1] + sample_poses[k][1][1] * flute_len,
                        sample_poses[k][0][2] + sample_poses[k][1][2] * flute_len,
                    ),
                    cutter_r,
                )
                for k in rapid_indices
            ]
            part_rap_res = part_bvh.check_capsules_batch(rap_caps)
            for k_idx, (hit, _, _) in zip(rapid_indices, part_rap_res):
                if hit:
                    b_idx = sample_meta[k_idx][0]
                    colliding_blocks.add(b_idx)
                    rapid_colliding_blocks.add(b_idx)

    # 3) Optional TriDexel stock rapid-entry / holder check
    if tridexel_stock is not None and hasattr(tridexel_stock, "is_point_inside"):
        for (b_idx, is_rap), (tip, ax) in zip(sample_meta, sample_poses):
            hit_td, _ = check_tool_assembly_against_tridexel(
                tip, ax, tool, tridexel_stock, holder=holder, safety_margin_mm=cfg.safety_margin_mm
            )
            if hit_td:
                colliding_blocks.add(b_idx)
                if is_rap:
                    rapid_colliding_blocks.add(b_idx)

    return len(colliding_blocks), len(rapid_colliding_blocks), max_obs_z


def _insert_and_verify_collision_free_rewind(
    op_tp: OperationToolpath,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    *,
    part_mesh: Optional[tuple[list[float], list[int]] | trimesh.Trimesh] = None,
    extra_fixture_boxes: Optional[list[BoxFixture]] = None,
    tridexel_stock: Any = None,
    holder: Optional[HolderSpec] = None,
    cfg: ToolAxisOptimizationConfig,
    report: ToolAxisOptimizationReport,
) -> tuple[OperationToolpath, int, int]:
    """Insert 5X rewind/retract moves and continuously verify ALL rebuilt G00/G01 segments against
    fixtures, part, and stock; automatically elevate clearance height until G00 transitions are clear."""
    assembly = build_machine_assembly(machine, setup)
    all_boxes = list(assembly.fixture_boxes)
    if extra_fixture_boxes:
        all_boxes.extend(extra_fixture_boxes)

    cutter_r = max(0.5, float(tool.diameter) * 0.5)
    max_obs_z = max((float(bx.bmax[2]) for bx in all_boxes), default=float(setup.wcs.origin_z))
    if part_mesh is not None:
        if isinstance(part_mesh, trimesh.Trimesh) and len(part_mesh.vertices) > 0:
            max_obs_z = max(max_obs_z, float(np.max(part_mesh.vertices[:, 2])))
        elif isinstance(part_mesh, tuple) and part_mesh[0]:
            max_obs_z = max(max_obs_z, float(max(part_mesh[0][2::3])))

    max_tp_z = max((float(b.z) for b in op_tp.blocks if b.z is not None), default=25.0)
    base_safe_z = max(
        max_tp_z + cfg.rewind_clearance_z_mm,
        max_obs_z + cutter_r + cfg.safety_margin_mm + max(cfg.rewind_clearance_z_mm, 5.0),
    )

    best_tp = op_tp
    best_rw_events = 0
    best_rw_blocks = 0
    final_total_hits = 0
    final_rapid_hits = 0

    for extra_lift in (0.0, 15.0, 35.0, 70.0, 120.0):
        cand_tp, rw_ev, rw_blk = insert_5axis_rewind_retract_moves(
            op_tp,
            machine,
            retract_distance_mm=cfg.rewind_retract_distance_mm,
            clearance_z_mm=cfg.rewind_clearance_z_mm,
            max_axis_jump_deg=cfg.max_rotary_jump_deg,
            min_safe_z_mm=base_safe_z + extra_lift,
        )
        if rw_ev == 0 and extra_lift == 0.0:
            # No rewind moves were inserted; preserve upstream tilt-optimizer collision audit.
            return cand_tp, 0, 0
        total_hits, rapid_hits, _ = _audit_5axis_continuous_trajectory(
            cand_tp,
            setup,
            tool,
            machine,
            part_mesh=part_mesh,
            extra_fixture_boxes=extra_fixture_boxes,
            tridexel_stock=tridexel_stock,
            holder=holder,
            cfg=cfg,
        )
        best_tp = cand_tp
        best_rw_events = rw_ev
        best_rw_blocks = rw_blk
        final_total_hits = total_hits
        final_rapid_hits = rapid_hits
        if rapid_hits == 0:
            break

    if final_rapid_hits > 0:
        report.remaining_collisions = max(report.remaining_collisions, final_rapid_hits)
        msg = (
            f"Post-rewind continuous 5X collision audit detected {final_rapid_hits} rapid G00 colliding block(s) "
            f"(total hits: {final_total_hits})."
        )
        if msg not in report.warnings:
            report.warnings.append(msg)
        if msg not in best_tp.warnings:
            best_tp.warnings.append(msg)

    return best_tp, best_rw_events, best_rw_blocks


def auto_tilt_and_rewind_5axis(
    op_tp: OperationToolpath,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    *,
    part_mesh: Optional[tuple[list[float], list[int]] | trimesh.Trimesh] = None,
    extra_fixture_boxes: Optional[list[BoxFixture]] = None,
    tridexel_stock: Any = None,
    holder: Optional[HolderSpec] = None,
    config: Optional[ToolAxisOptimizationConfig] = None,
) -> tuple[OperationToolpath, ToolAxisOptimizationReport]:
    """Unified 5X collision-free auto-tilt (BVH / MachineCollisionTree / TriDexelStock) + A/B/C rewind & retract."""
    cfg = config or ToolAxisOptimizationConfig()
    # First run standard BVH + MachineCollisionTree tilt optimization (with rewind disabled until after TriDexel pass)
    first_cfg = cfg.model_copy(update={"enable_rewind_retract": False})
    opt_tp, report = optimize_5axis_tool_axes(
        op_tp,
        setup,
        tool,
        machine,
        part_mesh=part_mesh,
        extra_fixture_boxes=extra_fixture_boxes,
        holder=holder,
        config=first_cfg,
    )

    # Optional secondary clearance pass directly against a Rust TriDexelStock IPW (undercut-aware)
    if tridexel_stock is not None and hasattr(tridexel_stock, "is_point_inside"):
        tridexel_fixes = 0
        prev_a, prev_b, prev_c = 0.0, 0.0, 0.0
        px, py, pz = 0.0, 0.0, 50.0
        tilt_candidates = (8.0, 16.0, 24.0, 32.0, 42.0)
        az_steps = 8

        for blk in opt_tp.blocks:
            if blk.motion not in {MotionType.LINEAR, MotionType.RAPID}:
                continue
            px = px if blk.x is None else float(blk.x)
            py = py if blk.y is None else float(blk.y)
            pz = pz if blk.z is None else float(blk.z)
            if blk.tool_axis is None:
                continue
            base_ax = _normalize_vec3(blk.tool_axis)
            hit, _ = check_tool_assembly_against_tridexel(
                (px, py, pz),
                base_ax,
                tool,
                tridexel_stock,
                holder=holder,
                safety_margin_mm=cfg.safety_margin_mm,
            )
            if hit:
                best_ax: Optional[tuple[float, float, float]] = None
                for tilt_d in tilt_candidates:
                    if tilt_d > cfg.max_tilt_change_deg:
                        break
                    for ai in range(az_steps):
                        az = math.radians((360.0 * ai) / az_steps)
                        tr = math.radians(tilt_d)
                        cand_ax = _normalize_vec3(
                            (
                                base_ax[0] + math.sin(tr) * math.cos(az),
                                base_ax[1] + math.sin(tr) * math.sin(az),
                                base_ax[2] + (math.cos(tr) - 1.0),
                            )
                        )
                        if _angle_between_deg(base_ax, cand_ax) > cfg.max_tilt_change_deg + 1e-3:
                            continue
                        af, bf, cf, ok_lim = solve_5axis_ik_within_limits(
                            cand_ax, machine, prev_a, prev_b, prev_c
                        )
                        if cfg.enforce_axis_limits and not ok_lim:
                            continue
                        c_hit, _ = check_tool_assembly_against_tridexel(
                            (px, py, pz),
                            cand_ax,
                            tool,
                            tridexel_stock,
                            holder=holder,
                            safety_margin_mm=cfg.safety_margin_mm,
                        )
                        if not c_hit:
                            best_ax = cand_ax
                            blk.tool_axis = (round(cand_ax[0], 6), round(cand_ax[1], 6), round(cand_ax[2], 6))
                            blk.a, blk.b, blk.c = af, bf, cf
                            tridexel_fixes += 1
                            break
                    if best_ax is not None:
                        break
            if blk.a is not None:
                prev_a = float(blk.a)
            if blk.b is not None:
                prev_b = float(blk.b)
            if blk.c is not None:
                prev_c = float(blk.c)

        if tridexel_fixes > 0:
            report.collision_fixes += tridexel_fixes
            report.blocks_adjusted += tridexel_fixes

    if cfg.enable_rewind_retract:
        opt_tp, rw_events, rw_blocks = _insert_and_verify_collision_free_rewind(
            opt_tp,
            setup,
            tool,
            machine,
            part_mesh=part_mesh,
            extra_fixture_boxes=extra_fixture_boxes,
            tridexel_stock=tridexel_stock,
            holder=holder,
            cfg=cfg,
            report=report,
        )
        report.rewind_events = rw_events
        report.rewind_blocks_inserted = rw_blocks

    opt_tp.recompute_metrics()
    return opt_tp, report


def _apply_lead_tilt(
    normal: np.ndarray,
    tangent: np.ndarray,
    lead_deg: float,
    tilt_deg: float,
) -> tuple[float, float, float]:
    """Tilt tool axis away from surface normal by lead (along feed) and tilt (cross feed) angles."""
    n = normal / max(float(np.linalg.norm(normal)), 1e-9)
    t = tangent - np.dot(tangent, n) * n
    tn = float(np.linalg.norm(t))
    if tn < 1e-6:
        t = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t = t - np.dot(t, n) * n
        tn = float(np.linalg.norm(t))
    t = t / max(tn, 1e-9)
    side = np.cross(n, t)

    lead_r = math.radians(lead_deg)
    tilt_r = math.radians(tilt_deg)
    vec = n * (math.cos(lead_r) * math.cos(tilt_r)) + t * math.sin(lead_r) + side * math.sin(tilt_r)
    vn = float(np.linalg.norm(vec))
    vec = vec / max(vn, 1e-9)
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def generate_3plus2_indexed_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """3+2 indexed 5-axis machining on a tilted working plane (G68.2+G53.1 / CYCLE800 / PLANE SPATIAL)."""
    params = op.params
    normal = params.get("plane_normal", [0.0, 0.5, 0.866025])
    origin = params.get("plane_origin", [0.0, 0.0, 20.0])
    feature_type = str(params.get("feature_type", "contour")).strip().lower()
    z_safe = float(params.get("z_safe", 15.0))
    world_z_safe_raw = params.get("world_z_safe")
    world_z_safe = float(world_z_safe_raw) if world_z_safe_raw is not None else None

    nx_n, ny_n, nz_n = _normalize_vec3((float(normal[0]), float(normal[1]), float(normal[2])))
    a_deg, b_deg, c_deg, _ = solve_5axis_ik_within_limits((nx_n, ny_n, nz_n), machine)
    cond = op.cutting or compute_cutting_conditions(
        tool, setup.stock.material, tool.diameter, max_rpm=machine.spindle_max_rpm
    )

    blocks: list[ToolpathBlock] = [ToolpathBlock(motion=MotionType.COMMENT, comment=op.name)]
    if not same_tool_as_prev:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.TOOL_CHANGE,
                tool_number=tool.number,
                tool_offset=tool.offset,
                live_tool=True,
                feed_mode="G98",
                comment=tool.comment or tool.name,
            )
        )
    elif world_z_safe is not None:
        # Inter-plane safe world Z retract before rotary indexing with an already-loaded tool
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(world_z_safe, 3), live_tool=True))

    blocks.append(
        ToolpathBlock(
            motion=MotionType.SPINDLE,
            spindle_mode=SpindleMode.RPM,
            spindle_speed=float(cond.rpm),
            spindle_dir="CW",
            live_tool=True,
        )
    )
    if world_z_safe is not None and not same_tool_as_prev:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(world_z_safe, 3), live_tool=True))

    blocks.append(
        ToolpathBlock(
            motion=MotionType.TILTED_PLANE_ON,
            x=float(origin[0]),
            y=float(origin[1]),
            z=float(origin[2]),
            a=a_deg,
            b=b_deg,
            c=c_deg,
            tool_axis=(round(nx_n, 6), round(ny_n, 6), round(nz_n, 6)),
        )
    )

    if feature_type == "drill":
        hole_depth = max(1.0, float(params.get("hole_depth", 12.0)))
        r_plane = float(params.get("r_plane", 3.0))
        stock_top_local = float(params.get("stock_top_local", r_plane))
        peck_q = float(params.get("peck_q", max(1.5, min(4.0, tool.diameter * 0.7))))
        use_canned = bool(params.get("use_canned_cycle", True))
        holes_xy = params.get("holes_xy") or [(0.0, 0.0)]
        approach_feed = max(float(cond.plunge_feed_per_min) * 4.0, 800.0)
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
        for h_idx, h_pt in enumerate(holes_xy):
            hx, hy = float(h_pt[0]), float(h_pt[1])
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(hx, 3), y=round(hy, 3), live_tool=True))
            # Feed safely through any unmachined raw stock envelope above the hole entry down
            # to the compact R-plane so G83/CYCLE83 avoids air-pecking and G00 stays collision-free.
            if stock_top_local > r_plane + 0.5:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        z=round(r_plane, 3),
                        feed=round(approach_feed, 1),
                        live_tool=True,
                        coolant=CoolantMode.FLOOD if h_idx == 0 else None,
                    )
                )
            if use_canned:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.DRILL_CYCLE,
                        x=round(hx, 3),
                        y=round(hy, 3),
                        z=round(-hole_depth, 3),
                        live_tool=True,
                        coolant=CoolantMode.FLOOD if h_idx == 0 else None,
                        drill_cycle=CycleDrillData(
                            z_bottom=round(-hole_depth, 3),
                            r_plane=round(r_plane, 3),
                            peck_q=round(peck_q, 3),
                            feed=round(cond.plunge_feed_per_min, 2),
                            peck=True,
                        ),
                    )
                )
            else:
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(r_plane, 3), live_tool=True))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        z=round(-hole_depth, 3),
                        feed=cond.plunge_feed_per_min,
                        live_tool=True,
                        coolant=CoolantMode.FLOOD if h_idx == 0 else None,
                    )
                )
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(r_plane, 3), live_tool=True))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
    else:
        contour = [
            (float(p[0]), float(p[1]))
            for p in params.get("contour", [(-12, -12), (12, -12), (12, 12), (-12, 12)])
        ]
        z_top = float(params.get("z_top", 0.0))
        z_bottom = float(params.get("z_bottom", -4.0))
        z_step = max(0.2, float(params.get("z_step", 2.0)))

        closed = contour + [contour[0]]
        cur_z = z_top
        z_levels: list[float] = []
        while cur_z - z_step > z_bottom + 1e-4:
            cur_z = round(cur_z - z_step, 3)
            z_levels.append(cur_z)
        z_levels.append(round(z_bottom, 3))

        p0 = closed[0]
        # Retract strictly along tilted local +Z before lateral rapid to avoid diagonal corner clips
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=p0[0], y=p0[1], live_tool=True))

        first = True
        for zl in z_levels:
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    z=zl,
                    feed=cond.plunge_feed_per_min,
                    live_tool=True,
                    coolant=CoolantMode.FLOOD if first else None,
                )
            )
            for idx, (px, py) in enumerate(closed[1:]):
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=px,
                        y=py,
                        feed=cond.feed_per_min if idx == 0 else None,
                        live_tool=True,
                    )
                )
            first = False

        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))

    blocks.append(ToolpathBlock(motion=MotionType.TILTED_PLANE_OFF))
    if world_z_safe is not None:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(world_z_safe, 3), live_tool=True))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_5axis=True,
        channel=op.channel,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_5axis_surface_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Simultaneous 5-axis RTCP surface finishing with lead/tilt tool-axis control (G43.4 / TRAORI)."""
    params = op.params
    lead_deg = float(params.get("lead_deg", 10.0))
    tilt_deg = float(params.get("tilt_deg", 3.0))
    u_steps = int(params.get("u_steps", 18))
    v_steps = int(params.get("v_steps", 10))
    radius = float(params.get("dome_radius", 30.0))
    height = float(params.get("dome_height", 12.0))
    z_base = float(params.get("z_base", 10.0))
    z_safe = float(params.get("z_safe", z_base + height + 25.0))
    scallop_h_raw = params.get("scallop_height_mm")
    chord_err_raw = params.get("chord_error_mm")
    span_xy = 1.6 * radius
    if scallop_h_raw is not None and float(scallop_h_raw) > 0.0:
        h_target = float(scallop_h_raw)
        ball_r = max(float(tool.diameter) * 0.5, 0.5)
        ae_sc = 2.0 * math.sqrt(max(1e-6, 2.0 * ball_r * h_target - h_target * h_target))
        # Account for peak dome slope (~atan(height * pi / (2.2 * radius)))
        max_slope_cos = max(0.35, math.cos(math.atan((height * (math.pi / 2.2)) / max(radius, 1.0))))
        step_v = max(0.05, ae_sc * max_slope_cos)
        v_steps = max(v_steps, min(260, int(math.ceil(span_xy / step_v)) + 1))
    if chord_err_raw is not None and float(chord_err_raw) > 0.0:
        e_tol = float(chord_err_raw)
        # Dome apex curvature kappa_max = height * (pi / (2.2 * radius))^2 -> R_curv = 1 / kappa_max
        kappa_dome = max(height * ((math.pi / (2.2 * max(radius, 1.0))) ** 2), 1e-4)
        r_curv = 1.0 / kappa_dome
        chord_step = 2.0 * math.sqrt(max(1e-6, 2.0 * r_curv * e_tol - e_tol * e_tol))
        u_steps = max(u_steps, min(260, int(math.ceil(span_xy / max(0.05, chord_step))) + 1))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter, max_rpm=machine.spindle_max_rpm)
    blocks: list[ToolpathBlock] = [ToolpathBlock(motion=MotionType.COMMENT, comment=op.name)]
    if not same_tool_as_prev:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.TOOL_CHANGE,
                tool_number=tool.number,
                tool_offset=tool.offset,
                live_tool=True,
                feed_mode="G98",
                comment=tool.comment or tool.name,
            )
        )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.SPINDLE,
            spindle_mode=SpindleMode.RPM,
            spindle_speed=float(cond.rpm),
            spindle_dir="CW",
            live_tool=True,
        )
    )
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_ON, tool_offset=tool.offset))

    prev_a, prev_b, prev_c = 0.0, 0.0, 0.0
    prev_xyz: Optional[tuple[float, float, float]] = None
    prev_ax: Optional[tuple[float, float, float]] = None
    max_rotary_step_deg = float(params.get("max_rotary_step_deg", 15.0))
    last_cut: Optional[tuple[float, float, float, Optional[float], Optional[float], float, tuple[float, float, float]]] = None
    first_pt = True

    mesh_z_top: Optional[float] = None
    if mesh is not None and len(mesh.vertices) > 0 and len(mesh.faces) > 0 and mesh.bounds is not None:
        cand_zt = float(mesh.bounds[1][2])
        if math.isfinite(cand_zt):
            mesh_z_top = cand_zt
    ball_r = float(tool.diameter) * 0.5 if tool.category.value == "ballmill" else 0.0
    if mesh_z_top is not None and z_base >= mesh_z_top - 1e-3:
        z_safe = max(z_safe, mesh_z_top + ball_r + height + 15.0)
    # Generate zig-zag simultaneous 5-axis passes over sculpted dome / freeform mesh surface
    for iv in range(v_steps):
        v_frac = -0.8 + 1.6 * (iv / max(v_steps - 1, 1))
        y = v_frac * radius
        u_indices = range(u_steps) if (iv % 2 == 0) else range(u_steps - 1, -1, -1)
        direction = 1.0 if (iv % 2 == 0) else -1.0

        for iu in u_indices:
            u_frac = -0.8 + 1.6 * (iu / max(u_steps - 1, 1))
            x = u_frac * radius
            r2 = (x * x + y * y) / max(radius * radius, 1.0)
            # Smooth sculptural surface Z(x, y) = z_base + height * cos(0.5*pi*r)
            z = z_base + height * math.cos(min(1.0, math.sqrt(r2)) * (math.pi / 2.2))
            if mesh_z_top is not None and z_base >= mesh_z_top - 1e-3:
                # Keep both tool tip and tilted ball-center/periphery clear of flat top faces
                # across TCPC controllers (Fanuc G43.4 / Haas G234).
                z = max(z, mesh_z_top + ball_r + 0.35)
            # Analytical gradient for exact surface normal
            dz_dx = -(height * (math.pi / 2.2) / max(radius * radius, 1.0)) * x * math.sin(min(1.0, math.sqrt(r2)) * (math.pi / 2.2)) / max(math.sqrt(r2), 0.1)
            dz_dy = -(height * (math.pi / 2.2) / max(radius * radius, 1.0)) * y * math.sin(min(1.0, math.sqrt(r2)) * (math.pi / 2.2)) / max(math.sqrt(r2), 0.1)
            normal = np.array([-dz_dx, -dz_dy, 1.0], dtype=np.float64)
            tangent = np.array([direction, 0.0, direction * dz_dx], dtype=np.float64)

            axis_vec = _apply_lead_tilt(normal, tangent, lead_deg=lead_deg, tilt_deg=tilt_deg)
            a_deg, b_deg, c_deg = solve_5axis_ik(axis_vec, machine.five_axis_kinematics, prev_a, prev_b, prev_c)

            if first_pt:
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        x=round(x, 3),
                        y=round(y, 3),
                        z=round(z_safe, 3),
                        a=a_deg,
                        b=b_deg,
                        c=c_deg,
                        tool_axis=axis_vec,
                        live_tool=True,
                    )
                )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(x, 3),
                        y=round(y, 3),
                        z=round(z, 3),
                        a=a_deg,
                        b=b_deg,
                        c=c_deg,
                        tool_axis=axis_vec,
                        feed=cond.feed_per_min,
                        coolant=CoolantMode.FLOOD,
                        live_tool=True,
                    )
                )
                first_pt = False
            else:
                # Subdivide linear segment whenever any rotary axis step exceeds max_rotary_step_deg
                da = abs((a_deg - prev_a) if a_deg is not None else 0.0)
                db = abs((b_deg - prev_b) if b_deg is not None else 0.0)
                dc = abs(c_deg - prev_c)
                max_d = max(da, db, dc)
                if prev_xyz is not None and prev_ax is not None and max_d > max_rotary_step_deg:
                    n_sub = int(math.ceil(max_d / max_rotary_step_deg))
                    for si in range(1, n_sub):
                        t = si / n_sub
                        sx = prev_xyz[0] + t * (x - prev_xyz[0])
                        sy = prev_xyz[1] + t * (y - prev_xyz[1])
                        sz = prev_xyz[2] + t * (z - prev_xyz[2])
                        sa = round(prev_a + t * (a_deg - prev_a), 3) if a_deg is not None else None
                        sb = round(prev_b + t * (b_deg - prev_b), 3) if b_deg is not None else None
                        sc = round(prev_c + t * (c_deg - prev_c), 3)
                        vax = prev_ax[0] + t * (axis_vec[0] - prev_ax[0])
                        vay = prev_ax[1] + t * (axis_vec[1] - prev_ax[1])
                        vaz = prev_ax[2] + t * (axis_vec[2] - prev_ax[2])
                        vnorm = math.sqrt(vax * vax + vay * vay + vaz * vaz) or 1.0
                        blocks.append(
                            ToolpathBlock(
                                motion=MotionType.LINEAR,
                                x=round(sx, 3),
                                y=round(sy, 3),
                                z=round(sz, 3),
                                a=sa,
                                b=sb,
                                c=sc,
                                tool_axis=(vax / vnorm, vay / vnorm, vaz / vnorm),
                                live_tool=True,
                            )
                        )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(x, 3),
                        y=round(y, 3),
                        z=round(z, 3),
                        a=a_deg,
                        b=b_deg,
                        c=c_deg,
                        tool_axis=axis_vec,
                        live_tool=True,
                    )
                )
            if a_deg is not None:
                prev_a = a_deg
            if b_deg is not None:
                prev_b = b_deg
            prev_c = c_deg
            prev_xyz = (x, y, z)
            prev_ax = axis_vec
            last_cut = (x, y, z, a_deg, b_deg, c_deg, axis_vec)

    if last_cut is not None:
        lx, ly, lz, la, lb, lc, lax = last_cut
        # Safe feed-rate retract out of stock along tool axis before rapid Z clearance
        retract_len = max(12.0, (z_base + height + 6.0 - lz) / max(lax[2], 0.35))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(lx + lax[0] * retract_len, 3),
                y=round(ly + lax[1] * retract_len, 3),
                z=round(min(z_safe, lz + lax[2] * retract_len), 3),
                a=la,
                b=lb,
                c=lc,
                tool_axis=lax,
                feed=cond.feed_per_min,
                live_tool=True,
            )
        )
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_OFF))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_5axis=True,
        channel=op.channel,
        blocks=blocks,
    )
    tp.recompute_metrics()
    if bool(params.get("auto_tilt_optimize", False)):
        opt_cfg = ToolAxisOptimizationConfig(
            max_tilt_change_deg=float(params.get("max_tilt_change_deg", 60.0)),
            max_step_deg=float(params.get("max_step_deg", 12.0)),
            safety_margin_mm=float(params.get("tilt_safety_margin_mm", 0.75)),
            smoothing_passes=int(params.get("tilt_smoothing_passes", 3)),
            check_part_collisions=bool(params.get("tilt_check_part", True)),
            check_fixture_collisions=bool(params.get("tilt_check_fixtures", True)),
        )
        tp, _ = optimize_5axis_tool_axes(tp, setup, tool, machine, part_mesh=mesh, config=opt_cfg)
    return tp


def generate_5axis_swarf_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Simultaneous 5-axis Swarf flank milling between lower and upper ruled-surface guide rails."""
    params = op.params
    n_pts = int(params.get("steps", 24))
    r_bottom = float(params.get("bottom_radius", 24.0))
    r_top = float(params.get("top_radius", 18.0))
    z_bottom = float(params.get("z_bottom", 0.0))
    z_top = float(params.get("z_top", 20.0))
    z_safe = float(params.get("z_safe", z_top + 25.0))
    tool_r = tool.diameter / 2.0
    chord_err_raw = params.get("chord_error_mm")
    if chord_err_raw is not None and float(chord_err_raw) > 0.0:
        e_tol = float(chord_err_raw)
        r_max = max(r_bottom, r_top, 1.0)
        cos_half = max(-1.0, min(1.0, 1.0 - e_tol / r_max))
        max_dtheta = 2.0 * math.acos(cos_half)
        if max_dtheta > 1e-4:
            n_pts = max(n_pts, min(720, int(math.ceil(2.0 * math.pi / max_dtheta))))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter, max_rpm=machine.spindle_max_rpm)
    blocks: list[ToolpathBlock] = [ToolpathBlock(motion=MotionType.COMMENT, comment=op.name)]
    if not same_tool_as_prev:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.TOOL_CHANGE,
                tool_number=tool.number,
                tool_offset=tool.offset,
                live_tool=True,
                feed_mode="G98",
                comment=tool.comment or tool.name,
            )
        )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.SPINDLE,
            spindle_mode=SpindleMode.RPM,
            spindle_speed=float(cond.rpm),
            spindle_dir="CW",
            live_tool=True,
        )
    )
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_ON, tool_offset=tool.offset))

    prev_a, prev_b, prev_c = 0.0, 0.0, 0.0
    swarf_wall_normals: dict[int, tuple[float, float, float]] = {}
    for i in range(n_pts + 1):
        ang = 2.0 * math.pi * i / n_pts
        ca, sa = math.cos(ang), math.sin(ang)
        # Ruled flank from bottom circle to top circle; compute outward normal first
        # and offset tool centerline strictly along the wall normal by tool_r (no taper gouge!).
        p_bot_raw = np.array([r_bottom * ca, r_bottom * sa, z_bottom], dtype=np.float64)
        p_top_raw = np.array([r_top * ca, r_top * sa, z_top], dtype=np.float64)
        rule = p_top_raw - p_bot_raw
        rule = rule / max(float(np.linalg.norm(rule)), 1e-9)
        axis_vec = (float(rule[0]), float(rule[1]), float(rule[2]))
        # Outward wall normal perpendicular to both feed tangent (-sa, ca, 0) and rule vector
        tang_v = np.array([-sa, ca, 0.0], dtype=np.float64)
        wn = np.cross(tang_v, rule)
        wn_n = float(np.linalg.norm(wn))
        if wn_n > 1e-9:
            wn = wn / wn_n
            if float(wn[0] * ca + wn[1] * sa) < 0.0:
                wn = -wn
            wall_n_tuple = (float(wn[0]), float(wn[1]), float(wn[2]))
        else:
            wn = np.array([ca, sa, 0.0], dtype=np.float64)
            wall_n_tuple = (ca, sa, 0.0)
        p_bot = p_bot_raw + wn * tool_r
        a_deg, b_deg, c_deg = solve_5axis_ik(axis_vec, machine.five_axis_kinematics, prev_a, prev_b, prev_c)
        if a_deg is not None:
            prev_a = a_deg
        if b_deg is not None:
            prev_b = b_deg
        prev_c = c_deg

        if i == 0:
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=round(float(p_bot[0]), 3),
                    y=round(float(p_bot[1]), 3),
                    z=round(z_safe, 3),
                    a=a_deg,
                    b=b_deg,
                    c=c_deg,
                    tool_axis=axis_vec,
                    live_tool=True,
                )
            )
            swarf_wall_normals[len(blocks)] = wall_n_tuple
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(float(p_bot[0]), 3),
                    y=round(float(p_bot[1]), 3),
                    z=round(float(p_bot[2]), 3),
                    a=a_deg,
                    b=b_deg,
                    c=c_deg,
                    tool_axis=axis_vec,
                    feed=cond.feed_per_min,
                    coolant=CoolantMode.FLOOD,
                    live_tool=True,
                )
            )
        else:
            swarf_wall_normals[len(blocks)] = wall_n_tuple
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(float(p_bot[0]), 3),
                    y=round(float(p_bot[1]), 3),
                    z=round(float(p_bot[2]), 3),
                    a=a_deg,
                    b=b_deg,
                    c=c_deg,
                    tool_axis=axis_vec,
                    live_tool=True,
                )
            )

    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_OFF))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_5axis=True,
        channel=op.channel,
        blocks=blocks,
    )
    tp.recompute_metrics()
    if bool(params.get("auto_tilt_optimize", False)):
        opt_cfg = ToolAxisOptimizationConfig(
            max_tilt_change_deg=float(params.get("max_tilt_change_deg", 60.0)),
            max_step_deg=float(params.get("max_step_deg", 12.0)),
            safety_margin_mm=float(params.get("tilt_safety_margin_mm", 0.75)),
            smoothing_passes=int(params.get("tilt_smoothing_passes", 3)),
            check_part_collisions=bool(params.get("tilt_check_part", True)),
            check_fixture_collisions=bool(params.get("tilt_check_fixtures", True)),
            swarf_gouge_guard=bool(params.get("swarf_gouge_guard", True)),
            swarf_max_side_tilt_deg=float(params.get("swarf_max_side_tilt_deg", 6.0)),
            swarf_max_gouge_mm=float(params.get("swarf_max_gouge_mm", 0.05)),
        )
        contact_len = max(4.0, math.hypot(r_top - r_bottom, z_top - z_bottom))
        tp, _ = optimize_5axis_tool_axes(
            tp,
            setup,
            tool,
            machine,
            part_mesh=mesh,
            config=opt_cfg,
            swarf_wall_normals=swarf_wall_normals,
            swarf_contact_length_mm=contact_len,
        )
    return tp


def generate_millturn_baxis_feature_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Live B-Axis angled turn-mill milling or drilling on B_HEAD_TURNMILL centers (Integrex, MULTUS, Sinumerik).

    Solves 2-branch inverse kinematics (`solve_5axis_ik_within_limits`) to respect asymmetric B-head limits
    (e.g. Mazak Integrex i-200 / Okuma MULTUS U3000 B in [-30, +210] deg), clamps the C-axis brake,
    activates a tilted working plane (`G68.2`/`G53.1`/`G69` or `CYCLE800`), and generates local XY/Z passes
    or angled peck drilling cycles.
    """
    params = op.params
    feature_type = str(params.get("feature_type", "flat")).lower().strip()
    origin_raw = params.get("plane_origin", [setup.stock.diameter / 2.0, 0.0, -max(12.0, setup.wcs.part_z_length * 0.35)])
    origin = (float(origin_raw[0]), float(origin_raw[1]), float(origin_raw[2]))

    if "plane_normal" in params and params["plane_normal"] is not None:
        pn = params["plane_normal"]
        axis_vec = _normalize_vec3((float(pn[0]), float(pn[1]), float(pn[2])))
    else:
        req_b = float(params.get("b_angle_deg", 45.0))
        req_c = float(params.get("c_angle_deg", 0.0))
        axis_vec = _normalize_vec3(forward_tool_axis(0.0, req_b, req_c, "B_HEAD_TURNMILL"))

    ik_machine = (
        machine
        if machine.five_axis_kinematics == "B_HEAD_TURNMILL"
        else machine.model_copy(update={"five_axis_kinematics": "B_HEAD_TURNMILL"})
    )
    _, b_deg, c_deg, in_limits = solve_5axis_ik_within_limits(axis_vec, ik_machine, prev_a=0.0, prev_b=0.0, prev_c=0.0)
    a_deg = None
    if b_deg is None:
        b_deg = float(params.get("b_angle_deg", 45.0))

    max_rpm = machine.live_tool_max_rpm if machine.live_tool_max_rpm > 0 else machine.spindle_max_rpm
    cond = op.cutting or compute_cutting_conditions(
        tool,
        setup.stock.material,
        tool.diameter,
        max_rpm=max_rpm,
        spindle_power_kw=machine.spindle_power_kw,
    )

    warnings: list[str] = []
    if machine.five_axis_kinematics != "B_HEAD_TURNMILL":
        warnings.append(
            f"Machine '{machine.key}' uses '{machine.five_axis_kinematics}' kinematics rather than B_HEAD_TURNMILL; "
            "generated B-axis head tilt may require a B-head turn-mill center."
        )
    if not in_limits:
        warnings.append(
            f"Requested B-axis orientation (B={b_deg:.2f} deg, C={c_deg:.2f} deg) exceeds machine limits "
            f"[{machine.axis_limits.b_min}, {machine.axis_limits.b_max}] deg."
        )

    blocks: list[ToolpathBlock] = [ToolpathBlock(motion=MotionType.COMMENT, comment=op.name, channel=op.channel)]
    if not same_tool_as_prev:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.TOOL_CHANGE,
                tool_number=tool.number,
                tool_offset=tool.offset,
                live_tool=True,
                feed_mode="G98",
                channel=op.channel,
                comment=tool.comment or tool.name,
            )
        )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.SPINDLE,
            spindle_mode=SpindleMode.LIVE,
            spindle_speed=float(cond.rpm),
            spindle_dir="CW",
            live_tool=True,
            channel=op.channel,
        )
    )
    # Index C-axis and clamp spindle brake before tilting working plane
    blocks.append(
        ToolpathBlock(
            motion=MotionType.C_INDEX,
            c=round(c_deg, 3),
            brake_clamp=True,
            live_tool=True,
            channel=op.channel,
        )
    )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.TILTED_PLANE_ON,
            x=round(origin[0], 3),
            y=round(origin[1], 3),
            z=round(origin[2], 3),
            a=a_deg,
            b=round(b_deg, 3),
            c=round(c_deg, 3),
            tool_axis=(round(axis_vec[0], 6), round(axis_vec[1], 6), round(axis_vec[2], 6)),
            live_tool=True,
            channel=op.channel,
        )
    )

    clearance = max(3.0, float(params.get("clearance", 12.0)))
    r_plane = max(1.5, float(params.get("r_plane", 2.5)))

    if feature_type == "drill":
        hole_depth = abs(float(params.get("hole_depth", 14.0)))
        peck_q = max(1.0, float(params.get("peck_q", 4.0)))
        stock_top_local = float(params.get("stock_top_local", r_plane))
        holes_raw = params.get("holes", [(0.0, 0.0)])
        holes = [(float(p[0]), float(p[1])) for p in holes_raw] if holes_raw else [(0.0, 0.0)]
        plunge_feed = max(30.0, float(cond.feed_per_min if cond.feed_mode == "G98" else cond.plunge_feed_per_min))
        approach_feed = max(plunge_feed * 3.0, 600.0)
        use_canned_cycle = bool(params.get("use_canned_cycle", True))

        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(clearance, 3), live_tool=True, channel=op.channel))
        for h_idx, (hx, hy) in enumerate(holes):
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=round(hx, 3),
                    y=round(hy, 3),
                    z=round(clearance, 3),
                    live_tool=True,
                    channel=op.channel,
                )
            )
            # When the raw stock envelope stands far above the hole entry, feed once down
            # to the compact R-plane before G83/CYCLE83 so the canned cycle never pecks air
            # and rapid moves never crash into unmachined stock allowance.
            if stock_top_local > r_plane + 0.5:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(hx, 3),
                        y=round(hy, 3),
                        z=round(r_plane, 3),
                        feed=round(approach_feed, 1),
                        coolant=CoolantMode.FLOOD if h_idx == 0 else None,
                        live_tool=True,
                        channel=op.channel,
                    )
                )
            if use_canned_cycle:
                retract_mode = "chip_breaking" if peck_q < hole_depth - 0.1 else "direct"
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.DRILL_CYCLE,
                        x=round(hx, 3),
                        y=round(hy, 3),
                        z=round(-hole_depth, 3),
                        feed=round(plunge_feed, 1),
                        coolant=CoolantMode.FLOOD if h_idx == 0 else None,
                        live_tool=True,
                        channel=op.channel,
                        drill_cycle=CycleDrillData(
                            z_bottom=round(-hole_depth, 3),
                            r_plane=round(r_plane, 3),
                            peck_q=round(peck_q, 3),
                            feed=round(plunge_feed, 1),
                            retract_mode=retract_mode,
                        ),
                    )
                )
            else:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        x=round(hx, 3),
                        y=round(hy, 3),
                        z=round(r_plane, 3),
                        live_tool=True,
                        channel=op.channel,
                    )
                )
                # Explicit peck strokes in tilted working plane
                cur_d = 0.0
                first_cut = h_idx == 0
                while cur_d < hole_depth - 1e-4:
                    cur_d = min(hole_depth, cur_d + peck_q)
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=round(hx, 3),
                            y=round(hy, 3),
                            z=round(-cur_d, 3),
                            feed=round(plunge_feed, 1),
                            coolant=CoolantMode.FLOOD if first_cut else None,
                            live_tool=True,
                            channel=op.channel,
                        )
                    )
                    first_cut = False
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.RAPID,
                            x=round(hx, 3),
                            y=round(hy, 3),
                            z=round(r_plane, 3),
                            live_tool=True,
                            channel=op.channel,
                        )
                    )
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=round(hx, 3),
                    y=round(hy, 3),
                    z=round(clearance, 3),
                    live_tool=True,
                    channel=op.channel,
                )
            )
    else:
        # Angled B-axis milling (flat / pocket / contour)
        width = max(2.0, float(params.get("width", 16.0)))
        length = max(2.0, float(params.get("length", 14.0)))
        depth = abs(float(params.get("depth", 3.0)))
        z_step = max(0.25, float(params.get("z_step", 1.5)))
        stepover = max(1.0, float(params.get("stepover", max(tool.diameter * 0.55, 2.0))))
        contour_raw = params.get("contour")

        z_levels: list[float] = []
        cz = 0.0
        while cz + z_step < depth - 1e-4:
            cz += z_step
            z_levels.append(round(-cz, 3))
        z_levels.append(round(-depth, 3))

        if contour_raw and len(contour_raw) >= 3:
            pts = [(float(p[0]), float(p[1])) for p in contour_raw]
            closed = pts + [pts[0]]
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(clearance, 3), live_tool=True, channel=op.channel))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=round(closed[0][0], 3),
                    y=round(closed[0][1], 3),
                    z=round(clearance, 3),
                    live_tool=True,
                    channel=op.channel,
                )
            )
            first_z = True
            for zl in z_levels:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        z=zl,
                        feed=round(cond.plunge_feed_per_min, 1),
                        coolant=CoolantMode.FLOOD if first_z else None,
                        live_tool=True,
                        channel=op.channel,
                    )
                )
                for p_idx, (px, py) in enumerate(closed[1:]):
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=round(px, 3),
                            y=round(py, 3),
                            feed=round(cond.feed_per_min, 1) if p_idx == 0 else None,
                            live_tool=True,
                            channel=op.channel,
                        )
                    )
                first_z = False
        else:
            # Zig-zag face/flat clearing over [-width/2..width/2] x [-length/2..length/2]
            hx = width / 2.0
            hy = length / 2.0
            n_lanes = max(2, int(math.ceil(length / stepover)) + 1)
            ys = [round(-hy + (length * i / (n_lanes - 1)), 3) for i in range(n_lanes)]
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(clearance, 3), live_tool=True, channel=op.channel))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=round(-hx, 3),
                    y=ys[0],
                    z=round(clearance, 3),
                    live_tool=True,
                    channel=op.channel,
                )
            )
            first_z = True
            for zl in z_levels:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(-hx, 3),
                        y=ys[0],
                        z=zl,
                        feed=round(cond.plunge_feed_per_min, 1),
                        coolant=CoolantMode.FLOOD if first_z else None,
                        live_tool=True,
                        channel=op.channel,
                    )
                )
                for li, ly in enumerate(ys):
                    x_a, x_b = (-hx, hx) if (li % 2 == 0) else (hx, -hx)
                    if li > 0:
                        blocks.append(
                            ToolpathBlock(
                                motion=MotionType.LINEAR,
                                x=round(x_a, 3),
                                y=ly,
                                feed=round(cond.feed_per_min, 1) if li == 1 else None,
                                live_tool=True,
                                channel=op.channel,
                            )
                        )
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=round(x_b, 3),
                            y=ly,
                            feed=round(cond.feed_per_min, 1) if li == 0 else None,
                            live_tool=True,
                            channel=op.channel,
                        )
                    )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        z=round(clearance, 3),
                        live_tool=True,
                        channel=op.channel,
                    )
                )
                if zl != z_levels[-1]:
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.RAPID,
                            x=round(-hx, 3),
                            y=ys[0],
                            z=round(clearance, 3),
                            live_tool=True,
                            channel=op.channel,
                        )
                    )
                first_z = False

        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(clearance, 3), live_tool=True, channel=op.channel))

    blocks.append(ToolpathBlock(motion=MotionType.TILTED_PLANE_OFF, channel=op.channel))
    blocks.append(
        ToolpathBlock(
            motion=MotionType.C_INDEX,
            brake_clamp=False,
            live_tool=True,
            channel=op.channel,
        )
    )

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_5axis=True,
        channel=op.channel,
        blocks=blocks,
        warnings=warnings,
    )
    tp.recompute_metrics()
    return tp


def generate_subspindle_transfer_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
) -> OperationToolpath:
    """Synchronous main-to-sub-spindle workpiece handoff with spindle speed matching and W-axis feed."""
    params = op.params
    sync_rpm = int(params.get("sync_rpm", 800))
    w_approach = float(params.get("w_approach", 120.0))
    w_grip = float(params.get("w_grip", 18.0))
    w_home = float(params.get("w_home", 220.0))
    sync_id = int(params.get("sync_code", 10))
    safe_x = float(params.get("safe_retract_x", max(120.0, setup.stock.diameter * 0.5 + 95.0)))
    safe_z = float(params.get("safe_retract_z", max(160.0, w_approach + 40.0)))

    blocks = [
        ToolpathBlock(motion=MotionType.COMMENT, comment=op.name, channel=2),
        # CH1 physically retracts to safe clearance before signaling CH2 sub-spindle advance
        ToolpathBlock(motion=MotionType.RAPID, x=round(safe_x, 3), z=round(safe_z, 3), channel=1),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_id, channel=1),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_id, channel=2),
        ToolpathBlock(
            motion=MotionType.SUBSPINDLE_SYNC,
            subspindle_action="sync_on",
            spindle_speed=float(sync_rpm),
            channel=2,
        ),
        ToolpathBlock(motion=MotionType.RAPID, w=round(w_approach, 3), channel=2),
        ToolpathBlock(motion=MotionType.LINEAR, w=round(w_grip, 3), feed=800.0, feed_mode="G98", channel=2),
        ToolpathBlock(motion=MotionType.SUBSPINDLE_SYNC, subspindle_action="clamp", channel=2),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_id + 1, channel=1),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_id + 1, channel=2),
        ToolpathBlock(motion=MotionType.SUBSPINDLE_SYNC, subspindle_action="unclamp_main", channel=2),
        ToolpathBlock(motion=MotionType.RAPID, w=round(w_home, 3), channel=2),
        ToolpathBlock(motion=MotionType.SUBSPINDLE_SYNC, subspindle_action="sync_off", channel=2),
    ]

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment="Sub-Spindle Transfer",
        channel=2,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_multichannel_pinch_turn_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Balanced 2-turret pinch turning (Channel 1 Upper + Channel 2 Lower synchronized via WAITM / M200)."""
    params = op.params
    stock_r = float(params.get("stock_radius", setup.stock.diameter / 2.0))
    target_r = float(params.get("target_radius", max(6.0, stock_r - 6.0)))
    z_start = float(params.get("z_start", 1.0))
    z_end = float(params.get("z_end", -35.0))
    ap = float(params.get("depth_of_cut", 1.5))
    sync_base = int(params.get("sync_code", 20))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, stock_r * 2.0)
    blocks: list[ToolpathBlock] = []

    # Generate paired synchronized passes alternating CH1 (upper) & CH2 (lower, 180deg opposed)
    cur_r = stock_r
    pass_idx = 0
    while cur_r > target_r + 0.1:
        r_ch1 = max(target_r, round(cur_r - ap, 3))
        r_ch2 = max(target_r, round(r_ch1 - ap, 3))
        sync_code = sync_base + pass_idx

        # Channel 1 barrier + pass
        blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_code, channel=1))
        if pass_idx == 0:
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.TOOL_CHANGE,
                    tool_number=tool.number,
                    tool_offset=tool.offset,
                    feed_mode="G99",
                    channel=1,
                    comment=f"CH1 Upper Pinch {tool.name}",
                )
            )
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.SPINDLE,
                    spindle_mode=SpindleMode.CSS,
                    spindle_speed=cond.surface_speed_m_min,
                    max_rpm=cond.max_rpm,
                    spindle_dir="CW",
                    channel=1,
                )
            )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_ch1, z=z_start, channel=1))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                z=z_end,
                feed=cond.feed_per_rev,
                coolant=CoolantMode.FLOOD if pass_idx == 0 else None,
                channel=1,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(cur_r + 1.0, 3), z=z_start, channel=1))

        # Channel 2 opposed turret barrier + concurrent pass (lagging slightly behind CH1 radially)
        blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_code, channel=2))
        if pass_idx == 0:
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.TOOL_CHANGE,
                    tool_number=tool.number,
                    tool_offset=tool.offset,
                    feed_mode="G99",
                    channel=2,
                    comment=f"CH2 Lower Pinch {tool.name}",
                )
            )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_ch2, z=round(z_start + 0.8, 3), channel=2))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                z=z_end,
                feed=cond.feed_per_rev,
                coolant=CoolantMode.FLOOD if pass_idx == 0 else None,
                channel=2,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(r_ch1 + 1.0, 3), z=round(z_start + 0.8, 3), channel=2))

        cur_r = r_ch2
        pass_idx += 1

    # Final convergence barrier on both channels
    blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_base + 99, channel=1))
    blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_base + 99, channel=2))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment="Balanced 2-Turret Pinch Turn",
        channel=1,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def split_setup_by_channel(setup_tp: SetupToolpath) -> dict[int, SetupToolpath]:
    """Split a multi-channel SetupToolpath into independent synchronized per-channel programs (CH1, CH2)."""
    by_ch: dict[int, list[OperationToolpath]] = {}
    for op in setup_tp.operations:
        ch_blocks: dict[int, list[ToolpathBlock]] = {}
        for b in op.blocks:
            ch_blocks.setdefault(b.channel, []).append(b)
        for ch, blks in ch_blocks.items():
            sub_op = op.model_copy(deep=True)
            sub_op.channel = ch
            sub_op.blocks = blks
            sub_op.recompute_metrics()
            by_ch.setdefault(ch, []).append(sub_op)

    return {
        ch: SetupToolpath(
            setup_id=f"{setup_tp.setup_id}_ch{ch}",
            setup_name=f"{setup_tp.setup_name} [CH{ch}]",
            program_number=setup_tp.program_number + (ch - 1) * 100,
            operations=ops,
        )
        for ch, ops in sorted(by_ch.items())
    }
