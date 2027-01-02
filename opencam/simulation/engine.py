"""3D CNC material removal simulation & collision detection powered by Rust `opencam_sim` (with NumPy fallback)."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, computed_field

from opencam.models.cldata import MotionType, SetupToolpath
from opencam.models.machines import MachineKind, MachineProfile
from opencam.models.project import ProjectSpec, SetupSpec, StockKind
from opencam.models.tools import HolderSpec, default_holder_library
from opencam.postprocessors.base import tilted_plane_basis

from .kinematics import (
    build_machine_assembly,
    check_kinematic_bvh_collisions,
    check_machine_collision_tree,
    check_rotary_and_axis_limits,
    check_trunnion_dynamic_collisions,
    forward_tool_axis,
)
from .multichannel import simulate_dual_turret_gantt

try:
    import opencam_sim as _rust_sim

    HAS_RUST_SIM = True
    HAS_RUST_VOXEL = hasattr(_rust_sim, "VoxelIpwStock")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_SIM = False
    HAS_RUST_VOXEL = False


class DeviationMapSummary(BaseModel):
    """Gouge / In-Tolerance / Rest Stock deviation analysis across target CAD mesh vertices."""

    tolerance_mm: float = 0.08
    vertex_count: int = 0
    in_tolerance_count: int = 0
    in_tolerance_percent: float = 100.0
    gouge_count: int = 0
    rest_count: int = 0
    max_gouge_mm: float = 0.0
    max_rest_mm: float = 0.0
    vertex_colors: list[float] = Field(default_factory=list)


class SimulationCollision(BaseModel):
    severity: str
    code: str
    operation_id: str
    block_index: int
    frame_index: Optional[int] = None
    frame_end_index: Optional[int] = None
    x: float
    y: float
    z: float
    message: str


class SimulationFrame(BaseModel):
    """Single animation keyframe for 3D WebGL / WASM playback & DRO readout."""

    op_id: str
    op_name: str
    tool_number: int
    live_tool: bool = False
    is_polar: bool = False
    is_internal: bool = False
    is_ball: bool = False
    tool_radius: float = 5.0
    nose_radius: float = 0.4
    tip_angle_deg: float = 118.0
    motion: str
    x: float
    y: float
    z: float
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    az: float = 1.0
    feed: float = 0.0
    spindle_rpm: float = 0.0
    channel: int = 1
    block_index: Optional[int] = None
    t_start_sec: Optional[float] = None
    t_sec: Optional[float] = None
    gcode_line: Optional[int] = None


class SimulationResult(BaseModel):
    """Full simulation output: stock volume removal, collision report, animation frames, deviation map & 3D stock mesh."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    setup_id: str
    engine: str
    is_mill_3axis: bool = False
    is_5axis: bool = False
    is_volumetric_ipw: bool = False
    initial_volume_mm3: float
    removed_volume_mm3: float
    final_volume_mm3: float
    removal_percent: float
    collision_free: bool
    gouge_free: bool = True
    valid: bool = True
    native_rust_verified: bool = True
    release_gate: str = "PASS"
    release_gate_reasons: list[str] = Field(default_factory=list)
    verification_digest: Optional[str] = None
    collisions: list[SimulationCollision] = Field(default_factory=list)
    radial_profile: list[tuple[float, float, float]] = Field(
        default_factory=list,
        description="[(z, outer_radius, inner_radius)] for rotational stock",
    )
    frames: list[SimulationFrame] = Field(default_factory=list)
    mesh_vertices: list[float] = Field(default_factory=list)
    mesh_indices: list[int] = Field(default_factory=list)
    kinematic_assembly: Optional[dict[str, Any]] = None
    axis_limits: Optional[dict[str, Any]] = None
    deviation_map: Optional[DeviationMapSummary] = None
    multichannel_gantt: Optional[dict[str, Any]] = None
    carried_ipw: Optional[Any] = Field(default=None, exclude=True)
    ipw_carried_over: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def volume_removed_pct(self) -> float:
        return round(float(self.removal_percent), 2)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def in_tolerance_pct(self) -> Optional[float]:
        return self.deviation_map.in_tolerance_percent if self.deviation_map else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def max_rest_mm(self) -> Optional[float]:
        return self.deviation_map.max_rest_mm if self.deviation_map else None


def _interior_triangle_sample_points(
    part_mesh: tuple[list[float], list[int]],
    max_edge_mm: float = 5.0,
    max_extra_points: int = 2500,
) -> list[float]:
    """Generate interior barycentric sample points for coarse flat CAD triangles so mid-face gouges are caught."""
    verts_flat, idxs_flat = part_mesh
    n_v = len(verts_flat) // 3
    n_t = len(idxs_flat) // 3
    if n_v == 0 or n_t == 0 or n_v > 6000:
        return []
    v_arr = np.asarray(verts_flat, dtype=np.float64).reshape(-1, 3)
    f_arr = np.asarray(idxs_flat, dtype=np.int64).reshape(-1, 3)
    if np.any(f_arr < 0) or np.any(f_arr >= n_v):
        return []
    p0 = v_arr[f_arr[:, 0]]
    p1 = v_arr[f_arr[:, 1]]
    p2 = v_arr[f_arr[:, 2]]
    e_max = np.maximum(
        np.linalg.norm(p1 - p0, axis=1),
        np.maximum(np.linalg.norm(p2 - p1, axis=1), np.linalg.norm(p0 - p2, axis=1)),
    )
    large_mask = e_max > max_edge_mm
    if not np.any(large_mask):
        return []
    extra: list[np.ndarray] = []
    budget = max_extra_points
    for tri_p0, tri_p1, tri_p2, edge_l in zip(p0[large_mask], p1[large_mask], p2[large_mask], e_max[large_mask]):
        n_div = min(10, max(2, int(math.ceil(float(edge_l) / max_edge_mm))))
        pts_tri = []
        for i_b in range(1, n_div):
            for j_b in range(1, n_div - i_b + 1):
                # Strict interior + mid-edge points
                u_b = i_b / (n_div + 1)
                v_b = j_b / (n_div + 1)
                w_b = 1.0 - u_b - v_b
                if w_b > 1e-4:
                    pts_tri.append(w_b * tri_p0 + u_b * tri_p1 + v_b * tri_p2)
        if not pts_tri:
            pts_tri.append((tri_p0 + tri_p1 + tri_p2) / 3.0)
        arr_t = np.asarray(pts_tri, dtype=np.float64)
        extra.append(arr_t[:budget])
        budget -= len(extra[-1])
        if budget <= 0:
            break
    if not extra:
        return []
    return np.vstack(extra).ravel().tolist()


def _verify_analytic_mill_gouges(
    frames: list[SimulationFrame],
    part_mesh: tuple[list[float], list[int]],
    tolerance_mm: float = 0.08,
    flute_length_mm: float = 40.0,
) -> tuple[int, float]:
    """Exact analytical BVH cutter-sweep gouge check against every triangle in the target CAD mesh.

    Uses Rust `TriangleBvh.check_mill_segments_gouge_json` (exact Moller-Trumbore axial pierce +
    segment-to-triangle distance) so large flat faces (e.g. 100x100 mm) have zero sampling blind spots.
    Falls back to exact vertex/interior point checks only when triangle indices or Rust BVH are absent.
    """
    if not frames or not part_mesh[0]:
        return 0, 0.0
    tol = max(float(tolerance_mm), 0.001)
    flute_l = max(float(flute_length_mm), 15.0)

    verts_flat, idxs_flat = part_mesh
    if idxs_flat and len(idxs_flat) >= 3 and HAS_RUST_SIM and hasattr(_rust_sim, "TriangleBvh"):
        segs: list[
            tuple[
                tuple[float, float, float],
                tuple[float, float, float],
                tuple[float, float, float],
                tuple[float, float, float],
                float,
                float,
                bool,
            ]
        ] = []
        # NEW-P0-11: Also check a standalone cutting/drilling frame at index 0 (e.g. single-block G01)
        f_first = frames[0]
        if f_first.motion != "rapid":
            r_first = float(f_first.tool_radius)
            if r_first > 1e-4:
                p_first = (float(f_first.x), float(f_first.y), float(f_first.z))
                a_first = (float(f_first.ax), float(f_first.ay), float(f_first.az))
                r_eff0 = (
                    max(0.15, r_first - min(0.03, tol * 0.35))
                    if f_first.motion == "drill"
                    else r_first
                )
                segs.append(
                    (
                        p_first,
                        p_first,
                        a_first,
                        a_first,
                        r_eff0,
                        flute_l,
                        bool(f_first.is_ball) and f_first.motion != "drill",
                    )
                )

        for i in range(1, len(frames)):
            f1 = frames[i]
            if f1.motion == "rapid":
                continue
            r = float(f1.tool_radius)
            if r <= 1e-4:
                continue
            f0 = frames[i - 1]
            p0 = (float(f0.x), float(f0.y), float(f0.z))
            p1 = (float(f1.x), float(f1.y), float(f1.z))
            a0 = (float(f0.ax), float(f0.ay), float(f0.az))
            a1 = (float(f1.ax), float(f1.ay), float(f1.az))
            if f1.motion == "drill":
                # NEW-P0-05: True twist-drill / tap geometry from tip p1 along tool axis:
                # 1) Full-depth tip core from h=0 catches 1-2 mm plunges into solid faces/bottoms;
                # 2) Mid-cone tier (when conical tip_angle < 175 deg) guards tapered drill point;
                # 3) Full-diameter cylinder from h=cone_h upward catches full bore-wall/clamp interference
                #    without false square-corner hits on authentic 118 deg conical blind-hole bottoms.
                un_len = math.sqrt(a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2])
                u_d = (a1[0] / un_len, a1[1] / un_len, a1[2] / un_len) if un_len > 1e-9 else (0.0, 0.0, 1.0)
                depth_ax = max(0.0, (p0[0] - p1[0]) * u_d[0] + (p0[1] - p1[1]) * u_d[1] + (p0[2] - p1[2]) * u_d[2])
                r_drill = max(0.15, r - min(0.03, tol * 0.35))
                drill_len = max(flute_l, depth_ax + 1.0)
                tip_ang = float(getattr(f1, "tip_angle_deg", 118.0) or 118.0)
                if 30.0 <= tip_ang < 175.0:
                    cone_h = r_drill / max(0.1, math.tan(math.radians(tip_ang * 0.5)))
                else:
                    cone_h = 0.0
                if cone_h > tol:
                    r_tip_core = max(0.15, min(r_drill, 0.28 * r_drill))
                    segs.append((p1, p1, u_d, u_d, r_tip_core, drill_len, False))
                    p_mid = (
                        p1[0] + u_d[0] * (0.5 * cone_h),
                        p1[1] + u_d[1] * (0.5 * cone_h),
                        p1[2] + u_d[2] * (0.5 * cone_h),
                    )
                    segs.append((p_mid, p_mid, u_d, u_d, max(0.15, 0.5 * r_drill), max(1.0, drill_len - 0.5 * cone_h), False))
                    p_cyl = (
                        p1[0] + u_d[0] * cone_h,
                        p1[1] + u_d[1] * cone_h,
                        p1[2] + u_d[2] * cone_h,
                    )
                    segs.append((p_cyl, p_cyl, u_d, u_d, r_drill, max(1.0, drill_len - cone_h), False))
                else:
                    segs.append((p1, p1, u_d, u_d, r_drill, drill_len, False))
                continue
            segs.append((p0, p1, a0, a1, r, flute_l, bool(f1.is_ball)))
        if not segs:
            return 0, 0.0
        bvh = _rust_sim.TriangleBvh(verts_flat, idxs_flat)
        if hasattr(bvh, "check_mill_segments_gouge_json"):
            rep = json.loads(bvh.check_mill_segments_gouge_json(segs, tol))
            g_cnt = int(rep.get("gouge_count", 0))
            g_max = round(float(rep.get("max_gouge_mm", 0.0)), 4)
            return g_cnt, g_max

    base_v = np.asarray(verts_flat, dtype=np.float64).reshape(-1, 3)
    extra_flat = _interior_triangle_sample_points(part_mesh)
    if extra_flat:
        pts = np.vstack([base_v, np.asarray(extra_flat, dtype=np.float64).reshape(-1, 3)])
    else:
        pts = base_v
    if len(pts) == 0:
        return 0, 0.0

    max_pen_per_pt = np.zeros(len(pts), dtype=np.float64)

    iter_pairs: list[tuple[SimulationFrame, SimulationFrame]] = []
    if frames[0].motion != "rapid":
        iter_pairs.append((frames[0], frames[0]))
    for i in range(1, len(frames)):
        iter_pairs.append((frames[i - 1], frames[i]))

    for f0, f1 in iter_pairs:
        if f1.motion == "rapid":
            continue
        r = float(f1.tool_radius)
        if r <= 1e-4:
            continue
        if f1.motion == "drill":
            r = max(0.15, r - min(0.03, tol * 0.35))
            f0 = f1
        p0 = np.array([float(f0.x), float(f0.y), float(f0.z)], dtype=np.float64)
        p1 = np.array([float(f1.x), float(f1.y), float(f1.z)], dtype=np.float64)
        u = np.array([float(f1.ax), float(f1.ay), float(f1.az)], dtype=np.float64)
        un = float(np.linalg.norm(u))
        u = (u / un) if un > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        top0 = p0 + u * flute_l
        top1 = p1 + u * flute_l
        bmin = np.minimum(np.minimum(p0, p1), np.minimum(top0, top1)) - r
        bmax = np.maximum(np.maximum(p0, p1), np.maximum(top0, top1)) + r
        mask = (
            (pts[:, 0] >= bmin[0] + tol)
            & (pts[:, 0] <= bmax[0] - tol)
            & (pts[:, 1] >= bmin[1] + tol)
            & (pts[:, 1] <= bmax[1] - tol)
            & (pts[:, 2] >= bmin[2] + tol)
            & (pts[:, 2] <= bmax[2] - tol)
        )
        idx_cand = np.flatnonzero(mask)
        if idx_cand.size == 0:
            continue
        q = pts[idx_cand]
        d = p1 - p0
        du = float(np.dot(d, u))
        d_perp = d - du * u
        dp_len2 = float(np.dot(d_perp, d_perp))
        q_rel0 = q - p0
        h0 = q_rel0 @ u
        w0 = q_rel0 - h0[:, None] * u[None, :]
        if dp_len2 > 1e-9:
            t_star = np.clip((w0 @ d_perp) / dp_len2, 0.0, 1.0)
        else:
            d_len2 = float(np.dot(d, d))
            t_star = np.clip((q_rel0 @ d) / d_len2, 0.0, 1.0) if d_len2 > 1e-9 else np.zeros(len(q), dtype=np.float64)

        t_trials = (
            (t_star,)
            if abs(du) < 1e-5
            else (
                t_star,
                np.zeros_like(t_star),
                np.ones_like(t_star),
                0.5 * t_star,
                0.5 * (t_star + 1.0),
            )
        )
        best_seg_pen = np.zeros(len(q), dtype=np.float64)
        for t_vec in t_trials:
            pt_t = p0[None, :] + t_vec[:, None] * d[None, :]
            diff = q - pt_t
            h = diff @ u
            perp_v = diff - h[:, None] * u[None, :]
            r_perp = np.linalg.norm(perp_v, axis=1)
            if f1.is_ball:
                in_ball = (h > 0.0) & (h < r)
                in_cyl = (h >= r) & (h < flute_l)
                pen = np.zeros(len(q), dtype=np.float64)
                if np.any(in_ball):
                    d_sph = np.hypot(r_perp[in_ball], r - h[in_ball])
                    pen[in_ball] = np.maximum(0.0, r - d_sph)
                if np.any(in_cyl):
                    pen[in_cyl] = np.maximum(0.0, np.minimum(flute_l - h[in_cyl], r - r_perp[in_cyl]))
            else:
                valid_h = (h > 0.0) & (h < flute_l) & (r_perp < r)
                pen = np.zeros(len(q), dtype=np.float64)
                if np.any(valid_h):
                    pen[valid_h] = np.minimum(
                        np.minimum(h[valid_h], flute_l - h[valid_h]),
                        r - r_perp[valid_h],
                    )
            best_seg_pen = np.maximum(best_seg_pen, pen)

        cur_max = max_pen_per_pt[idx_cand]
        upd = best_seg_pen > cur_max
        if np.any(upd):
            max_pen_per_pt[idx_cand[upd]] = best_seg_pen[upd]

    gouged_mask = max_pen_per_pt > tol
    g_cnt = int(np.count_nonzero(gouged_mask))
    g_max = round(float(np.max(max_pen_per_pt[gouged_mask])), 4) if g_cnt > 0 else 0.0
    return g_cnt, g_max


_NOMINAL_TURNING_UNDERCUT_KINDS: frozenset[str] = frozenset(
    {
        "lathe_od_thread",
        "lathe_drill",
        "lathe_tap",
        "lathe_od_groove",
        "lathe_parting",
        "millturn_engrave_c_axis",
        "mill_curved_engrave",
    }
)


def _verify_analytic_turning_gouges(
    setup_tp: SetupToolpath,
    frames: list[SimulationFrame],
    part_mesh: tuple[list[float], list[int]],
    tolerance_mm: float = 0.08,
) -> tuple[int, float]:
    """Exact analytical gouge check for turning & mill-turn setups without coarse voxel rounding artifacts.

    - Live-tooling / polar / tilted milling ops (excluding explicit engraving enum kinds) are checked via
      exact BVH `_verify_analytic_mill_gouges` regardless of operation name.
    - Turning ops (`lathe_od_rough`, `lathe_od_finish`, `lathe_face`, `lathe_id_bore`) are checked analytically
      against target `(R, Z)` vertices; nominal STEP undercut profiles (thread troughs, 118-deg drill tips,
      relief grooves) are scoped strictly by exact `OperationKind` enum — never by operation name and never
      suppressing adjacent milling or turning operations.
    """
    if not frames or not part_mesh[0]:
        return 0, 0.0
    tol = max(float(tolerance_mm), 0.01)
    op_kind_by_id = {op.operation_id: str(op.operation_kind or "").lower() for op in setup_tp.operations}

    # 1. Check live-tool / polar / tilted milling frames via exact BVH cutter-vs-triangle audit
    mill_frames: list[SimulationFrame] = []
    engrave_frames: list[SimulationFrame] = []
    for f in frames:
        okind = op_kind_by_id.get(f.op_id, "")
        if f.live_tool and not f.is_polar:
            if okind in {"millturn_engrave_c_axis", "mill_curved_engrave"}:
                engrave_frames.append(f)
            elif okind not in _NOMINAL_TURNING_UNDERCUT_KINDS:
                mill_frames.append(f)
    mill_g_cnt, mill_g_max = (
        _verify_analytic_mill_gouges(mill_frames, part_mesh, tolerance_mm=tol)
        if mill_frames
        else (0, 0.0)
    )
    if engrave_frames:
        eng_cnt, eng_max = _verify_analytic_mill_gouges(
            engrave_frames, part_mesh, tolerance_mm=max(tol, 1.5)
        )
        mill_g_cnt += eng_cnt
        mill_g_max = max(mill_g_max, eng_max)

    # 2. Analytical 2D (R, Z) gouge check for OD/ID turning passes (NEW-P0-04).
    # Evaluates exact continuous outer/inner target envelope R(Z) by intersecting all mesh edges with
    # each queried Z slice — invariant to segment subdivision (0.1 mm / 0.01 mm), catches radial plunges,
    # and removes the fixed 2.5 mm groove exemption (threads retain only nominal thread-depth allowance).
    verts = np.asarray(part_mesh[0], dtype=np.float64).reshape(-1, 3)
    if len(verts) == 0:
        return mill_g_cnt, mill_g_max

    v_r_all = np.hypot(verts[:, 0], verts[:, 1])
    v_z_all = verts[:, 2]
    z_part_min = float(np.min(v_z_all))
    z_part_max = float(np.max(v_z_all))

    # Build unique edge array (za, zb, ra, rb) with za <= zb for exact continuous slice queries
    edge_za = np.empty(0, dtype=np.float64)
    edge_zb = np.empty(0, dtype=np.float64)
    edge_ra = np.empty(0, dtype=np.float64)
    edge_rb = np.empty(0, dtype=np.float64)
    if part_mesh[1]:
        raw_idx = np.asarray(part_mesh[1], dtype=np.int64)
        n_tri = len(raw_idx) // 3
        if n_tri > 0:
            tris = raw_idx[: n_tri * 3].reshape(-1, 3)
            tris = tris[np.all((tris >= 0) & (tris < len(verts)), axis=1)]
            if len(tris) > 0:
                edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
                edges.sort(axis=1)
                edges = np.unique(edges, axis=0)
                za_raw = v_z_all[edges[:, 0]]
                zb_raw = v_z_all[edges[:, 1]]
                ra_raw = v_r_all[edges[:, 0]]
                rb_raw = v_r_all[edges[:, 1]]
                swap = za_raw > zb_raw
                edge_za = np.where(swap, zb_raw, za_raw)
                edge_zb = np.where(swap, za_raw, zb_raw)
                edge_ra = np.where(swap, rb_raw, ra_raw)
                edge_rb = np.where(swap, ra_raw, rb_raw)

    def _slice_radii(z_q: float) -> tuple[Optional[float], Optional[float]]:
        """Return (outer_max_r, inner_min_r) of target part at exact plane Z = z_q."""
        rs_list: list[np.ndarray] = []
        if len(edge_za) > 0:
            m = (edge_za <= z_q + 1e-6) & (edge_zb >= z_q - 1e-6)
            if np.any(m):
                za_m = edge_za[m]
                zb_m = edge_zb[m]
                ra_m = edge_ra[m]
                rb_m = edge_rb[m]
                dz_m = zb_m - za_m
                flat = dz_m <= 1e-9
                r_interp = np.where(
                    flat,
                    np.maximum(ra_m, rb_m),
                    ra_m + np.clip((z_q - za_m) / np.where(flat, 1.0, dz_m), 0.0, 1.0) * (rb_m - ra_m),
                )
                rs_list.append(r_interp)
                if np.any(flat):
                    rs_list.append(np.minimum(ra_m[flat], rb_m[flat]))
        vm = np.abs(v_z_all - z_q) <= 1e-4
        if np.any(vm):
            rs_list.append(v_r_all[vm])
        if not rs_list:
            return None, None
        all_r = np.concatenate(rs_list)
        outer_r = float(np.max(all_r))
        inner_cand = all_r[(all_r > 0.25) & (all_r < outer_r - 0.25)]
        inner_r = float(np.min(inner_cand)) if len(inner_cand) > 0 else None
        return outer_r, inner_r

    shoulder_eps = min(tol, 0.025)
    uniq_mesh_zs = np.unique(np.round(v_z_all, 5))

    def _safe_od_target_r(z_q: float) -> Optional[float]:
        """Minimum outer envelope radius across [z_q - shoulder_eps, z_q + shoulder_eps] so shoulders never false-flag."""
        vals: list[float] = []
        for dz_s in (-shoulder_eps, 0.0, shoulder_eps):
            zs = z_q + dz_s
            if zs <= z_part_min + 1e-5 or zs >= z_part_max - 1e-5:
                return 0.0
            o_r, _ = _slice_radii(zs)
            if o_r is not None:
                vals.append(o_r)
        return min(vals) if vals else None

    def _safe_id_target_r(z_q: float) -> Optional[float]:
        """Maximum inner bore radius across [z_q - shoulder_eps, z_q + shoulder_eps] for ID boring verification."""
        vals: list[float] = []
        for dz_s in (-shoulder_eps, 0.0, shoulder_eps):
            zs = z_q + dz_s
            if zs <= z_part_min + 1e-5 or zs >= z_part_max - 1e-5:
                return None
            _, i_r = _slice_radii(zs)
            if i_r is not None:
                vals.append(i_r)
        return max(vals) if vals else None

    # Estimate nominal thread depth allowance per thread operation (STEP models often omit helical thread grooves)
    thread_allow_by_op: dict[str, float] = {}
    for op in setup_tp.operations:
        if str(op.operation_kind or "").lower() == "lathe_od_thread":
            pitches: list[float] = []
            for b in op.blocks:
                if b.thread_cycle is not None and float(b.thread_cycle.pitch) > 0.0:
                    pitches.append(float(b.thread_cycle.pitch))
                elif b.motion == MotionType.THREAD_PASS:
                    if b.feed is not None and float(b.feed) > 0.0:
                        pitches.append(float(b.feed))
            max_p = max(pitches) if pitches else 2.0
            thread_allow_by_op[op.operation_id] = min(3.2, max(tol, 0.68 * max_p + tol))

    turn_g_cnt = 0
    turn_g_max = 0.0

    for i in range(1, len(frames)):
        f1 = frames[i]
        f0 = frames[i - 1]
        if f1.op_id != f0.op_id or f1.live_tool or f1.is_polar:
            continue
        if f1.motion in {"rapid", "drill"}:
            continue
        okind = op_kind_by_id.get(f1.op_id, "")
        if okind in {"lathe_drill", "lathe_tap", "lathe_parting"}:
            continue
        is_thread_op = okind == "lathe_od_thread" or f1.motion == "thread"
        eff_tol = thread_allow_by_op.get(f1.op_id, min(2.0, max(tol, 1.35))) if is_thread_op else tol
        r0, z0 = float(f0.x), float(f0.z)
        r1, z1 = float(f1.x), float(f1.z)
        dz = z1 - z0
        dr = r1 - r0
        seg_len = math.hypot(dr, dz)
        if seg_len <= 1e-6:
            continue

        # Dense sampling along every cutting segment (including pure radial plunges, 0.05-0.1mm micro-segments,
        # and exact mesh vertex Z-planes so thin collars/flanges down to 0.06 mm never slip between samples!)
        if abs(dz) <= 1e-4:
            # Pure radial move (e.g. facing, shoulder climb, grooving plunge, or radial crash G01 X24)
            if z0 <= z_part_min + tol or z0 >= z_part_max - tol:
                continue
            if not f1.is_internal:
                r_deepest = min(r0, r1)
                if r_deepest > 0.05:
                    tgt_r = _safe_od_target_r(z0)
                    if tgt_r is not None and tgt_r > 0.05:
                        pen = tgt_r - r_deepest
                        if pen > eff_tol:
                            turn_g_cnt += 1
                            turn_g_max = max(turn_g_max, pen)
            else:
                r_widest = max(r0, r1)
                tgt_ir = _safe_id_target_r(z0)
                if tgt_ir is not None and r_widest > tgt_ir + eff_tol:
                    pen = r_widest - tgt_ir
                    turn_g_cnt += 1
                    turn_g_max = max(turn_g_max, pen)
            continue

        n_samples = max(2, min(160, int(math.ceil(abs(dz) / 0.25))))
        fracs = [s_k / n_samples for s_k in range(n_samples + 1)]
        z_lo_seg = min(z0, z1)
        z_hi_seg = max(z0, z1)
        in_seg_zs = uniq_mesh_zs[(uniq_mesh_zs > z_lo_seg + 1e-5) & (uniq_mesh_zs < z_hi_seg - 1e-5)]
        if len(in_seg_zs) > 0:
            for zv in in_seg_zs:
                fracs.append((float(zv) - z0) / dz)
            if len(in_seg_zs) >= 2:
                mids = 0.5 * (in_seg_zs[:-1] + in_seg_zs[1:])
                for zm in mids:
                    fracs.append((float(zm) - z0) / dz)
        seg_max_pen = 0.0
        for frac in fracs:
            zq = z0 + frac * dz
            if zq <= z_part_min + tol or zq >= z_part_max - tol:
                continue
            rq = r0 + frac * dr
            if f1.is_internal:
                tgt_ir = _safe_id_target_r(zq)
                if tgt_ir is not None and rq > tgt_ir + eff_tol:
                    pen = rq - tgt_ir
                    if pen > seg_max_pen:
                        seg_max_pen = pen
            else:
                if rq <= 0.05:
                    continue
                tgt_r = _safe_od_target_r(zq)
                if tgt_r is not None and tgt_r > 0.05:
                    pen = tgt_r - rq
                    if pen > eff_tol and pen > seg_max_pen:
                        seg_max_pen = pen
        if seg_max_pen > eff_tol:
            turn_g_cnt += 1
            turn_g_max = max(turn_g_max, seg_max_pen)

    turn_g_max = round(turn_g_max, 4)
    return mill_g_cnt + turn_g_cnt, max(mill_g_max, turn_g_max)


def _evaluate_sim_release_gate(
    *,
    collisions: list[SimulationCollision],
    dev_map: Optional[DeviationMapSummary],
    engine_name: str,
    removed_volume: float,
    frame_count: int,
    native_rust_verified: bool = True,
) -> tuple[bool, bool, str, list[str]]:
    """Compute unified (gouge_free, valid, release_gate, reasons) for a SimulationResult.

    Never suppresses gouges based on operation names or setup-wide keyword heuristics.
    Enforces explicit `native_rust_verified` boolean (NEW-P0-03): without native Rust verification,
    production release gate is ALWAYS `NOT_VERIFIED` (blocked unless `allow_draft=True`).
    """
    reasons: list[str] = []
    if collisions:
        reasons.extend(f"{c.code}: {c.message}" for c in collisions[:10])
    gouge_cnt = int(dev_map.gouge_count) if dev_map is not None else 0
    max_gouge = float(dev_map.max_gouge_mm) if dev_map is not None else 0.0
    gouge_free = gouge_cnt == 0
    if not gouge_free:
        reasons.append(f"GOUGE_DETECTED: {gouge_cnt} triangle/vertex gouge(s) (max={max_gouge:.4f} mm)")

    if reasons:
        return gouge_free, False, "FAIL", reasons
    if not native_rust_verified:
        return True, False, "NOT_VERIFIED", ["NATIVE_RUST_SIM_REQUIRED"]
    if "fallback" in engine_name.lower() and removed_volume <= 0.0 and frame_count > 0:
        return True, False, "NOT_VERIFIED", ["RUST_SIM_FALLBACK_NO_MATERIAL_REMOVAL"]
    return True, True, "PASS", []


class _FallbackLatheStock:
    """Pure Python/NumPy fallback when compiled Rust extension is unavailable."""

    def __init__(self, z_min: float, z_max: float, stock_r: float, inner_r: float, n_z: int = 240) -> None:
        self.z_min = z_min
        self.z_max = z_max
        self.n_z = n_z
        self.zs = np.linspace(z_min, z_max, n_z)
        self.dz = (z_max - z_min) / (n_z - 1)
        self.outer = np.full(n_z, stock_r, dtype=np.float64)
        self.inner = np.full(n_z, inner_r, dtype=np.float64)
        self.initial_vol = float(np.sum(math.pi * (self.outer**2 - self.inner**2) * self.dz))
        self.removed_vol = 0.0
        self.collisions: list[dict[str, Any]] = []

    def apply_turning_segment(
        self,
        r0: float,
        z0: float,
        r1: float,
        z1: float,
        nose_radius: float = 0.4,
        is_rapid: bool = False,
        is_internal: bool = False,
        chuck_z_limit: float = -55.0,
        op_id: str = "",
        block_index: int = 0,
    ) -> None:
        dist = math.hypot(r1 - r0, z1 - z0)
        steps = max(1, min(600, int(math.ceil(dist / 0.25))))
        rapid_flagged = False
        for s in range(steps + 1):
            t = s / steps
            r = max(0.0, r0 + t * (r1 - r0))
            z = z0 + t * (z1 - z0)
            if z < chuck_z_limit - 0.1:
                self.collisions.append(
                    {
                        "severity": "error",
                        "code": "CHUCK_COLLISION",
                        "operation_id": op_id,
                        "block_index": block_index,
                        "x": r * 2.0,
                        "y": 0.0,
                        "z": z,
                        "message": f"Tool Z={z:.2f} penetrated chuck limit {chuck_z_limit:.2f}",
                    }
                )
                return
            if self.z_min <= z <= self.z_max:
                iz = int(round((z - self.z_min) / self.dz))
                iz = max(0, min(self.n_z - 1, iz))
                if is_rapid:
                    if r < self.outer[iz] - 0.45 and r > self.inner[iz] + 0.45 and not rapid_flagged:
                        self.collisions.append(
                            {
                                "severity": "error",
                                "code": "RAPID_IN_STOCK",
                                "operation_id": op_id,
                                "block_index": block_index,
                                "x": r * 2.0,
                                "y": 0.0,
                                "z": z,
                                "message": f"Rapid G00 move inside stock at X(diam)={r * 2:.2f}, Z={z:.2f}",
                            }
                        )
                        rapid_flagged = True
                    continue
                if not is_internal and r < self.outer[iz]:
                    new_r = max(r, self.inner[iz])
                    self.removed_vol += math.pi * (self.outer[iz] ** 2 - new_r**2) * self.dz
                    self.outer[iz] = new_r
                elif is_internal and r > self.inner[iz]:
                    new_ri = min(r, self.outer[iz])
                    self.removed_vol += math.pi * (new_ri**2 - self.inner[iz] ** 2) * self.dz
                    self.inner[iz] = new_ri

    def apply_drill(self, z_start: float, z_bottom: float, drill_r: float, tip_angle_deg: float = 118.0) -> None:
        tip_h = drill_r / max(math.tan(math.radians(tip_angle_deg / 2.0)), 0.05)
        z_hi, z_lo = max(z_start, z_bottom), min(z_start, z_bottom)
        for iz, z in enumerate(self.zs):
            if z_lo <= z <= z_hi:
                dist = z - z_lo
                rc = drill_r * min(1.0, max(0.0, dist / tip_h)) if dist < tip_h else drill_r
                if rc > self.inner[iz]:
                    nr = min(rc, self.outer[iz])
                    self.removed_vol += math.pi * (nr**2 - self.inner[iz] ** 2) * self.dz
                    self.inner[iz] = nr

    def apply_polar_mill_segment(self, *args: Any, **kwargs: Any) -> None:
        pass

    def flip_for_setup2(self, part_z_length: float) -> None:
        z_old = np.clip(-part_z_length - self.zs, self.z_min, self.z_max)
        self.outer = np.interp(z_old, self.zs, self.outer)
        self.inner = np.interp(z_old, self.zs, self.inner)
        self.collisions.clear()

    def clone_stock(self) -> "_FallbackLatheStock":
        c = _FallbackLatheStock(self.z_min, self.z_max, 0.0, 0.0, n_z=self.n_z)
        c.outer = self.outer.copy()
        c.inner = self.inner.copy()
        c.initial_vol = self.initial_vol
        c.removed_vol = self.removed_vol
        c.collisions = list(self.collisions)
        return c

    def initial_volume_mm3(self) -> float:
        return self.initial_vol

    def removed_volume_mm3(self) -> float:
        return self.removed_vol

    def current_volume_mm3(self) -> float:
        return float(np.sum(math.pi * (self.outer**2 - self.inner**2) * self.dz))

    def radial_profile(self) -> list[tuple[float, float, float]]:
        return [(float(self.zs[i]), float(self.outer[i]), float(self.inner[i])) for i in range(self.n_z)]

    def collisions_json(self) -> str:
        return json.dumps(self.collisions)

    def to_mesh(self) -> tuple[list[float], list[int]]:
        nt = 36
        verts: list[float] = []
        idxs: list[int] = []
        for iz in range(self.n_z):
            z = float(self.zs[iz])
            r = float(self.outer[iz])
            for it in range(nt):
                ang = 2.0 * math.pi * it / nt
                verts.extend([r * math.cos(ang), r * math.sin(ang), z])
        for iz in range(self.n_z - 1):
            for it in range(nt):
                itn = (it + 1) % nt
                a, b = iz * nt + it, iz * nt + itn
                c, d = (iz + 1) * nt + itn, (iz + 1) * nt + it
                idxs.extend([a, b, c, a, c, d])
        return verts, idxs


def bind_frames_to_gcode_lines(
    frames: list[SimulationFrame],
    gcode: str,
    dialect: str = "haas",
) -> list[Optional[int]]:
    """Map each SimulationFrame per-operation to its 1-based G-code line number for accurate playback sync."""
    if not frames or not gcode:
        return [f.gcode_line for f in frames]

    is_sinumerik = dialect.lower() == "sinumerik"
    lines = gcode.splitlines()

    def _is_motion_line(raw: str) -> bool:
        s = raw.strip()
        if not s or s.startswith("%") or s.startswith(";") or (s.startswith("(") and s.endswith(")")):
            return False
        # Strip inline N-numbers for matching
        s_clean = re.sub(r"^N\d+\s+", "", s)
        if not s_clean or s_clean.startswith(";") or (s_clean.startswith("(") and s_clean.endswith(")")):
            return False
        if any(skip in s_clean for skip in ("G28", "G53", "SUPA", "G68.2", "CYCLE800", "LIMS=", "G50 ")):
            return False
        # On Sinumerik, header 'G18 G71 G90 G95 DIAMON G54' is metric units, NOT a motion/cycle block
        if is_sinumerik and "DIAMON" in s_clean:
            return False
        if is_sinumerik and "G17 G71 G90" in s_clean:
            return False
        # После первого G0/G1 стойка разрешает кадры с одной осью, например N70 Y-6.218.
        if re.match(r"^[XYZABCUVW][+-]?(?:\d|\.\d)", s_clean):
            return True
        tokens = (
            "G00", "G01", "G02", "G03", "G32", "G33", "G76", "G81", "G83", "G84", "G85",
            "G0 ", "G1 ", "G2 ", "G3 ", "CYCLE83", "CYCLE84", "CYCLE97", " X", " Y", " Z", " C", " W",
        )
        if not is_sinumerik:
            tokens = tokens + ("G71",)
        return any(tok in s_clean for tok in tokens)

    # Group frames into contiguous operation runs preserving execution order
    op_runs: list[tuple[str, list[int]]] = []
    for i, f in enumerate(frames):
        if not op_runs or op_runs[-1][0] != f.op_id:
            op_runs.append((f.op_id, [i]))
        else:
            op_runs[-1][1].append(i)

    # Split G-code into operation sections by top-level operation comment headers "(01 ...)" or "; 01 ..."
    section_starts: list[int] = []
    for idx, raw in enumerate(lines, start=1):
        s = re.sub(r"^N\d+\s+", "", raw.strip())
        if re.match(r"^\(\d{2}\s+[^)]+\)$", s) or re.match(r"^;\s*\d{2}\s+\S+", s):
            section_starts.append(idx)

    if len(section_starts) == len(op_runs):
        # Exact per-operation section mapping!
        for run_idx, (_, frame_indices) in enumerate(op_runs):
            start_ln = section_starts[run_idx]
            end_ln = section_starts[run_idx + 1] - 1 if (run_idx + 1) < len(section_starts) else len(lines)
            sec_motion = [ln for ln in range(start_ln, end_ln + 1) if _is_motion_line(lines[ln - 1])]
            if not sec_motion:
                sec_motion = [start_ln]
            m_len = len(sec_motion)
            f_len = len(frame_indices)
            # При смене операции повторный выход в ту же точку может не попасть в УП.
            first = frame_indices[0]
            if first and f_len == m_len + 1:
                prev, cur = frames[first - 1], frames[first]
                if (
                    prev.motion == cur.motion == "rapid"
                    and prev.channel == cur.channel
                    and prev.tool_number == cur.tool_number
                    and all(getattr(prev, axis) == getattr(cur, axis) for axis in "xyzabc")
                ):
                    cur.gcode_line = prev.gcode_line
                    frame_indices = frame_indices[1:]
                    f_len -= 1
            for k, fi in enumerate(frame_indices):
                mapped = sec_motion[min(m_len - 1, int(round(k * (m_len - 1) / max(f_len - 1, 1))))]
                frames[fi].gcode_line = mapped
        return [f.gcode_line for f in frames]

    # Fallback: proportional mapping over all filtered motion lines
    motion_lines = [idx for idx, raw in enumerate(lines, start=1) if _is_motion_line(raw)]
    if not motion_lines:
        return [f.gcode_line for f in frames]
    m_len = len(motion_lines)
    f_len = len(frames)
    for i, f in enumerate(frames):
        mapped_idx = min(m_len - 1, int(round(i * (m_len - 1) / max(f_len - 1, 1))))
        f.gcode_line = motion_lines[mapped_idx]
    return [f.gcode_line for f in frames]


def _transform_part_verts_for_setup(
    part_verts: list[float],
    setup: SetupSpec,
    is_mill: bool,
) -> list[float]:
    """Align CAD part mesh vertices into setup-local coordinates matching the 3D viewport."""
    if is_mill or not part_verts:
        return part_verts
    arr = np.asarray(part_verts, dtype=np.float32).reshape(-1, 3).copy()
    z_min = float(np.min(arr[:, 2]))
    z_max = float(np.max(arr[:, 2]))
    orig_z = float(setup.wcs.origin_z)
    if setup.wcs.flipped:
        ref_z = orig_z if (abs(orig_z) > 1e-6 or z_max <= 1e-3) else float(setup.wcs.part_z_length)
        arr[:, 2] -= ref_z
    elif z_max <= 1e-3 and z_min < -1e-3 and abs(orig_z) <= 1e-6:
        arr[:, 2] -= z_max
    else:
        arr[:, 0] = -arr[:, 0]
        arr[:, 2] = orig_z - arr[:, 2]
    return arr.ravel().tolist()


def _attach_collision_frame_indices(
    raw_colls: list[dict[str, Any]],
    frames: list[SimulationFrame],
    block_to_frame: Optional[dict[tuple[str, int], int]] = None,
    is_lathe: bool = False,
) -> list[dict[str, Any]]:
    """Ensure every collision dict carries valid frame_index / frame_end_index for UI slider inspection."""
    if not raw_colls or not frames:
        return raw_colls

    op_frames: dict[str, list[int]] = {}
    for idx, f in enumerate(frames):
        op_frames.setdefault(f.op_id, []).append(idx)

    enriched: list[dict[str, Any]] = []
    max_idx = len(frames) - 1
    for item in raw_colls:
        c = dict(item)
        fi = c.get("frame_index")
        if fi is None:
            op_id = str(c.get("operation_id", ""))
            b_idx = int(c.get("block_index", 0) or 0)
            mapped = block_to_frame.get((op_id, b_idx)) if block_to_frame else None
            if mapped is not None:
                fi = mapped
            else:
                candidates = op_frames.get(op_id, [])
                if candidates:
                    cx = float(c.get("x", 0.0))
                    # LatheDexelStock reports diameter X (2*r) for CHUCK_COLLISION / RAPID_IN_STOCK,
                    # whereas SimulationFrame.x stores radius r.
                    if is_lathe and c.get("code") in {"CHUCK_COLLISION", "RAPID_IN_STOCK"}:
                        cx *= 0.5
                    cy = float(c.get("y", 0.0))
                    cz = float(c.get("z", 0.0))
                    fi = min(
                        candidates,
                        key=lambda i: (
                            (frames[i].x - cx) ** 2
                            + (frames[i].y - cy) ** 2
                            + (frames[i].z - cz) ** 2
                        ),
                    )
                else:
                    fi = max(0, min(max_idx, b_idx))
        else:
            fi = max(0, min(max_idx, int(fi)))

        fe = c.get("frame_end_index")
        fe = fi if fe is None else max(fi, min(max_idx, int(fe)))
        c["frame_index"] = fi
        c["frame_end_index"] = fe
        enriched.append(c)
    return enriched


def _bind_frames_to_gantt_times(
    frames: list[SimulationFrame],
    gantt_res: Any,
) -> None:
    """Attach exact cycle timestamps (t_start_sec, t_sec) from dual-turret Gantt schedule (including WAITM delays).

    Prefers exact 1-to-1 `(channel, op_id, block_index)` matching so canned cycles (`G71`/`G76`)
    that emit multiple Gantt passes per CLData block map strictly to that block's real [t_start, t_end]
    window instead of drifting across neighbouring blocks.
    """
    if not frames or gantt_res is None:
        return
    segs = getattr(gantt_res, "segments", None) or []
    motion_by_key: dict[tuple[int, str], list[Any]] = {}
    segs_by_block: dict[tuple[int, str, int], list[Any]] = {}
    for seg in segs:
        kind = getattr(seg, "kind", "")
        ch = int(seg.channel)
        op_id = str(seg.op_id)
        if kind in {"cut", "rapid", "subspindle"}:
            motion_by_key.setdefault((ch, op_id), []).append(seg)
        b_idx = getattr(seg, "block_index", None)
        if b_idx is not None and kind in {"cut", "rapid", "subspindle", "tool_change", "sync"}:
            segs_by_block.setdefault((ch, op_id, int(b_idx)), []).append(seg)

    frames_by_key: dict[tuple[int, str], list[SimulationFrame]] = {}
    for f in frames:
        frames_by_key.setdefault((int(f.channel), str(f.op_id)), []).append(f)

    for key, flist in frames_by_key.items():
        ch, op_id = key
        # Check if exact block_index metadata is present on both frames and Gantt segments
        has_exact_blocks = any(
            f.block_index is not None and (ch, op_id, int(f.block_index)) in segs_by_block
            for f in flist
        )
        if has_exact_blocks:
            # Group consecutive frames sharing the same block_index (e.g. G71 profile points)
            frames_by_bidx: dict[int, list[SimulationFrame]] = {}
            for f in flist:
                if f.block_index is not None:
                    frames_by_bidx.setdefault(int(f.block_index), []).append(f)
            for b_idx, b_frames in frames_by_bidx.items():
                b_segs = segs_by_block.get((ch, op_id, b_idx))
                if not b_segs:
                    continue
                t0 = float(b_segs[0].t_start)
                t1 = float(b_segs[-1].t_end)
                m = len(b_frames)
                if m == 1:
                    b_frames[0].t_start_sec = round(t0, 4)
                    b_frames[0].t_sec = round(t1, 4)
                else:
                    span = max(0.0, t1 - t0)
                    for k, bf in enumerate(b_frames):
                        bf.t_start_sec = round(t0 + span * (k / m), 4)
                        bf.t_sec = round(t0 + span * ((k + 1) / m), 4)

            # Fill any zero-distance / unmatched frames in this operation by local neighbour continuity
            op_segs = motion_by_key.get(key) or []
            op_start = float(op_segs[0].t_start) if op_segs else 0.0
            prev_t = op_start
            for f in flist:
                if f.t_sec is None:
                    f.t_start_sec = round(prev_t, 4)
                    f.t_sec = round(prev_t, 4)
                else:
                    prev_t = f.t_sec
            continue

        # Fallback for synthetic frames/segments without block_index metadata
        slist = motion_by_key.get(key)
        if not slist:
            continue
        n_f = len(flist)
        n_s = len(slist)
        if n_f == n_s:
            for f, seg in zip(flist, slist):
                f.t_start_sec = round(float(seg.t_start), 4)
                f.t_sec = round(float(seg.t_end), 4)
        else:
            for idx, f in enumerate(flist):
                pos = (idx / max(n_f - 1, 1)) * (n_s - 1) if n_f > 1 else 0.0
                si = min(n_s - 1, int(round(pos)))
                seg = slist[si]
                f.t_start_sec = round(float(seg.t_start), 4)
                f.t_sec = round(float(seg.t_end), 4)

    last_t_by_ch: dict[int, float] = {}
    for f in frames:
        ch = int(f.channel)
        if f.t_sec is None:
            lt = last_t_by_ch.get(ch, 0.0)
            f.t_start_sec = round(lt, 4)
            f.t_sec = round(lt, 4)
        else:
            last_t_by_ch[ch] = f.t_sec


def simulate_setup(
    setup: SetupSpec,
    setup_tp: SetupToolpath,
    project: ProjectSpec,
    machine: MachineProfile,
    include_mesh: bool = True,
    n_z: int = 240,
    n_theta: int = 72,
    part_mesh: Optional[tuple[list[float], list[int]]] = None,
    deviation_tolerance_mm: float = 0.08,
    use_volumetric_ipw: Optional[bool] = None,
    initial_ipw: Optional[Any] = None,
    holders: Optional[list[HolderSpec]] = None,
) -> SimulationResult:
    """Execute 3D Dexel or Volumetric SDF/Voxel IPW simulation & BVH collision detection for a CNC setup."""
    is_5axis = machine.kind == MachineKind.MILL_5AXIS
    is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
    has_baxis_op = any(op.operation_kind == "millturn_baxis_feature" for op in setup_tp.operations)
    volumetric = (
        use_volumetric_ipw if use_volumetric_ipw is not None else (is_5axis or has_baxis_op)
    ) and HAS_RUST_VOXEL

    if is_mill and volumetric:
        return _simulate_5axis_volumetric(
            setup,
            setup_tp,
            project,
            machine,
            include_mesh=include_mesh,
            part_mesh=part_mesh,
            deviation_tolerance_mm=deviation_tolerance_mm,
            initial_ipw=initial_ipw,
            holders=holders,
        )
    if is_mill:
        return _simulate_mill_3axis(
            setup,
            setup_tp,
            project,
            machine,
            include_mesh=include_mesh,
            is_5axis=is_5axis,
            part_mesh=part_mesh,
            deviation_tolerance_mm=deviation_tolerance_mm,
            holders=holders,
        )
    return _simulate_turnmill(
        setup,
        setup_tp,
        project,
        machine,
        include_mesh=include_mesh,
        n_z=n_z,
        n_theta=n_theta,
        part_mesh=part_mesh,
        deviation_tolerance_mm=deviation_tolerance_mm,
        use_volumetric_ipw=volumetric,
        initial_ipw=initial_ipw,
        holders=holders,
    )


def _resolve_op_holders(
    setup_tp: SetupToolpath,
    project: ProjectSpec,
    holders: Optional[list[HolderSpec]] = None,
) -> dict[str, dict[str, float]]:
    """Build per-operation HolderSpec envelope dimensions from built-in and user-imported holder libraries."""
    holders_by_id = {h.id: h for h in default_holder_library()}
    if holders:
        for h in holders:
            holders_by_id[h.id] = h
    op_holders: dict[str, dict[str, float]] = {}
    for op_tp in setup_tp.operations:
        try:
            tool = project.get_tool(op_tp.tool_id)
        except KeyError:
            continue
        if tool.holder_id and tool.holder_id in holders_by_id:
            h = holders_by_id[tool.holder_id]
            op_holders[op_tp.operation_id] = {
                "gauge_length_mm": float(h.gauge_length_mm),
                "body_diameter_mm": float(h.body_diameter_mm),
                "collet_diameter_mm": float(h.collet_diameter_mm),
                "flute_length_mm": float(tool.flute_length),
            }
        else:
            op_holders[op_tp.operation_id] = {
                "flute_length_mm": float(tool.flute_length),
            }
    return op_holders


def _simulate_turnmill(
    setup: SetupSpec,
    setup_tp: SetupToolpath,
    project: ProjectSpec,
    machine: MachineProfile,
    include_mesh: bool = True,
    n_z: int = 240,
    n_theta: int = 72,
    part_mesh: Optional[tuple[list[float], list[int]]] = None,
    deviation_tolerance_mm: float = 0.08,
    use_volumetric_ipw: bool = False,
    initial_ipw: Optional[Any] = None,
    holders: Optional[list[HolderSpec]] = None,
) -> SimulationResult:
    z_max = round(setup.stock.face_allowance, 3)
    z_min = round(-setup.wcs.part_z_length, 3)
    stock_r = setup.stock.diameter / 2.0
    is_hex = setup.stock.kind == StockKind.HEX_BAR
    hex_phase_deg = float(getattr(setup.stock, "hex_phase_deg", 0.0))
    chuck_limit = setup.wcs.chuck_z_limit
    carried_over = False
    is_voxel = False

    if initial_ipw is not None and hasattr(initial_ipw, "clone_stock") and hasattr(initial_ipw, "flip_for_setup2"):
        stock: Any = initial_ipw.clone_stock()
        stock.flip_for_setup2(float(setup.wcs.part_z_length))
        carried_over = True
        is_voxel = HAS_RUST_VOXEL and isinstance(stock, _rust_sim.VoxelIpwStock)
        engine_name = (
            "Rust opencam-sim (Volumetric 3D SDF/Voxel IPW Carry-Over)"
            if is_voxel
            else "Rust opencam-sim (Dexel Polar 3D + IPW Carry-Over)"
        )
        if not HAS_RUST_SIM:
            engine_name = "Python NumPy Fallback (IPW Carry-Over)"
    elif use_volumetric_ipw and HAS_RUST_VOXEL:
        if is_hex:
            stock = _rust_sim.VoxelIpwStock.new_hex_bar(z_min, z_max, stock_r, 64, 64, 96, hex_phase_deg)
        else:
            stock = _rust_sim.VoxelIpwStock.new_cylinder(z_min, z_max, stock_r, 64, 64, 96)
        is_voxel = True
        engine_name = "Rust opencam-sim (Volumetric 3D SDF/Voxel IPW)"
    elif HAS_RUST_SIM:
        stock = _rust_sim.LatheDexelStock(
            z_min, z_max, stock_r, setup.stock.inner_diameter / 2.0, is_hex, n_z, n_theta, hex_phase_deg
        )
        engine_name = "Rust opencam-sim (Dexel Polar 3D)"
    else:
        stock = _FallbackLatheStock(z_min, z_max, stock_r, setup.stock.inner_diameter / 2.0, n_z=n_z)
        engine_name = "Python NumPy Fallback"

    init_v = round(float(stock.current_volume_mm3() if carried_over else stock.initial_volume_mm3()), 2)
    removed_before = float(stock.removed_volume_mm3()) if carried_over else 0.0

    frames: list[SimulationFrame] = []
    block_to_frame: dict[tuple[str, int], int] = {}
    cur_x, cur_y, cur_z, cur_c = stock_r + 10.0, 0.0, 15.0, 0.0
    cur_b = 0.0
    cur_feed, cur_rpm = 0.0, 0.0

    def _tilted_plane_basis(
        axis_vec: tuple[float, float, float],
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        alen = math.sqrt(axis_vec[0] ** 2 + axis_vec[1] ** 2 + axis_vec[2] ** 2)
        n = (axis_vec[0] / alen, axis_vec[1] / alen, axis_vec[2] / alen) if alen > 1e-9 else (0.0, 0.0, 1.0)
        ref = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
        ux = ref[1] * n[2] - ref[2] * n[1]
        uy = ref[2] * n[0] - ref[0] * n[2]
        uz = ref[0] * n[1] - ref[1] * n[0]
        ul = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        u = (ux / ul, uy / ul, uz / ul)
        v = (
            n[1] * u[2] - n[2] * u[1],
            n[2] * u[0] - n[0] * u[2],
            n[0] * u[1] - n[1] * u[0],
        )
        return u, v, n

    for op_tp in setup_tp.operations:
        tool = project.get_tool(op_tp.tool_id)
        is_internal = op_tp.operation_kind == "lathe_id_bore"
        is_ball = tool.category.value == "ballmill"
        in_polar = False
        in_tilted = False
        tilt_origin = (0.0, 0.0, 0.0)
        tilt_u = (1.0, 0.0, 0.0)
        tilt_v = (0.0, 1.0, 0.0)
        tilt_n = (0.0, 0.0, 1.0)
        loc_x, loc_y, loc_z = 0.0, 0.0, 15.0
        prev_tilt_world: Optional[tuple[float, float, float]] = None
        cur_x = stock_r + 10.0
        cur_y = 0.0
        cur_z = 15.0
        cur_b = 0.0
        cur_c = 0.0

        for b_idx, b in enumerate(op_tp.blocks):
            if b.spindle_speed is not None:
                cur_rpm = b.spindle_speed
            if b.feed is not None:
                cur_feed = b.feed
            if b.motion == MotionType.POLAR_ON:
                in_polar = True
                continue
            if b.motion == MotionType.POLAR_OFF:
                in_polar = False
                continue
            if b.motion == MotionType.TILTED_PLANE_ON:
                in_tilted = True
                cur_b = 0.0 if b.b is None else float(b.b)
                cur_c = cur_c if b.c is None else float(b.c)
                tilt_origin = (
                    0.0 if b.x is None else float(b.x),
                    0.0 if b.y is None else float(b.y),
                    0.0 if b.z is None else float(b.z),
                )
                ax_raw = (
                    b.tool_axis
                    if b.tool_axis is not None
                    else forward_tool_axis(0.0, cur_b, cur_c, machine.five_axis_kinematics)
                )
                tilt_u, tilt_v, tilt_n = _tilted_plane_basis(ax_raw)
                loc_x, loc_y, loc_z = 0.0, 0.0, 15.0
                prev_tilt_world = None
                continue
            if b.motion == MotionType.TILTED_PLANE_OFF:
                in_tilted = False
                cur_b = 0.0
                prev_tilt_world = None
                continue

            if b.motion == MotionType.DRILL_CYCLE and b.drill_cycle:
                dc = b.drill_cycle
                if in_tilted:
                    hx = loc_x if b.x is None else float(b.x)
                    hy = loc_y if b.y is None else float(b.y)
                    p_top = (
                        tilt_origin[0] + hx * tilt_u[0] + hy * tilt_v[0] + dc.r_plane * tilt_n[0],
                        tilt_origin[1] + hx * tilt_u[1] + hy * tilt_v[1] + dc.r_plane * tilt_n[1],
                        tilt_origin[2] + hx * tilt_u[2] + hy * tilt_v[2] + dc.r_plane * tilt_n[2],
                    )
                    p_bot = (
                        tilt_origin[0] + hx * tilt_u[0] + hy * tilt_v[0] + dc.z_bottom * tilt_n[0],
                        tilt_origin[1] + hx * tilt_u[1] + hy * tilt_v[1] + dc.z_bottom * tilt_n[1],
                        tilt_origin[2] + hx * tilt_u[2] + hy * tilt_v[2] + dc.z_bottom * tilt_n[2],
                    )
                    if is_voxel and hasattr(stock, "apply_5axis_sweep"):
                        stock.apply_5axis_sweep(
                            p_top,
                            tilt_n,
                            p_bot,
                            tilt_n,
                            max(tool.diameter / 2.0, 0.2),
                            max(tool.flute_length, abs(dc.r_plane - dc.z_bottom) + 4.0),
                            False,
                            False,
                            op_tp.operation_id,
                            b_idx,
                        )
                    block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                    for m_lbl, pt in (("rapid", p_top), ("drill", p_bot), ("rapid", p_top)):
                        frames.append(
                            SimulationFrame(
                                op_id=op_tp.operation_id,
                                op_name=op_tp.operation_name,
                                tool_number=op_tp.tool_number,
                                live_tool=True,
                                tool_radius=round(max(tool.diameter / 2.0, 0.2), 3),
                                tip_angle_deg=tool.tip_angle_deg,
                                motion=m_lbl,
                                x=round(pt[0], 3),
                                y=round(pt[1], 3),
                                z=round(pt[2], 3),
                                b=round(cur_b, 3),
                                c=round(cur_c, 3),
                                ax=round(tilt_n[0], 5),
                                ay=round(tilt_n[1], 5),
                                az=round(tilt_n[2], 5),
                                feed=dc.feed,
                                spindle_rpm=cur_rpm,
                                channel=b.channel,
                                block_index=b_idx,
                            )
                        )
                    loc_x, loc_y, loc_z = hx, hy, dc.r_plane
                    prev_tilt_world = p_top
                    cur_x, cur_y, cur_z = p_top
                    continue

                stock.apply_drill(dc.r_plane, dc.z_bottom, tool.diameter / 2.0, tool.tip_angle_deg)
                block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        tool_radius=round(tool.diameter / 2.0, 3),
                        tip_angle_deg=tool.tip_angle_deg,
                        motion="drill",
                        x=0.0,
                        y=0.0,
                        z=dc.z_bottom,
                        feed=dc.feed,
                        spindle_rpm=cur_rpm,
                        channel=b.channel,
                        block_index=b_idx,
                    )
                )
                cur_x, cur_z = 0.0, dc.r_plane
                continue

            if b.motion == MotionType.ROUGH_CYCLE and b.rough_cycle:
                rc = b.rough_cycle
                pts = rc.profile_points
                if len(pts) >= 2:
                    allow_r = max(0.0, float(rc.allowance_x)) * 0.5
                    allow_z = max(0.0, float(rc.allowance_z))
                    ap = max(0.1, float(rc.depth_of_cut))
                    ret = max(0.2, float(rc.retract))
                    offset_pts = [(r + allow_r, pz + allow_z) for (r, pz) in pts]
                    r_min_prof = min(r for r, _ in offset_pts)
                    r_max_prof = max(r for r, _ in offset_pts)
                    r_start = max(stock_r, r_max_prof)
                    z_front = max(pz for _, pz in offset_pts)
                    z_back = min(pz for _, pz in offset_pts)
                    z_approach = z_front + 0.5

                    block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))

                    # Emit genuine radial roughing passes stepping by rc.depth_of_cut down to r_min_prof
                    pass_radii: list[float] = []
                    r_cur = r_start - ap
                    guard_passes = 0
                    while r_cur > r_min_prof + 1e-3 and guard_passes < 200:
                        pass_radii.append(round(r_cur, 4))
                        r_cur -= ap
                        guard_passes += 1
                    if not pass_radii or abs(pass_radii[-1] - r_min_prof) > 1e-3:
                        pass_radii.append(round(r_min_prof, 4))

                    for r_pass in pass_radii:
                        # Determine furthest Z reachable at radius r_pass before hitting offset profile
                        z_stop = z_front
                        for i in range(len(offset_pts) - 1):
                            ra, za = offset_pts[i]
                            rb, zb = offset_pts[i + 1]
                            if ra <= r_pass + 1e-6 and rb <= r_pass + 1e-6:
                                z_stop = min(z_stop, za, zb)
                            elif (ra <= r_pass < rb) or (rb <= r_pass < ra):
                                denom = rb - ra
                                t_hit = (r_pass - ra) / denom if abs(denom) > 1e-9 else 0.0
                                z_hit = za + t_hit * (zb - za)
                                if ra <= r_pass:
                                    z_stop = min(z_stop, za, z_hit)
                                    break
                                z_stop = min(z_stop, z_hit)
                            elif ra > r_pass + 1e-6:
                                break
                        z_stop = max(z_back, min(z_front, z_stop))
                        if z_stop < z_front - 1e-4:
                            stock.apply_turning_segment(
                                r_pass,
                                z_approach,
                                r_pass,
                                z_stop,
                                tool.nose_radius,
                                False,
                                False,
                                chuck_limit,
                                op_tp.operation_id,
                                b_idx,
                            )
                            r_ret = round(min(r_start + 1.0, r_pass + ret), 3)
                            for m_lbl, fx, fz in (
                                ("rapid", r_pass, round(z_approach, 3)),
                                ("linear", r_pass, round(z_stop, 3)),
                                ("linear", r_ret, round(min(z_approach, z_stop + ret), 3)),
                                ("rapid", r_ret, round(z_approach, 3)),
                            ):
                                frames.append(
                                    SimulationFrame(
                                        op_id=op_tp.operation_id,
                                        op_name=op_tp.operation_name,
                                        tool_number=op_tp.tool_number,
                                        motion=m_lbl,
                                        x=fx,
                                        y=0.0,
                                        z=fz,
                                        feed=rc.feed,
                                        spindle_rpm=cur_rpm,
                                        channel=b.channel,
                                        block_index=b_idx,
                                    )
                                )

                    # Semi-finish contour trace along allowance-offset profile (preserves U/W finishing stock)
                    for i in range(len(offset_pts) - 1):
                        r0, pz0 = offset_pts[i]
                        r1, pz1 = offset_pts[i + 1]
                        stock.apply_turning_segment(
                            r0, pz0, r1, pz1, tool.nose_radius, False, False, chuck_limit, op_tp.operation_id, b_idx
                        )
                        frames.append(
                            SimulationFrame(
                                op_id=op_tp.operation_id,
                                op_name=op_tp.operation_name,
                                tool_number=op_tp.tool_number,
                                motion="linear",
                                x=round(r1, 3),
                                y=0.0,
                                z=round(pz1, 3),
                                feed=rc.feed,
                                spindle_rpm=cur_rpm,
                                channel=b.channel,
                                block_index=b_idx,
                            )
                        )
                continue

            if b.motion == MotionType.THREAD_PASS and b.thread_cycle and b.thread_cycle.use_g76:
                tc = b.thread_cycle
                stock.apply_turning_segment(
                    tc.minor_diameter / 2.0,
                    tc.z_start,
                    tc.minor_diameter / 2.0,
                    tc.z_end,
                    0.2,
                    False,
                    False,
                    chuck_limit,
                    op_tp.operation_id,
                    b_idx,
                )
                block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        motion="thread",
                        x=tc.minor_diameter / 2.0,
                        y=0.0,
                        z=tc.z_end,
                        feed=tc.pitch,
                        spindle_rpm=cur_rpm,
                        channel=b.channel,
                        block_index=b_idx,
                    )
                )
                continue

            if b.motion not in {
                MotionType.RAPID,
                MotionType.LINEAR,
                MotionType.ARC_CW,
                MotionType.ARC_CCW,
                MotionType.THREAD_PASS,
            }:
                continue

            is_rapid = b.motion == MotionType.RAPID
            if in_tilted:
                nlx = loc_x if b.x is None else float(b.x)
                nly = loc_y if b.y is None else float(b.y)
                nlz = loc_z if b.z is None else float(b.z)
                wx = tilt_origin[0] + nlx * tilt_u[0] + nly * tilt_v[0] + nlz * tilt_n[0]
                wy = tilt_origin[1] + nlx * tilt_u[1] + nly * tilt_v[1] + nlz * tilt_n[1]
                wz = tilt_origin[2] + nlx * tilt_u[2] + nly * tilt_v[2] + nlz * tilt_n[2]
                if is_voxel and prev_tilt_world is not None and hasattr(stock, "apply_5axis_sweep"):
                    stock.apply_5axis_sweep(
                        prev_tilt_world,
                        tilt_n,
                        (wx, wy, wz),
                        tilt_n,
                        max(tool.diameter / 2.0, 0.2),
                        max(tool.flute_length, 16.0),
                        is_ball,
                        is_rapid,
                        op_tp.operation_id,
                        b_idx,
                    )
                block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        live_tool=True,
                        is_ball=is_ball,
                        tool_radius=round(max(tool.diameter / 2.0, 0.2), 3),
                        motion=b.motion.value,
                        x=round(wx, 3),
                        y=round(wy, 3),
                        z=round(wz, 3),
                        b=round(cur_b, 3),
                        c=round(cur_c, 3),
                        ax=round(tilt_n[0], 5),
                        ay=round(tilt_n[1], 5),
                        az=round(tilt_n[2], 5),
                        feed=cur_feed,
                        spindle_rpm=cur_rpm,
                        channel=b.channel,
                        block_index=b_idx,
                    )
                )
                loc_x, loc_y, loc_z = nlx, nly, nlz
                prev_tilt_world = (wx, wy, wz)
                cur_x, cur_y, cur_z = wx, wy, wz
                continue

            nx = cur_x if b.x is None else b.x
            ny = cur_y if b.y is None else b.y
            nz = cur_z if b.z is None else b.z
            nc = cur_c if b.c is None else b.c

            if in_polar or b.is_polar_coords:
                # Virtual Cartesian (X, C) for C-axis polar milling
                stock.apply_polar_mill_segment(
                    cur_x,
                    cur_c,
                    cur_z,
                    nx,
                    nc,
                    nz,
                    max(tool.diameter / 2.0, 0.15),
                    is_rapid,
                    chuck_limit,
                    op_tp.operation_id,
                    b_idx,
                )
                block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        live_tool=True,
                        is_polar=True,
                        tool_radius=round(max(tool.diameter / 2.0, 0.15), 3),
                        motion=b.motion.value,
                        x=nx,
                        y=nc,
                        z=nz,
                        c=nc,
                        feed=cur_feed,
                        spindle_rpm=cur_rpm,
                        channel=b.channel,
                        block_index=b_idx,
                    )
                )
            else:
                is_lathe_arc = b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW} and (
                    b.r is not None or b.i is not None or b.k is not None
                )
                if is_lathe_arc:
                    from opencam.models.fixture_assembly import expand_arc_segment_points

                    zx_pts = expand_arc_segment_points(
                        (cur_z, cur_x, 0.0),
                        (nz, nx, 0.0),
                        is_cw=(b.motion == MotionType.ARC_CW),
                        i_off=float(b.k) if b.k is not None else None,
                        j_off=float(b.i) if b.i is not None else None,
                        radius=float(b.r) if b.r is not None else None,
                        step_mm=0.4,
                    )
                    turn_pts = [(px_r, pz_r) for (pz_r, px_r, _) in zx_pts]
                else:
                    turn_pts = [(nx, nz)]

                block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                px_t, pz_t = cur_x, cur_z
                for tx, tz in turn_pts:
                    stock.apply_turning_segment(
                        px_t,
                        pz_t,
                        tx,
                        tz,
                        max(tool.nose_radius, 0.2),
                        is_rapid,
                        is_internal,
                        chuck_limit,
                        op_tp.operation_id,
                        b_idx,
                    )
                    frames.append(
                        SimulationFrame(
                            op_id=op_tp.operation_id,
                            op_name=op_tp.operation_name,
                            tool_number=op_tp.tool_number,
                            live_tool=op_tp.live_tool,
                            is_internal=is_internal,
                            tool_radius=round(tool.diameter / 2.0, 3),
                            nose_radius=round(max(tool.nose_radius, 0.2), 3),
                            motion=b.motion.value,
                            x=round(tx, 4),
                            y=ny,
                            z=round(tz, 4),
                            c=nc,
                            feed=cur_feed,
                            spindle_rpm=cur_rpm,
                            channel=b.channel,
                            block_index=b_idx,
                        )
                    )
                    px_t, pz_t = tx, tz

            cur_x, cur_y, cur_z, cur_c = nx, ny, nz, nc

    rem_v = round(max(0.0, float(stock.removed_volume_mm3()) - removed_before), 2)
    fin_v = round(float(stock.current_volume_mm3()), 2)
    pct = round(100.0 * max(0.0, init_v - fin_v) / max(init_v, 1.0), 2)
    raw_colls = json.loads(stock.collisions_json())
    assembly = build_machine_assembly(machine, setup)
    local_part_mesh: Optional[tuple[list[float], list[int]]] = None
    if part_mesh and part_mesh[0] and part_mesh[1]:
        local_part_mesh = (_transform_part_verts_for_setup(part_mesh[0], setup, is_mill=False), part_mesh[1])
    raw_colls.extend(
        check_kinematic_bvh_collisions(
            frames,
            assembly,
            part_mesh=local_part_mesh,
            tool_holders=_resolve_op_holders(setup_tp, project, holders=holders),
        )
    )
    raw_colls.extend(check_machine_collision_tree(frames, assembly.kinematic_tree, assembly=assembly))
    raw_colls.extend(check_rotary_and_axis_limits(frames, machine))
    channels_used = {b.channel for op_tp in setup_tp.operations for b in op_tp.blocks}
    mc_gantt_payload: Optional[dict[str, Any]] = None
    if len(channels_used) >= 2 or machine.channels >= 2:
        gantt_res = simulate_dual_turret_gantt(setup_tp, machine=machine, setup=setup)
        _bind_frames_to_gantt_times(frames, gantt_res)
        mc_gantt_payload = gantt_res.model_dump()
        for hit in gantt_res.interferences:
            raw_colls.append(
                {
                    "severity": hit.severity,
                    "code": hit.code,
                    "operation_id": hit.operation_id,
                    "block_index": -1,
                    "x": hit.x,
                    "y": hit.y,
                    "z": hit.z,
                    "message": hit.message,
                }
            )
    collisions = [
        SimulationCollision(**c)
        for c in _attach_collision_frame_indices(raw_colls, frames, block_to_frame=block_to_frame, is_lathe=True)
    ]
    verts, idxs = stock.to_mesh() if include_mesh else ([], [])

    dev_map: Optional[DeviationMapSummary] = None
    if local_part_mesh is not None and local_part_mesh[0]:
        an_t_cnt, an_t_max = _verify_analytic_turning_gouges(
            setup_tp,
            frames,
            local_part_mesh,
            tolerance_mm=max(deviation_tolerance_mm, 0.08),
        )
        if is_voxel:
            dev_raw = json.loads(stock.compute_deviation_json(local_part_mesh[0], deviation_tolerance_mm))
            dev_map = DeviationMapSummary(**dev_raw)
            dev_map.gouge_count = an_t_cnt
            dev_map.max_gouge_mm = an_t_max
        elif (
            include_mesh
            and verts
            and idxs
            and HAS_RUST_SIM
            and hasattr(_rust_sim, "compute_mesh_deviation_json")
        ):
            dev_raw = json.loads(
                _rust_sim.compute_mesh_deviation_json(verts, idxs, local_part_mesh[0], deviation_tolerance_mm)
            )
            dev_map = DeviationMapSummary(**dev_raw)
            dev_map.gouge_count = an_t_cnt
            dev_map.max_gouge_mm = an_t_max
        elif an_t_cnt > 0:
            n_pv = len(local_part_mesh[0]) // 3
            dev_map = DeviationMapSummary(
                tolerance_mm=deviation_tolerance_mm,
                vertex_count=n_pv,
                in_tolerance_count=max(0, n_pv - an_t_cnt),
                in_tolerance_percent=round(100.0 * max(0, n_pv - an_t_cnt) / max(1, n_pv), 2),
                gouge_count=an_t_cnt,
                rest_count=0,
                max_gouge_mm=an_t_max,
                max_rest_mm=0.0,
            )

    carried_handle = stock.clone_stock() if hasattr(stock, "clone_stock") else None
    rad_profile = stock.radial_profile() if hasattr(stock, "radial_profile") else []
    native_rust_ok = bool(HAS_RUST_SIM and not isinstance(stock, _FallbackLatheStock))
    g_free, sim_valid, sim_gate, sim_reasons = _evaluate_sim_release_gate(
        collisions=collisions,
        dev_map=dev_map,
        engine_name=engine_name,
        removed_volume=rem_v,
        frame_count=len(frames),
        native_rust_verified=native_rust_ok,
    )

    return SimulationResult(
        setup_id=setup.id,
        engine=engine_name,
        is_mill_3axis=False,
        is_5axis=any(op.is_5axis for op in setup_tp.operations),
        is_volumetric_ipw=is_voxel,
        initial_volume_mm3=init_v,
        removed_volume_mm3=rem_v,
        final_volume_mm3=fin_v,
        removal_percent=pct,
        collision_free=len(collisions) == 0,
        gouge_free=g_free,
        valid=sim_valid,
        native_rust_verified=native_rust_ok,
        release_gate=sim_gate,
        release_gate_reasons=sim_reasons,
        collisions=collisions,
        radial_profile=rad_profile,
        frames=frames,
        mesh_vertices=verts,
        mesh_indices=idxs,
        kinematic_assembly=assembly.model_dump(),
        axis_limits=machine.axis_limits.model_dump(),
        deviation_map=dev_map,
        multichannel_gantt=mc_gantt_payload,
        carried_ipw=carried_handle,
        ipw_carried_over=carried_over,
    )


def _simulate_mill_3axis(
    setup: SetupSpec,
    setup_tp: SetupToolpath,
    project: ProjectSpec,
    machine: MachineProfile,
    include_mesh: bool = True,
    is_5axis: bool = False,
    part_mesh: Optional[tuple[list[float], list[int]]] = None,
    deviation_tolerance_mm: float = 0.08,
    holders: Optional[list[HolderSpec]] = None,
) -> SimulationResult:
    w = setup.stock.width / 2.0
    d = setup.stock.depth / 2.0
    h = setup.stock.height
    z_bot = setup.wcs.origin_z
    z_top = z_bot + h

    if HAS_RUST_SIM:
        stock: Any = _rust_sim.MillDexelStock(-w, w, -d, d, z_bot, z_top, 110, 90)
        engine_name = "Rust opencam-sim (5-Axis RTCP / Mill Z-Dexel 3D)" if is_5axis else "Rust opencam-sim (Mill Z-Dexel 3D)"
    else:
        stock = None
        engine_name = "Python Kinematic Playback"

    frames: list[SimulationFrame] = []
    block_to_frame: dict[tuple[str, int], int] = {}
    cur_x, cur_y, cur_z = 0.0, 0.0, z_top + 15.0
    cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
    cur_feed, cur_rpm = 0.0, 0.0

    for op_tp in setup_tp.operations:
        tool = project.get_tool(op_tp.tool_id)
        is_ball = tool.category.value == "ballmill"
        in_tilted = False
        tilt_origin = (0.0, 0.0, 0.0)
        tilt_u = (1.0, 0.0, 0.0)
        tilt_v = (0.0, 1.0, 0.0)
        tilt_n = (0.0, 0.0, 1.0)
        loc_x, loc_y, loc_z = 0.0, 0.0, 18.0
        for b_idx, b in enumerate(op_tp.blocks):
            if b.spindle_speed is not None:
                cur_rpm = b.spindle_speed
            if b.feed is not None:
                cur_feed = b.feed
            if b.motion == MotionType.TOOL_CHANGE:
                cur_z = z_top + 15.0
                cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
                continue
            if b.motion == MotionType.TILTED_PLANE_ON:
                in_tilted = True
                cur_a = 0.0 if b.a is None else float(b.a)
                cur_b = 0.0 if b.b is None else float(b.b)
                cur_c = 0.0 if b.c is None else float(b.c)
                tilt_origin = (
                    0.0 if b.x is None else float(b.x),
                    0.0 if b.y is None else float(b.y),
                    0.0 if b.z is None else float(b.z),
                )
                ax_raw = (
                    b.tool_axis
                    if b.tool_axis is not None
                    else forward_tool_axis(cur_a, cur_b, cur_c, machine.five_axis_kinematics)
                )
                tilt_u, tilt_v, tilt_n = tilted_plane_basis(ax_raw)
                loc_x, loc_y, loc_z = 0.0, 0.0, 18.0
                continue
            if b.motion == MotionType.TILTED_PLANE_OFF:
                in_tilted = False
                cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
                cur_z = z_top + 15.0
                continue
            if (
                b.motion == MotionType.DRILL_CYCLE and b.drill_cycle is not None
            ) or (
                b.motion == MotionType.TAP_CYCLE and b.tap_cycle is not None
            ):
                cyc_z_bot = float(b.drill_cycle.z_bottom) if b.drill_cycle is not None else float(b.tap_cycle.z_bottom)  # type: ignore[union-attr]
                cyc_r_pl = float(b.drill_cycle.r_plane) if b.drill_cycle is not None else float(b.tap_cycle.r_plane)  # type: ignore[union-attr]
                cyc_feed = (
                    float(b.drill_cycle.feed)
                    if b.drill_cycle is not None
                    else float(b.tap_cycle.pitch) * max(1.0, float(b.tap_cycle.rpm or cur_rpm or 400.0))  # type: ignore[union-attr]
                )
                if in_tilted:
                    hx = loc_x if b.x is None else float(b.x)
                    hy = loc_y if b.y is None else float(b.y)
                    p_top = (
                        tilt_origin[0] + hx * tilt_u[0] + hy * tilt_v[0] + cyc_r_pl * tilt_n[0],
                        tilt_origin[1] + hx * tilt_u[1] + hy * tilt_v[1] + cyc_r_pl * tilt_n[1],
                        tilt_origin[2] + hx * tilt_u[2] + hy * tilt_v[2] + cyc_r_pl * tilt_n[2],
                    )
                    p_bot = (
                        tilt_origin[0] + hx * tilt_u[0] + hy * tilt_v[0] + cyc_z_bot * tilt_n[0],
                        tilt_origin[1] + hx * tilt_u[1] + hy * tilt_v[1] + cyc_z_bot * tilt_n[1],
                        tilt_origin[2] + hx * tilt_u[2] + hy * tilt_v[2] + cyc_z_bot * tilt_n[2],
                    )
                    block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                    for m_lbl, pt in (("rapid", p_top), ("drill", p_bot), ("rapid", p_top)):
                        frames.append(
                            SimulationFrame(
                                op_id=op_tp.operation_id,
                                op_name=op_tp.operation_name,
                                tool_number=op_tp.tool_number,
                                live_tool=True,
                                tool_radius=round(max(tool.diameter / 2.0, 0.2), 3),
                                tip_angle_deg=tool.tip_angle_deg,
                                motion=m_lbl,
                                x=round(pt[0], 3),
                                y=round(pt[1], 3),
                                z=round(pt[2], 3),
                                a=round(cur_a, 3),
                                b=round(cur_b, 3),
                                c=round(cur_c, 3),
                                ax=round(tilt_n[0], 5),
                                ay=round(tilt_n[1], 5),
                                az=round(tilt_n[2], 5),
                                feed=cyc_feed,
                                spindle_rpm=cur_rpm,
                                block_index=b_idx,
                            )
                        )
                    loc_x, loc_y, loc_z = hx, hy, cyc_r_pl
                    cur_x, cur_y, cur_z = p_top
                else:
                    hx = cur_x if b.x is None else float(b.x)
                    hy = cur_y if b.y is None else float(b.y)
                    p_top = (hx, hy, cyc_r_pl)
                    p_bot = (hx, hy, cyc_z_bot)
                    if stock is not None:
                        stock.apply_mill_segment(
                            hx, hy, p_top[2], hx, hy, p_bot[2],
                            max(tool.diameter / 2.0, 0.2), False, False, op_tp.operation_id, b_idx,
                        )
                    block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                    for m_lbl, pt in (("rapid", p_top), ("drill", p_bot), ("rapid", p_top)):
                        frames.append(
                            SimulationFrame(
                                op_id=op_tp.operation_id,
                                op_name=op_tp.operation_name,
                                tool_number=op_tp.tool_number,
                                live_tool=True,
                                tool_radius=round(max(tool.diameter / 2.0, 0.2), 3),
                                tip_angle_deg=tool.tip_angle_deg,
                                motion=m_lbl,
                                x=round(pt[0], 3),
                                y=round(pt[1], 3),
                                z=round(pt[2], 3),
                                a=round(cur_a, 3),
                                b=round(cur_b, 3),
                                c=round(cur_c, 3),
                                ax=0.0,
                                ay=0.0,
                                az=1.0,
                                feed=cyc_feed,
                                spindle_rpm=cur_rpm,
                                block_index=b_idx,
                            )
                        )
                    cur_x, cur_y, cur_z = p_top
                continue
            if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                continue
            is_arc_blk = b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW} and (
                b.i is not None or b.j is not None or b.r is not None
            )
            arc_step_mm = max(0.35, min(2.0, 0.5 * max(0.5, tool.diameter / 2.0)))
            if in_tilted:
                nlx = loc_x if b.x is None else float(b.x)
                nly = loc_y if b.y is None else float(b.y)
                nlz = loc_z if b.z is None else float(b.z)
                if is_arc_blk:
                    from opencam.models.fixture_assembly import expand_arc_segment_points

                    loc_pts = expand_arc_segment_points(
                        (loc_x, loc_y, loc_z),
                        (nlx, nly, nlz),
                        is_cw=(b.motion == MotionType.ARC_CW),
                        i_off=float(b.i) if b.i is not None else None,
                        j_off=float(b.j) if b.j is not None else None,
                        radius=float(b.r) if b.r is not None else None,
                        step_mm=arc_step_mm,
                    )
                else:
                    loc_pts = [(nlx, nly, nlz)]
                block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                wx, wy, wz = cur_x, cur_y, cur_z
                for plx, ply, plz in loc_pts:
                    wx = tilt_origin[0] + plx * tilt_u[0] + ply * tilt_v[0] + plz * tilt_n[0]
                    wy = tilt_origin[1] + plx * tilt_u[1] + ply * tilt_v[1] + plz * tilt_n[1]
                    wz = tilt_origin[2] + plx * tilt_u[2] + ply * tilt_v[2] + plz * tilt_n[2]
                    frames.append(
                        SimulationFrame(
                            op_id=op_tp.operation_id,
                            op_name=op_tp.operation_name,
                            tool_number=op_tp.tool_number,
                            live_tool=True,
                            is_ball=is_ball,
                            tool_radius=round(tool.diameter / 2.0, 3),
                            motion=b.motion.value,
                            x=round(wx, 3),
                            y=round(wy, 3),
                            z=round(wz, 3),
                            a=round(cur_a, 3),
                            b=round(cur_b, 3),
                            c=round(cur_c, 3),
                            ax=round(tilt_n[0], 5),
                            ay=round(tilt_n[1], 5),
                            az=round(tilt_n[2], 5),
                            feed=cur_feed,
                            spindle_rpm=cur_rpm,
                            block_index=b_idx,
                        )
                    )
                loc_x, loc_y, loc_z = nlx, nly, nlz
                cur_x, cur_y, cur_z = wx, wy, wz
                continue
            nx = cur_x if b.x is None else b.x
            ny = cur_y if b.y is None else b.y
            nz = cur_z if b.z is None else b.z
            na = cur_a if b.a is None else b.a
            nb = cur_b if b.b is None else b.b
            nc = cur_c if b.c is None else b.c
            if is_arc_blk:
                from opencam.models.fixture_assembly import expand_arc_segment_points

                w_pts = expand_arc_segment_points(
                    (cur_x, cur_y, cur_z),
                    (nx, ny, nz),
                    is_cw=(b.motion == MotionType.ARC_CW),
                    i_off=float(b.i) if b.i is not None else None,
                    j_off=float(b.j) if b.j is not None else None,
                    radius=float(b.r) if b.r is not None else None,
                    step_mm=arc_step_mm,
                )
            else:
                w_pts = [(nx, ny, nz)]
            block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
            px_s, py_s, pz_s = cur_x, cur_y, cur_z
            n_wp = max(1, len(w_pts))
            for k_wp, (wx_p, wy_p, wz_p) in enumerate(w_pts, start=1):
                t_wp = k_wp / n_wp
                ia = cur_a + t_wp * (na - cur_a)
                ib = cur_b + t_wp * (nb - cur_b)
                ic = cur_c + t_wp * (nc - cur_c)
                if is_5axis:
                    nax = (
                        b.tool_axis
                        if b.tool_axis is not None
                        else forward_tool_axis(ia, ib, ic, machine.five_axis_kinematics)
                    )
                else:
                    nax = (0.0, 0.0, 1.0)
                if stock is not None:
                    stock.apply_mill_segment(
                        px_s,
                        py_s,
                        pz_s,
                        wx_p,
                        wy_p,
                        wz_p,
                        tool.diameter / 2.0,
                        is_ball,
                        b.motion == MotionType.RAPID,
                        op_tp.operation_id,
                        b_idx,
                    )
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        live_tool=True,
                        is_ball=is_ball,
                        tool_radius=round(tool.diameter / 2.0, 3),
                        motion=b.motion.value,
                        x=round(wx_p, 4),
                        y=round(wy_p, 4),
                        z=round(wz_p, 4),
                        a=round(ia, 4),
                        b=round(ib, 4),
                        c=round(ic, 4),
                        ax=round(nax[0], 5),
                        ay=round(nax[1], 5),
                        az=round(nax[2], 5),
                        feed=cur_feed,
                        spindle_rpm=cur_rpm,
                        block_index=b_idx,
                    )
                )
                px_s, py_s, pz_s = wx_p, wy_p, wz_p
            cur_x, cur_y, cur_z = nx, ny, nz
            cur_a, cur_b, cur_c = na, nb, nc

    assembly = build_machine_assembly(machine, setup)
    if stock is not None:
        init_v = round(float(stock.initial_volume_mm3()), 2)
        rem_v = round(float(stock.removed_volume_mm3()), 2)
        fin_v = round(max(0.0, init_v - rem_v), 2)
        op_holders = _resolve_op_holders(setup_tp, project, holders=holders)
        raw_colls = json.loads(stock.collisions_json())
        raw_colls.extend(
            check_kinematic_bvh_collisions(
                frames,
                assembly,
                part_mesh=part_mesh,
                tool_holders=op_holders,
            )
        )
        if is_5axis and assembly.has_trunnion:
            raw_colls.extend(
                check_trunnion_dynamic_collisions(
                    frames,
                    assembly,
                    machine,
                    tool_holders=op_holders,
                )
            )
        raw_colls.extend(check_machine_collision_tree(frames, assembly.kinematic_tree, assembly=assembly))
        raw_colls.extend(check_rotary_and_axis_limits(frames, machine))
        collisions = [
            SimulationCollision(**c)
            for c in _attach_collision_frame_indices(raw_colls, frames, block_to_frame=block_to_frame)
        ]
        verts, idxs = stock.to_mesh() if include_mesh else ([], [])
    else:
        init_v = round(setup.stock.width * setup.stock.depth * setup.stock.height, 2)
        rem_v, fin_v = 0.0, init_v
        raw_colls = check_rotary_and_axis_limits(frames, machine)
        collisions = [SimulationCollision(**c) for c in _attach_collision_frame_indices(raw_colls, frames)]
        verts, idxs = [], []

    dev_map: Optional[DeviationMapSummary] = None
    if part_mesh is not None and part_mesh[0]:
        an_gouge_cnt, an_max_gouge = _verify_analytic_mill_gouges(
            frames,
            part_mesh,
            tolerance_mm=deviation_tolerance_mm,
            flute_length_mm=max(setup.stock.height * 2.0 + 10.0, 40.0),
        )
        if (
            include_mesh
            and verts
            and idxs
            and HAS_RUST_SIM
            and hasattr(_rust_sim, "compute_mesh_deviation_json")
        ):
            dev_raw = json.loads(
                _rust_sim.compute_mesh_deviation_json(verts, idxs, part_mesh[0], deviation_tolerance_mm)
            )
            dev_map = DeviationMapSummary(**dev_raw)
            # Replace coarse Z-Dexel stair-step false positives with exact analytical cutter-sweep gouge count
            dev_map.gouge_count = an_gouge_cnt
            dev_map.max_gouge_mm = an_max_gouge
        elif an_gouge_cnt > 0:
            n_pv = len(part_mesh[0]) // 3
            dev_map = DeviationMapSummary(
                tolerance_mm=deviation_tolerance_mm,
                vertex_count=n_pv,
                in_tolerance_count=max(0, n_pv - an_gouge_cnt),
                in_tolerance_percent=round(100.0 * max(0, n_pv - an_gouge_cnt) / max(1, n_pv), 2),
                gouge_count=an_gouge_cnt,
                rest_count=0,
                max_gouge_mm=an_max_gouge,
                max_rest_mm=0.0,
            )

    pct = round(100.0 * rem_v / max(init_v, 1.0), 2)
    native_rust_ok = bool(HAS_RUST_SIM and stock is not None)
    g_free, sim_valid, sim_gate, sim_reasons = _evaluate_sim_release_gate(
        collisions=collisions,
        dev_map=dev_map,
        engine_name=engine_name,
        removed_volume=rem_v,
        frame_count=len(frames),
        native_rust_verified=native_rust_ok,
    )
    return SimulationResult(
        setup_id=setup.id,
        engine=engine_name,
        is_mill_3axis=True,
        is_5axis=is_5axis,
        is_volumetric_ipw=False,
        initial_volume_mm3=init_v,
        removed_volume_mm3=rem_v,
        final_volume_mm3=fin_v,
        removal_percent=pct,
        collision_free=len(collisions) == 0,
        gouge_free=g_free,
        valid=sim_valid,
        native_rust_verified=native_rust_ok,
        release_gate=sim_gate,
        release_gate_reasons=sim_reasons,
        collisions=collisions,
        frames=frames,
        mesh_vertices=verts,
        mesh_indices=idxs,
        kinematic_assembly=assembly.model_dump(),
        axis_limits=machine.axis_limits.model_dump(),
        deviation_map=dev_map,
    )


def _simulate_5axis_volumetric(
    setup: SetupSpec,
    setup_tp: SetupToolpath,
    project: ProjectSpec,
    machine: MachineProfile,
    include_mesh: bool = True,
    part_mesh: Optional[tuple[list[float], list[int]]] = None,
    deviation_tolerance_mm: float = 0.08,
    initial_ipw: Optional[Any] = None,
    holders: Optional[list[HolderSpec]] = None,
) -> SimulationResult:
    """True 3D Volumetric SDF/Voxel IPW simulation with 5-axis undercut support and BVH collision detection."""
    w = setup.stock.width / 2.0
    d = setup.stock.depth / 2.0
    h = setup.stock.height
    z_bot = setup.wcs.origin_z
    z_top = z_bot + h

    carried_over = False
    if initial_ipw is not None and hasattr(initial_ipw, "clone_stock"):
        ipw = initial_ipw.clone_stock()
        ipw.flip_for_setup2()
        carried_over = True
    elif setup.stock.kind == StockKind.CYLINDER:
        stock_r = max(1.0, setup.stock.diameter / 2.0)
        z_hi = z_bot + max(setup.stock.length, setup.stock.height)
        ipw = _rust_sim.VoxelIpwStock.new_cylinder(z_bot, z_hi, stock_r, 56, 56, 40)
        z_top = z_hi
    elif setup.stock.kind == StockKind.HEX_BAR:
        stock_r = max(1.0, setup.stock.diameter / 2.0)
        z_hi = z_bot + max(setup.stock.length, setup.stock.height)
        ipw = _rust_sim.VoxelIpwStock.new_hex_bar(
            z_bot, z_hi, stock_r, 56, 56, 40, setup.stock.hex_phase_deg
        )
        z_top = z_hi
    else:
        ipw = _rust_sim.VoxelIpwStock.new_box(-w, w, -d, d, z_bot, z_top, 56, 56, 40)
    assembly = build_machine_assembly(machine, setup)

    frames: list[SimulationFrame] = []
    block_to_frame: dict[tuple[str, int], int] = {}
    cur_x, cur_y, cur_z = 0.0, 0.0, z_top + 22.0
    cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
    cur_ax = (0.0, 0.0, 1.0)
    cur_feed, cur_rpm = 0.0, 0.0

    for op_tp in setup_tp.operations:
        tool = project.get_tool(op_tp.tool_id)
        is_ball = tool.category.value == "ballmill"
        in_tilted = False
        tilt_origin = (0.0, 0.0, 0.0)
        tilt_u = (1.0, 0.0, 0.0)
        tilt_v = (0.0, 1.0, 0.0)
        tilt_n = (0.0, 0.0, 1.0)
        loc_x, loc_y, loc_z = 0.0, 0.0, 18.0
        prev_tilt_world: Optional[tuple[float, float, float]] = None

        for b_idx, b in enumerate(op_tp.blocks):
            if b.spindle_speed is not None:
                cur_rpm = b.spindle_speed
            if b.feed is not None:
                cur_feed = b.feed
            if b.motion == MotionType.TOOL_CHANGE:
                cur_z = z_top + 22.0
                cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
                cur_ax = (0.0, 0.0, 1.0)
                continue
            if b.motion == MotionType.TILTED_PLANE_ON:
                in_tilted = True
                cur_a = 0.0 if b.a is None else float(b.a)
                cur_b = 0.0 if b.b is None else float(b.b)
                cur_c = 0.0 if b.c is None else float(b.c)
                tilt_origin = (
                    0.0 if b.x is None else float(b.x),
                    0.0 if b.y is None else float(b.y),
                    0.0 if b.z is None else float(b.z),
                )
                ax_raw = (
                    b.tool_axis
                    if b.tool_axis is not None
                    else forward_tool_axis(cur_a, cur_b, cur_c, machine.five_axis_kinematics)
                )
                tilt_u, tilt_v, tilt_n = tilted_plane_basis(ax_raw)
                cur_ax = tilt_n
                loc_x, loc_y, loc_z = 0.0, 0.0, 18.0
                prev_tilt_world = None
                continue
            if b.motion == MotionType.TILTED_PLANE_OFF:
                in_tilted = False
                prev_tilt_world = None
                cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
                cur_z = z_top + 22.0
                cur_ax = (0.0, 0.0, 1.0)
                continue

            if (
                b.motion == MotionType.DRILL_CYCLE and b.drill_cycle is not None
            ) or (
                b.motion == MotionType.TAP_CYCLE and b.tap_cycle is not None
            ):
                cyc5_z_bot = float(b.drill_cycle.z_bottom) if b.drill_cycle is not None else float(b.tap_cycle.z_bottom)  # type: ignore[union-attr]
                cyc5_r_pl = float(b.drill_cycle.r_plane) if b.drill_cycle is not None else float(b.tap_cycle.r_plane)  # type: ignore[union-attr]
                cyc5_feed = (
                    float(b.drill_cycle.feed)
                    if b.drill_cycle is not None
                    else float(b.tap_cycle.pitch) * max(1.0, float(b.tap_cycle.rpm or cur_rpm or 400.0))  # type: ignore[union-attr]
                )
                if in_tilted:
                    hx = loc_x if b.x is None else float(b.x)
                    hy = loc_y if b.y is None else float(b.y)
                    p_top = (
                        tilt_origin[0] + hx * tilt_u[0] + hy * tilt_v[0] + cyc5_r_pl * tilt_n[0],
                        tilt_origin[1] + hx * tilt_u[1] + hy * tilt_v[1] + cyc5_r_pl * tilt_n[1],
                        tilt_origin[2] + hx * tilt_u[2] + hy * tilt_v[2] + cyc5_r_pl * tilt_n[2],
                    )
                    p_bot = (
                        tilt_origin[0] + hx * tilt_u[0] + hy * tilt_v[0] + cyc5_z_bot * tilt_n[0],
                        tilt_origin[1] + hx * tilt_u[1] + hy * tilt_v[1] + cyc5_z_bot * tilt_n[1],
                        tilt_origin[2] + hx * tilt_u[2] + hy * tilt_v[2] + cyc5_z_bot * tilt_n[2],
                    )
                    ipw.apply_5axis_sweep(
                        p_top,
                        tilt_n,
                        p_bot,
                        tilt_n,
                        max(tool.diameter / 2.0, 0.2),
                        max(assembly.flute_length_mm, abs(cyc5_r_pl - cyc5_z_bot) + 4.0),
                        False,
                        False,
                        op_tp.operation_id,
                        b_idx,
                    )
                    block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                    for m_lbl, pt in (("rapid", p_top), ("drill", p_bot), ("rapid", p_top)):
                        frames.append(
                            SimulationFrame(
                                op_id=op_tp.operation_id,
                                op_name=op_tp.operation_name,
                                tool_number=op_tp.tool_number,
                                live_tool=True,
                                tool_radius=round(max(tool.diameter / 2.0, 0.2), 3),
                                tip_angle_deg=tool.tip_angle_deg,
                                motion=m_lbl,
                                x=round(pt[0], 3),
                                y=round(pt[1], 3),
                                z=round(pt[2], 3),
                                a=round(cur_a, 3),
                                b=round(cur_b, 3),
                                c=round(cur_c, 3),
                                ax=round(tilt_n[0], 5),
                                ay=round(tilt_n[1], 5),
                                az=round(tilt_n[2], 5),
                                feed=cyc5_feed,
                                spindle_rpm=cur_rpm,
                                block_index=b_idx,
                            )
                        )
                    loc_x, loc_y, loc_z = hx, hy, cyc5_r_pl
                    prev_tilt_world = p_top
                    cur_x, cur_y, cur_z = p_top
                    continue
                else:
                    hx = cur_x if b.x is None else float(b.x)
                    hy = cur_y if b.y is None else float(b.y)
                    p_top = (hx, hy, cyc5_r_pl)
                    p_bot = (hx, hy, cyc5_z_bot)
                    ipw.apply_5axis_sweep(
                        p_top,
                        (0.0, 0.0, 1.0),
                        p_bot,
                        (0.0, 0.0, 1.0),
                        max(tool.diameter / 2.0, 0.2),
                        max(assembly.flute_length_mm, abs(cyc5_r_pl - cyc5_z_bot) + 4.0),
                        False,
                        False,
                        op_tp.operation_id,
                        b_idx,
                    )
                    block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                    for m_lbl, pt in (("rapid", p_top), ("drill", p_bot), ("rapid", p_top)):
                        frames.append(
                            SimulationFrame(
                                op_id=op_tp.operation_id,
                                op_name=op_tp.operation_name,
                                tool_number=op_tp.tool_number,
                                live_tool=True,
                                tool_radius=round(max(tool.diameter / 2.0, 0.2), 3),
                                tip_angle_deg=tool.tip_angle_deg,
                                motion=m_lbl,
                                x=round(pt[0], 3),
                                y=round(pt[1], 3),
                                z=round(pt[2], 3),
                                a=round(cur_a, 3),
                                b=round(cur_b, 3),
                                c=round(cur_c, 3),
                                ax=0.0,
                                ay=0.0,
                                az=1.0,
                                feed=cyc5_feed,
                                spindle_rpm=cur_rpm,
                                block_index=b_idx,
                            )
                        )
                    cur_x, cur_y, cur_z = p_top
                    continue

            if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                continue
            is_arc_5x = b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW} and (
                b.i is not None or b.j is not None or b.r is not None
            )
            arc_step_5x = max(0.35, min(2.0, 0.5 * max(0.5, tool.diameter / 2.0)))

            if in_tilted:
                nlx = loc_x if b.x is None else float(b.x)
                nly = loc_y if b.y is None else float(b.y)
                nlz = loc_z if b.z is None else float(b.z)
                if is_arc_5x:
                    from opencam.models.fixture_assembly import expand_arc_segment_points

                    loc_pts_5x = expand_arc_segment_points(
                        (loc_x, loc_y, loc_z),
                        (nlx, nly, nlz),
                        is_cw=(b.motion == MotionType.ARC_CW),
                        i_off=float(b.i) if b.i is not None else None,
                        j_off=float(b.j) if b.j is not None else None,
                        radius=float(b.r) if b.r is not None else None,
                        step_mm=arc_step_5x,
                    )
                else:
                    loc_pts_5x = [(nlx, nly, nlz)]
                is_rapid = b.motion == MotionType.RAPID
                block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
                wx, wy, wz = cur_x, cur_y, cur_z
                for plx, ply, plz in loc_pts_5x:
                    wx = tilt_origin[0] + plx * tilt_u[0] + ply * tilt_v[0] + plz * tilt_n[0]
                    wy = tilt_origin[1] + plx * tilt_u[1] + ply * tilt_v[1] + plz * tilt_n[1]
                    wz = tilt_origin[2] + plx * tilt_u[2] + ply * tilt_v[2] + plz * tilt_n[2]
                    if prev_tilt_world is not None:
                        ipw.apply_5axis_sweep(
                            prev_tilt_world,
                            tilt_n,
                            (wx, wy, wz),
                            tilt_n,
                            tool.diameter / 2.0,
                            max(assembly.flute_length_mm, float(tool.flute_length or 0.0)),
                            is_ball,
                            is_rapid,
                            op_tp.operation_id,
                            b_idx,
                        )
                    frames.append(
                        SimulationFrame(
                            op_id=op_tp.operation_id,
                            op_name=op_tp.operation_name,
                            tool_number=op_tp.tool_number,
                            live_tool=True,
                            is_ball=is_ball,
                            tool_radius=round(tool.diameter / 2.0, 3),
                            motion=b.motion.value,
                            x=round(wx, 3),
                            y=round(wy, 3),
                            z=round(wz, 3),
                            a=round(cur_a, 3),
                            b=round(cur_b, 3),
                            c=round(cur_c, 3),
                            ax=round(tilt_n[0], 5),
                            ay=round(tilt_n[1], 5),
                            az=round(tilt_n[2], 5),
                            feed=cur_feed,
                            spindle_rpm=cur_rpm,
                            block_index=b_idx,
                        )
                    )
                    prev_tilt_world = (wx, wy, wz)
                loc_x, loc_y, loc_z = nlx, nly, nlz
                cur_x, cur_y, cur_z = wx, wy, wz
                continue

            nx = cur_x if b.x is None else b.x
            ny = cur_y if b.y is None else b.y
            nz = cur_z if b.z is None else b.z
            na = cur_a if b.a is None else b.a
            nb = cur_b if b.b is None else b.b
            nc = cur_c if b.c is None else b.c
            if is_arc_5x:
                from opencam.models.fixture_assembly import expand_arc_segment_points

                w_pts_5x = expand_arc_segment_points(
                    (cur_x, cur_y, cur_z),
                    (nx, ny, nz),
                    is_cw=(b.motion == MotionType.ARC_CW),
                    i_off=float(b.i) if b.i is not None else None,
                    j_off=float(b.j) if b.j is not None else None,
                    radius=float(b.r) if b.r is not None else None,
                    step_mm=arc_step_5x,
                )
            else:
                w_pts_5x = [(nx, ny, nz)]
            block_to_frame.setdefault((op_tp.operation_id, b_idx), len(frames))
            px_5, py_5, pz_5 = cur_x, cur_y, cur_z
            pax_5 = cur_ax
            n_w5 = max(1, len(w_pts_5x))
            for k_w5, (wx_5, wy_5, wz_5) in enumerate(w_pts_5x, start=1):
                t_w5 = k_w5 / n_w5
                ia_5 = cur_a + t_w5 * (na - cur_a)
                ib_5 = cur_b + t_w5 * (nb - cur_b)
                ic_5 = cur_c + t_w5 * (nc - cur_c)
                if b.tool_axis is not None:
                    nax = b.tool_axis
                else:
                    nax = forward_tool_axis(ia_5, ib_5, ic_5, machine.five_axis_kinematics)
                ipw.apply_5axis_sweep(
                    (px_5, py_5, pz_5),
                    pax_5,
                    (wx_5, wy_5, wz_5),
                    nax,
                    tool.diameter / 2.0,
                    max(assembly.flute_length_mm, float(tool.flute_length or 0.0)),
                    is_ball,
                    b.motion == MotionType.RAPID,
                    op_tp.operation_id,
                    b_idx,
                )
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        live_tool=True,
                        is_ball=is_ball,
                        tool_radius=round(tool.diameter / 2.0, 3),
                        motion=b.motion.value,
                        x=round(wx_5, 4),
                        y=round(wy_5, 4),
                        z=round(wz_5, 4),
                        a=round(ia_5, 4),
                        b=round(ib_5, 4),
                        c=round(ic_5, 4),
                        ax=round(nax[0], 5),
                        ay=round(nax[1], 5),
                        az=round(nax[2], 5),
                        feed=cur_feed,
                        spindle_rpm=cur_rpm,
                        block_index=b_idx,
                    )
                )
                px_5, py_5, pz_5 = wx_5, wy_5, wz_5
                pax_5 = nax
            cur_x, cur_y, cur_z = nx, ny, nz
            cur_a, cur_b, cur_c = na, nb, nc
            cur_ax = pax_5

    init_v = round(float(ipw.initial_volume_mm3()), 2)
    rem_v = round(float(ipw.removed_volume_mm3()), 2)
    fin_v = round(float(ipw.current_volume_mm3()), 2)
    pct = round(100.0 * max(0.0, init_v - fin_v) / max(init_v, 1.0), 2)

    op_holders = _resolve_op_holders(setup_tp, project, holders=holders)
    raw_colls = json.loads(ipw.collisions_json())
    raw_colls.extend(
        check_kinematic_bvh_collisions(
            frames,
            assembly,
            part_mesh=part_mesh,
            tool_holders=op_holders,
        )
    )
    if assembly.has_trunnion:
        raw_colls.extend(
            check_trunnion_dynamic_collisions(
                frames,
                assembly,
                machine,
                tool_holders=op_holders,
            )
        )
    raw_colls.extend(check_machine_collision_tree(frames, assembly.kinematic_tree, assembly=assembly))
    raw_colls.extend(check_rotary_and_axis_limits(frames, machine))
    collisions = [
        SimulationCollision(**c)
        for c in _attach_collision_frame_indices(raw_colls, frames, block_to_frame=block_to_frame)
    ]
    verts, idxs = ipw.to_mesh() if include_mesh else ([], [])

    dev_map: Optional[DeviationMapSummary] = None
    if part_mesh is not None and part_mesh[0]:
        dev_raw = json.loads(ipw.compute_deviation_json(part_mesh[0], deviation_tolerance_mm))
        dev_map = DeviationMapSummary(**dev_raw)
        an_g_cnt, an_max_g = _verify_analytic_mill_gouges(
            frames,
            part_mesh,
            tolerance_mm=deviation_tolerance_mm,
            flute_length_mm=max(setup.stock.height * 2.0 + 10.0, 40.0),
        )
        if an_g_cnt > 0:
            dev_map.gouge_count = max(dev_map.gouge_count, an_g_cnt)
            dev_map.max_gouge_mm = max(dev_map.max_gouge_mm, an_max_g)

    engine_5x = "Rust opencam-sim (Volumetric 3D SDF/Voxel IPW + BVH)"
    native_rust_ok = bool(HAS_RUST_SIM and ipw is not None)
    g_free, sim_valid, sim_gate, sim_reasons = _evaluate_sim_release_gate(
        collisions=collisions,
        dev_map=dev_map,
        engine_name=engine_5x,
        removed_volume=rem_v,
        frame_count=len(frames),
        native_rust_verified=native_rust_ok,
    )
    return SimulationResult(
        setup_id=setup.id,
        engine=engine_5x,
        is_mill_3axis=True,
        is_5axis=True,
        is_volumetric_ipw=True,
        initial_volume_mm3=init_v,
        removed_volume_mm3=rem_v,
        final_volume_mm3=fin_v,
        removal_percent=pct,
        collision_free=len(collisions) == 0,
        gouge_free=g_free,
        valid=sim_valid,
        native_rust_verified=native_rust_ok,
        release_gate=sim_gate,
        release_gate_reasons=sim_reasons,
        collisions=collisions,
        frames=frames,
        mesh_vertices=verts,
        mesh_indices=idxs,
        kinematic_assembly=assembly.model_dump(),
        axis_limits=machine.axis_limits.model_dump(),
        deviation_map=dev_map,
        carried_ipw=ipw.clone_stock() if hasattr(ipw, "clone_stock") else None,
        ipw_carried_over=carried_over,
    )
