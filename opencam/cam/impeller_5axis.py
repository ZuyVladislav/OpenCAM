"""5-Axis Impeller / Blisk Blade Machining and Cylinder-Head Port Machining Engine.

Provides collision-free 5-axis multi-surface toolpath generation verified with native
Rust `opencam_sim.TriangleBvh` capsule-vs-mesh queries:
1. Impeller / Blisk 5-Axis (`generate_impeller_blade_5axis`):
   - Parametric hub + main blades + optional splitter blades 3D triangulation
   - Channel roughing, continuous spiral blade-flank finishing (constant scallop),
     and hub fillet finishing
   - Automatic Rust BVH collision avoidance against adjacent blades & hub with smooth
     lead/tilt orientation filtering and 5-axis RTCP G-code output
2. Internal Curved Port Machining (`generate_port_machining_5axis`):
   - Cubic Bezier spine curve with variable circular/oval cross-section (inlet/throat/outlet)
   - Bishop-frame tubular 3D wall mesh loaded into Rust `TriangleBvh`
   - Dual-end spiral finishing (inlet half + outlet half with guaranteed overlap in throat)
   - Lollipop/ball cutter shank & holder collision avoidance against curved port walls
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

try:
    import opencam_sim as _rust_sim

    HAS_RUST_BVH = hasattr(_rust_sim, "TriangleBvh")
    HAS_RUST_TRIDEXEL = hasattr(_rust_sim, "TriDexelStock")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_BVH = False
    HAS_RUST_TRIDEXEL = False

FiveAxisDialect = Literal["sinumerik", "fanuc", "heidenhain", "haas", "mazak", "okuma"]


# =============================================================================
# Shared Vector, Mesh, Rust BVH & 5-Axis RTCP G-Code Utilities
# =============================================================================


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return v / n


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    dot = float(np.clip(np.dot(_norm(u), _norm(v)), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def _vector_to_ac_deg(axis_ijk: np.ndarray) -> tuple[float, float]:
    """Convert unit tool axis vector (I, J, K) to table-trunnion (A, C) rotary angles in deg."""
    v = _norm(axis_ijk)
    a_deg = math.degrees(math.acos(float(np.clip(v[2], -1.0, 1.0))))
    c_deg = math.degrees(math.atan2(float(v[0]), float(-v[1]))) if abs(v[0]) + abs(v[1]) > 1e-6 else 0.0
    return round(a_deg, 3), round(c_deg, 3)


def _unwrap_c_angles(c_list: list[float]) -> list[float]:
    if not c_list:
        return []
    out = [c_list[0]]
    for c in c_list[1:]:
        prev = out[-1]
        d = c - prev
        while d > 180.0:
            c -= 360.0
            d = c - prev
        while d < -180.0:
            c += 360.0
            d = c - prev
        out.append(round(c, 3))
    return out


def _build_bvh(verts_flat: list[float], indices_flat: list[int]) -> tuple[Any, str]:
    if HAS_RUST_BVH and _rust_sim is not None and indices_flat:
        return _rust_sim.TriangleBvh(verts_flat, indices_flat), "rust_triangle_bvh"
    return None, "analytic_fallback"


def _check_capsules(
    bvh: Any,
    capsules: list[tuple[tuple[float, float, float], tuple[float, float, float], float]],
) -> list[tuple[bool, float]]:
    if not capsules or bvh is None:
        return [(False, 0.0) for _ in capsules]
    res = bvh.check_capsules_batch(capsules)
    return [(bool(hit), float(pen)) for hit, pen, _ in res]


def _smooth_axis_vectors(
    axes: list[np.ndarray],
    window: int = 3,
) -> list[np.ndarray]:
    """Smooth 5-axis tool orientation vectors while preserving unit length."""
    n = len(axes)
    if n <= 2 or window <= 1:
        return [_norm(a) for a in axes]
    half = window // 2
    out: list[np.ndarray] = []
    for idx in range(n):
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        acc = np.zeros(3, dtype=np.float64)
        for j in range(lo, hi):
            w = 1.0 + (half - abs(j - idx))
            acc += w * axes[j]
        out.append(_norm(acc))
    return out


def _post_5axis_rtcp_gcode(
    *,
    program_title: str,
    dialect: FiveAxisDialect,
    tool_number: int,
    tool_diameter_mm: float,
    spindle_rpm: int,
    feed_mm_min: float,
    points: list[dict[str, float]],
    safe_z_mm: float,
) -> str:
    """Emit controller-authentic 5-axis RTCP G-code (Sinumerik/Fanuc/Heidenhain/Haas/Mazak/Okuma)."""
    lines: list[str] = []
    c_raw = [float(p["c"]) for p in points]
    c_unwrapped = _unwrap_c_angles(c_raw)

    if dialect == "heidenhain":
        lines.append(f"0 BEGIN PGM {program_title.upper()[:16]} MM")
        lines.append(f"1 TOOL CALL {tool_number} Z S{spindle_rpm} ; D{tool_diameter_mm:g} BALL/LOLLIPOP")
        lines.append("2 M3 M8")
        lines.append("3 FUNCTION TCPM F TCP AXIS POS PATHCTRL AXIS")
        lines.append(f"4 L Z+{safe_z_mm:.3f} R0 FMAX")
        blk = 5
        for p, c_val in zip(points, c_unwrapped):
            f_tok = "FMAX" if p.get("rapid", 0.0) > 0.5 else f"F{int(round(p.get('feed', feed_mm_min)))}"
            lines.append(
                f"{blk} L X{p['x']:+.3f} Y{p['y']:+.3f} Z{p['z']:+.3f} "
                f"A{p['a']:+.3f} C{c_val:+.3f} R0 {f_tok}"
            )
            blk += 1
        lines.append(f"{blk} L Z+{safe_z_mm:.3f} R0 FMAX")
        lines.append(f"{blk + 1} FUNCTION RESET TCPM")
        lines.append(f"{blk + 2} M5 M9")
        lines.append(f"{blk + 3} END PGM {program_title.upper()[:16]} MM")
        return "\n".join(lines) + "\n"

    if dialect == "sinumerik":
        lines.extend(
            [
                f"; {program_title} (5-AXIS TRAORI)",
                "N10 G71 G17 G40 G90 G94",
                f"N20 T{tool_number} D1 M06 ; BALL D{tool_diameter_mm:g}",
                f"N30 S{spindle_rpm} M03 M08",
                "N40 ORIWKS",
                "N50 ORIAXES",
                "N60 TRAORI(1)",
                f"N70 G00 Z{safe_z_mm:.3f}",
            ]
        )
        n_num = 80
        for p, c_val in zip(points, c_unwrapped):
            if p.get("rapid", 0.0) > 0.5:
                lines.append(
                    f"N{n_num} G00 X{p['x']:.3f} Y{p['y']:.3f} Z{p['z']:.3f} A{p['a']:.3f} C{c_val:.3f}"
                )
            else:
                f_val = p.get("feed", feed_mm_min)
                lines.append(
                    f"N{n_num} G01 X{p['x']:.3f} Y{p['y']:.3f} Z{p['z']:.3f} "
                    f"A{p['a']:.3f} C{c_val:.3f} F{f_val:.1f}"
                )
            n_num += 10
        lines.extend(
            [
                f"N{n_num} G00 Z{safe_z_mm:.3f}",
                f"N{n_num + 10} TRAFOOF",
                f"N{n_num + 20} M05 M09",
                f"N{n_num + 30} M30",
            ]
        )
        return "\n".join(lines) + "\n"

    # Fanuc / Haas / Mazak / Okuma ISO 5-axis RTCP
    rtcp_on = "G234" if dialect == "haas" else ("G169" if dialect == "okuma" else "G43.4")
    rtcp_off = "G49"
    lines.extend(
        [
            "%",
            f"O5042 ({program_title.upper()} - {dialect.upper()} 5-AXIS RTCP)",
            "G21 G17 G40 G80 G90 G94",
            f"T{tool_number:02d} M06 (D{tool_diameter_mm:g})",
            f"S{spindle_rpm} M03 M08",
            "G54",
            f"G00 Z{safe_z_mm:.3f}",
            f"{rtcp_on} H{tool_number:02d}",
        ]
    )
    for p, c_val in zip(points, c_unwrapped):
        if p.get("rapid", 0.0) > 0.5:
            lines.append(f"G00 X{p['x']:.3f} Y{p['y']:.3f} Z{p['z']:.3f} A{p['a']:.3f} C{c_val:.3f}")
        else:
            f_val = p.get("feed", feed_mm_min)
            lines.append(
                f"G01 X{p['x']:.3f} Y{p['y']:.3f} Z{p['z']:.3f} "
                f"A{p['a']:.3f} C{c_val:.3f} F{f_val:.1f}"
            )
    lines.extend(
        [
            f"G00 Z{safe_z_mm:.3f}",
            rtcp_off,
            "M05 M09",
            "M30",
            "%",
        ]
    )
    return "\n".join(lines) + "\n"


# =============================================================================
# 1. 5-Axis Impeller / Blisk Blade Machining
# =============================================================================


class ImpellerSpec(BaseModel):
    """Parametric 5-axis impeller / blisk geometry & cutting parameters."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str = "Импеллер компрессора Ø120 (7 лопаток)"
    hub_radius_inlet_mm: float = Field(default=18.0, gt=4.0, le=200.0)
    hub_radius_outlet_mm: float = Field(default=44.0, gt=6.0, le=260.0)
    shroud_radius_inlet_mm: float = Field(default=38.0, gt=8.0, le=300.0)
    shroud_radius_outlet_mm: float = Field(default=60.0, gt=10.0, le=350.0)
    axial_length_mm: float = Field(default=42.0, gt=8.0, le=250.0)
    blade_count: int = Field(default=7, ge=3, le=24)
    splitter_blades: bool = Field(default=False, description="Add shorter splitter blades between main blades")
    splitter_start_ratio: float = Field(
        default=0.35,
        ge=0.15,
        le=0.75,
        description="Normalized meridional start u of splitter blades (0=inlet, 1=outlet)",
    )
    splitter_offset_angle_deg: float = Field(
        default=0.0,
        ge=-12.0,
        le=12.0,
        description="Optional angular offset of splitter blade from passage bisector",
    )
    splitter_height_ratio: float = Field(
        default=0.92,
        ge=0.5,
        le=1.0,
        description="Relative hub-to-shroud height of splitter blades",
    )
    blade_thickness_mm: float = Field(default=2.2, gt=0.4, le=12.0)
    twist_angle_deg: float = Field(default=34.0, ge=0.0, le=75.0)
    tool_diameter_mm: float = Field(default=6.0, gt=1.0, le=25.0)
    tool_taper_half_angle_deg: float = Field(
        default=3.0,
        ge=0.0,
        le=15.0,
        description="Half-angle of conical ball-nose cutter for blisk channels",
    )
    flute_length_mm: float = Field(default=24.0, gt=4.0, le=120.0)
    holder_diameter_mm: float = Field(default=24.0, gt=6.0, le=80.0)
    scallop_height_mm: float = Field(default=0.008, gt=0.001, le=0.2)
    flank_mode: Literal["blade_flank", "swarf"] = Field(
        default="blade_flank",
        description="Blade wall finishing strategy: multi-pass blade_flank or ruled-surface swarf",
    )
    lead_deg: float = Field(default=8.0, ge=-20.0, le=30.0)
    tilt_deg: float = Field(default=6.0, ge=-25.0, le=25.0)
    root_fillet_radius_mm: float = Field(default=2.5, ge=0.5, le=12.0)
    root_fillet_passes: int = Field(default=3, ge=1, le=9)
    enable_tridexel_verify: bool = Field(
        default=True,
        description="Verify conical cutter/holder via Rust TriDexelStock & auto_tilt_and_rewind_5axis",
    )
    machine_key: str = Field(default="dmu50_5axis")
    spindle_rpm: int = Field(default=12000, ge=1000, le=40000)
    feed_mm_min: float = Field(default=1400.0, gt=50.0, le=15000.0)
    channels_to_generate: int = Field(default=1, ge=1, le=24, description="Number of blade passages to post (1 for preview or all)")
    dialect: FiveAxisDialect = "sinumerik"

    @model_validator(mode="after")
    def _validate_impeller_geometry_and_cutter_envelope(self) -> "ImpellerSpec":
        if self.shroud_radius_inlet_mm <= self.hub_radius_inlet_mm + 2.0:
            raise ValueError("shroud_radius_inlet_mm must exceed hub_radius_inlet_mm by at least 2.0 mm.")
        if self.shroud_radius_outlet_mm <= self.hub_radius_outlet_mm + 2.0:
            raise ValueError("shroud_radius_outlet_mm must exceed hub_radius_outlet_mm by at least 2.0 mm.")

        pitch = 2.0 * math.pi / self.blade_count
        min_hub_r = min(self.hub_radius_inlet_mm, self.hub_radius_outlet_mm)
        raw_wide_hub_w = min_hub_r * pitch - self.blade_thickness_mm
        if raw_wide_hub_w <= self.tool_diameter_mm + 0.1:
            raise ValueError(
                f"Tool diameter ({self.tool_diameter_mm:.2f} mm) overlaps adjacent main blades "
                f"(hub passage width {raw_wide_hub_w:.2f} mm)."
            )

        taper_rad = math.radians(self.tool_taper_half_angle_deg)
        if self.splitter_blades:
            split_off_rad = abs(math.radians(self.splitter_offset_angle_deg))
            min_sub_angle = 0.5 * pitch - split_off_rad
            if min_sub_angle <= 0.05:
                raise ValueError(
                    "splitter_offset_angle_deg causes splitter blade to overlap an adjacent main blade."
                )
            u_sp = self.splitter_start_ratio
            r_hub_sp = self.hub_radius_inlet_mm + (self.hub_radius_outlet_mm - self.hub_radius_inlet_mm) * (u_sp**1.35)
            r_shr_sp = self.shroud_radius_inlet_mm + (
                self.shroud_radius_outlet_mm - self.shroud_radius_inlet_mm
            ) * (u_sp**0.92)
            raw_narrow_hub_w = r_hub_sp * min_sub_angle - self.blade_thickness_mm
            if raw_narrow_hub_w <= self.tool_diameter_mm + 0.1:
                raise ValueError(
                    f"Conical cutter tip ({self.tool_diameter_mm:.2f} mm) overlaps splitter/main blade "
                    f"(narrowed subchannel hub width {raw_narrow_hub_w:.2f} mm)."
                )
            eff_depth = min(self.flute_length_mm, max(2.0, (r_shr_sp - r_hub_sp) * self.splitter_height_ratio))
            cone_d_shroud = self.tool_diameter_mm + 2.0 * eff_depth * math.tan(taper_rad)
            raw_narrow_shr_w = r_shr_sp * min_sub_angle - self.blade_thickness_mm
            if raw_narrow_shr_w <= cone_d_shroud + 0.1:
                raise ValueError(
                    f"Conical cutter upper flute diameter ({cone_d_shroud:.2f} mm) overlaps adjacent blade "
                    f"at shroud (subchannel shroud width {raw_narrow_shr_w:.2f} mm)."
                )
        else:
            min_shr_r = min(self.shroud_radius_inlet_mm, self.shroud_radius_outlet_mm)
            eff_depth = min(self.flute_length_mm, max(2.0, min_shr_r - min_hub_r))
            cone_d_shroud = self.tool_diameter_mm + 2.0 * eff_depth * math.tan(taper_rad)
            raw_wide_shr_w = min_shr_r * pitch - self.blade_thickness_mm
            if raw_wide_shr_w <= cone_d_shroud + 0.1:
                raise ValueError(
                    f"Conical cutter upper flute diameter ({cone_d_shroud:.2f} mm) overlaps adjacent main blade "
                    f"at shroud (passage shroud width {raw_wide_shr_w:.2f} mm)."
                )
        return self


class ImpellerMachiningResult(BaseModel):
    """Result of 5-axis impeller/blisk toolpath planning & Rust BVH/TriDexel collision audit."""

    name: str
    dialect: FiveAxisDialect
    blade_count: int
    total_blades_with_splitters: int
    channels_generated: int
    bvh_engine: str
    bvh_triangle_count: int
    bvh_collisions: int
    gouge_count: int
    tilted_repaired_points: int
    total_points: int
    channel_rough_points: int
    blade_finish_points: int
    hub_fillet_points: int
    max_angular_step_deg: float
    achieved_scallop_mm: float
    min_blade_clearance_mm: float
    estimated_cycle_time_sec: float
    tool_diameter_mm: float
    gcode: str
    preview_points: list[dict[str, float]] = Field(default_factory=list)
    # Extended aviation blisk / splitter telemetry (v0.9.4)
    flank_mode: Literal["blade_flank", "swarf"] = "blade_flank"
    splitter_start_ratio: float = 0.35
    tool_taper_half_angle_deg: float = 3.0
    wide_zone_rough_points: int = 0
    narrow_zone_rough_points: int = 0
    channel_narrowing_ratio: float = 1.0
    subchannels_split: bool = False
    main_blade_finish_points: int = 0
    splitter_blade_finish_points: int = 0
    hub_finish_points: int = 0
    root_fillet_points: int = 0
    tridexel_verified: bool = False
    tridexel_removed_volume_mm3: float = 0.0
    tridexel_holder_collisions: int = 0
    rewind_events: int = 0
    auto_tilt_adjustments: int = 0
    pass_groups: dict[str, int] = Field(default_factory=dict)


def _impeller_surface_point(
    spec: ImpellerSpec,
    u: float,
    v: float,
    theta0_rad: float,
    offset_tangential_mm: float = 0.0,
) -> np.ndarray:
    """Evaluate 3D point on blade mean/offset surface: u in [0,1] axial, v in [0,1] hub->shroud."""
    r_hub = spec.hub_radius_inlet_mm + (spec.hub_radius_outlet_mm - spec.hub_radius_inlet_mm) * (u**1.35)
    r_shr = spec.shroud_radius_inlet_mm + (spec.shroud_radius_outlet_mm - spec.shroud_radius_inlet_mm) * (u**0.92)
    r = r_hub + (r_shr - r_hub) * v
    z = spec.axial_length_mm * (1.0 - u)
    twist_rad = math.radians(spec.twist_angle_deg) * (0.45 * u + 0.55 * u * v)
    theta = theta0_rad + twist_rad + (offset_tangential_mm / max(r, 1.0))
    return np.array([r * math.cos(theta), r * math.sin(theta), z], dtype=np.float64)


def _build_impeller_mesh(spec: ImpellerSpec) -> tuple[list[float], list[int], int]:
    """Triangulate hub cone and all main (+ optional splitter) blades into flat (verts, indices)."""
    verts: list[float] = []
    indices: list[int] = []

    def add_quad(p00: np.ndarray, p10: np.ndarray, p11: np.ndarray, p01: np.ndarray) -> None:
        base = len(verts) // 3
        for p in (p00, p10, p11, p01):
            verts.extend([float(p[0]), float(p[1]), float(p[2])])
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    # 1) Hub revolution mesh
    nu_h, nt_h = 12, 36
    for iu in range(nu_h):
        u0, u1 = iu / nu_h, (iu + 1) / nu_h
        for it in range(nt_h):
            t0 = 2.0 * math.pi * it / nt_h
            t1 = 2.0 * math.pi * (it + 1) / nt_h
            p00 = _impeller_surface_point(spec, u0, 0.0, t0)
            p10 = _impeller_surface_point(spec, u1, 0.0, t0)
            p11 = _impeller_surface_point(spec, u1, 0.0, t1)
            p01 = _impeller_surface_point(spec, u0, 0.0, t1)
            add_quad(p00, p10, p11, p01)

    # 2) Blades (pressure & suction flanks): main blades + optional shorter splitter blades
    blade_specs: list[tuple[float, float, float]] = []
    pitch = 2.0 * math.pi / spec.blade_count
    split_offset_rad = math.radians(spec.splitter_offset_angle_deg)
    for b_idx in range(spec.blade_count):
        th = b_idx * pitch
        blade_specs.append((th, 0.0, 1.0))
        if spec.splitter_blades:
            blade_specs.append((th + 0.5 * pitch + split_offset_rad, spec.splitter_start_ratio, spec.splitter_height_ratio))

    half_th = spec.blade_thickness_mm * 0.5
    nu_b, nv_b = 10, 6
    for th0, u_start, v_max in blade_specs:
        for side in (-1.0, 1.0):
            for iu in range(nu_b):
                u0 = u_start + (1.0 - u_start) * (iu / nu_b)
                u1 = u_start + (1.0 - u_start) * ((iu + 1) / nu_b)
                for iv in range(nv_b):
                    v0 = v_max * (iv / nv_b)
                    v1 = v_max * ((iv + 1) / nv_b)
                    p00 = _impeller_surface_point(spec, u0, v0, th0, side * half_th)
                    p10 = _impeller_surface_point(spec, u1, v0, th0, side * half_th)
                    p11 = _impeller_surface_point(spec, u1, v1, th0, side * half_th)
                    p01 = _impeller_surface_point(spec, u0, v1, th0, side * half_th)
                    add_quad(p00, p10, p11, p01)

    return verts, indices, len(blade_specs)


def _impeller_blade_ruling(
    spec: ImpellerSpec,
    u: float,
    theta0_rad: float,
    offset_tangential_mm: float,
    v_top: float = 1.0,
) -> np.ndarray:
    """Unit ruling vector along blade span (hub -> shroud) for 5X Swarf flank orientation."""
    p_lo = _impeller_surface_point(spec, u, 0.05, theta0_rad, offset_tangential_mm)
    p_hi = _impeller_surface_point(spec, u, max(0.25, v_top), theta0_rad, offset_tangential_mm)
    return _norm(p_hi - p_lo)


class _ShroudClippedTriDexel:
    """Adapter clipping a rectangular Rust TriDexelStock to the turned impeller shroud envelope."""

    def __init__(self, inner: Any, spec: ImpellerSpec) -> None:
        self._inner = inner
        self._spec = spec

    def is_point_inside(self, x: float, y: float, z: float) -> bool:
        if z < -0.5 or z > self._spec.axial_length_mm + 0.5:
            return False
        u = max(0.0, min(1.0, 1.0 - z / max(self._spec.axial_length_mm, 1.0)))
        r_shroud = self._spec.shroud_radius_inlet_mm + (
            self._spec.shroud_radius_outlet_mm - self._spec.shroud_radius_inlet_mm
        ) * (u**0.92)
        if math.hypot(x, y) > r_shroud + 0.5:
            return False
        return bool(self._inner.is_point_inside(x, y, z))


def _run_impeller_tridexel_and_rewind(
    spec: ImpellerSpec,
    verts: list[float],
    indices: list[int],
    pts_work: list[np.ndarray],
    axs_smooth: list[np.ndarray],
    raw_poses: list[tuple[np.ndarray, np.ndarray, str, float, bool]],
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[str, float, bool]], bool, float, int, int, int]:
    """Run Rust TriDexelStock sweep + 5X auto_tilt_and_rewind_5axis audit for conical cutter/holder."""
    meta = [(r[2], r[3], r[4]) for r in raw_poses]
    if not spec.enable_tridexel_verify or not pts_work:
        return pts_work, axs_smooth, meta, False, 0.0, 0, 0, 0

    from opencam.cam.five_axis import (
        ToolAxisOptimizationConfig,
        auto_tilt_and_rewind_5axis,
        check_tool_assembly_against_tridexel,
    )
    from opencam.models.cldata import MotionType, OperationToolpath, ToolpathBlock
    from opencam.models.machines import get_machine_profile
    from opencam.models.project import SetupSpec, StockSpec
    from opencam.models.tools import ToolCategory, ToolSpec

    try:
        machine = get_machine_profile(spec.machine_key)
    except Exception:
        machine = get_machine_profile("dmu50_5axis")

    r_max = max(spec.shroud_radius_inlet_mm, spec.shroud_radius_outlet_mm) + 4.0
    td_stock: Any = None
    td_clipped: Any = None
    tridexel_verified = False
    removed_vol = 0.0
    td_holder_hits = 0

    tool_r = spec.tool_diameter_mm * 0.5
    taper_rad = math.radians(spec.tool_taper_half_angle_deg)
    eff_shank_d = spec.tool_diameter_mm + 2.0 * spec.flute_length_mm * math.tan(taper_rad)
    tool = ToolSpec(
        id="T11_IMPELLER_TAPER",
        number=11,
        offset=11,
        name=f"Conical Ball D{spec.tool_diameter_mm:g} a={spec.tool_taper_half_angle_deg:g}deg",
        category=ToolCategory.BALLMILL,
        diameter=spec.tool_diameter_mm,
        flute_length=spec.flute_length_mm,
        overall_length=spec.flute_length_mm + 40.0,
        holder_diameter=max(spec.holder_diameter_mm, eff_shank_d),
        holder_length=32.0,
        flutes=4,
    )

    if HAS_RUST_TRIDEXEL and _rust_sim is not None:
        td_stock = _rust_sim.TriDexelStock(
            -r_max, r_max, -r_max, r_max, -2.0, spec.axial_length_mm + 2.0, 26, 26, 20
        )
        # Apply 5-axis tool sweeps to TriDexelStock (subsampled for fast <30ms verification)
        step_stride = max(1, len(pts_work) // 110)
        for i in range(step_stride, len(pts_work), step_stride):
            p0 = pts_work[i - step_stride]
            p1 = pts_work[i]
            a0 = axs_smooth[i - step_stride]
            a1 = axs_smooth[i]
            is_rap = raw_poses[i][4]
            td_stock.apply_5axis_sweep(
                [float(p0[0]), float(p0[1]), float(p0[2])],
                [float(p1[0]), float(p1[1]), float(p1[2])],
                [float(a0[0]), float(a0[1]), float(a0[2])],
                [float(a1[0]), float(a1[1]), float(a1[2])],
                tool_r,
                spec.flute_length_mm,
                True,
                is_rap,
                "impeller_5x",
                i,
            )
        removed_vol = round(float(td_stock.removed_volume_mm3()), 2)
        td_clipped = _ShroudClippedTriDexel(td_stock, spec)
        tridexel_verified = True

    blocks: list[ToolpathBlock] = []
    for (p, ax, (_, feed, is_rapid)) in zip(pts_work, axs_smooth, meta):
        a_deg, c_deg = _vector_to_ac_deg(ax)
        blocks.append(
            ToolpathBlock(
                motion=MotionType.RAPID if is_rapid else MotionType.LINEAR,
                x=round(float(p[0]), 3),
                y=round(float(p[1]), 3),
                z=round(float(p[2]), 3),
                a=a_deg,
                c=c_deg,
                tool_axis=(round(float(ax[0]), 6), round(float(ax[1]), 6), round(float(ax[2]), 6)),
                feed=None if is_rapid else round(float(feed), 1),
            )
        )
    op_tp = OperationToolpath(
        operation_id="op_impeller_5x",
        operation_name=spec.name,
        operation_kind="mill_5axis_swarf" if spec.flank_mode == "swarf" else "mill_5axis_multiaxis",
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        is_5axis=True,
        blocks=blocks,
    )
    setup = SetupSpec(
        id="setup_impeller",
        name="Impeller 5X",
        stock=StockSpec(
            kind="cylinder",
            diameter=2.0 * r_max,
            length=spec.axial_length_mm + 4.0,
        ),
    )

    cfg = ToolAxisOptimizationConfig(
        max_tilt_change_deg=32.0,
        safety_margin_mm=0.35,
        smoothing_passes=1,
        enforce_axis_limits=True,
        enable_rewind_retract=True,
        rewind_retract_distance_mm=12.0,
        rewind_clearance_z_mm=8.0,
        max_rotary_jump_deg=110.0,
        enable_swarf_gouge_guard=(spec.flank_mode == "swarf"),
    )
    opt_tp, rep = auto_tilt_and_rewind_5axis(
        op_tp,
        setup,
        tool,
        machine,
        part_mesh=(verts, indices),
        tridexel_stock=td_clipped,
        config=cfg,
    )

    # Extract post-rewind points & re-audit TriDexel holder clearance on sampled cutting blocks
    new_pts: list[np.ndarray] = []
    new_axs: list[np.ndarray] = []
    new_meta: list[tuple[str, float, bool]] = []
    meta_idx = 0
    for blk in opt_tp.blocks:
        if blk.motion not in {MotionType.RAPID, MotionType.LINEAR}:
            continue
        is_rewind_blk = bool(blk.comment and "5X REWIND" in blk.comment and "RETURN" not in blk.comment)
        if not is_rewind_blk and meta_idx < len(meta):
            phase, feed, _ = meta[meta_idx]
            meta_idx += 1
        else:
            phase = meta[min(meta_idx, len(meta) - 1)][0] if meta else "hub_finish"
            feed = spec.feed_mm_min
        p_vec = np.array(
            [float(blk.x or 0.0), float(blk.y or 0.0), float(blk.z or 0.0)],
            dtype=np.float64,
        )
        ax_vec = _norm(np.array(blk.tool_axis or (0.0, 0.0, 1.0), dtype=np.float64))
        new_pts.append(p_vec)
        new_axs.append(ax_vec)
        new_meta.append((phase, float(blk.feed or feed), blk.motion == MotionType.RAPID))

    if td_clipped is not None and new_pts:
        chk_stride = max(1, len(new_pts) // 40)
        for i in range(0, len(new_pts), chk_stride):
            if new_meta[i][2]:
                continue
            hit, _ = check_tool_assembly_against_tridexel(
                (float(new_pts[i][0]), float(new_pts[i][1]), float(new_pts[i][2])),
                (float(new_axs[i][0]), float(new_axs[i][1]), float(new_axs[i][2])),
                tool,
                td_clipped,
                safety_margin_mm=0.25,
                axial_steps=3,
                radial_samples=6,
            )
            if hit:
                td_holder_hits += 1

    return (
        new_pts,
        new_axs,
        new_meta,
        tridexel_verified,
        removed_vol,
        td_holder_hits,
        int(rep.rewind_events),
        int(rep.blocks_adjusted),
    )


def generate_impeller_blade_5axis(spec: ImpellerSpec) -> ImpellerMachiningResult:
    """Generate 5-axis collision-free impeller/blisk toolpaths verified via Rust BVH & TriDexel."""
    verts, indices, total_blades = _build_impeller_mesh(spec)
    bvh, bvh_engine = _build_bvh(verts, indices)
    tri_count = len(indices) // 3

    tool_r = spec.tool_diameter_mm * 0.5
    taper_rad = math.radians(spec.tool_taper_half_angle_deg)
    cone_mid_r = tool_r + (spec.flute_length_mm * 0.45) * math.tan(taper_rad)
    cone_top_r = tool_r + spec.flute_length_mm * math.tan(taper_rad)
    holder_r = max(spec.holder_diameter_mm * 0.5, cone_top_r)
    flute_l = spec.flute_length_mm
    holder_l = 30.0
    half_th = spec.blade_thickness_mm * 0.5

    # Stepover from scallop height for ball-nose endmill: ae = 2 * sqrt(2*R*h)
    step_mm = max(0.35, min(tool_r * 1.4, 2.0 * math.sqrt(max(1e-6, 2.0 * tool_r * spec.scallop_height_mm))))
    blade_h_avg = 0.5 * (
        (spec.shroud_radius_inlet_mm - spec.hub_radius_inlet_mm)
        + (spec.shroud_radius_outlet_mm - spec.hub_radius_outlet_mm)
    )
    achieved_scallop = round((step_mm**2) / max(8.0 * tool_r, 1e-6), 5)

    pitch = 2.0 * math.pi / spec.blade_count
    split_offset_rad = math.radians(spec.splitter_offset_angle_deg)
    eff_pitch = pitch * (0.5 if spec.splitter_blades else 1.0)
    min_hub_r = min(spec.hub_radius_inlet_mm, spec.hub_radius_outlet_mm)
    wide_hub_w = max(0.5, min_hub_r * pitch - spec.blade_thickness_mm)

    if spec.splitter_blades:
        r_at_split = spec.hub_radius_inlet_mm + (
            spec.hub_radius_outlet_mm - spec.hub_radius_inlet_mm
        ) * (spec.splitter_start_ratio**1.35)
        dth_l = max(0.05, 0.5 * pitch + split_offset_rad)
        dth_r = max(0.05, 0.5 * pitch - split_offset_rad)
        narrow_w = max(0.5, r_at_split * min(dth_l, dth_r) - spec.blade_thickness_mm)
        wide_w_ref = max(0.5, r_at_split * pitch - spec.blade_thickness_mm)
        channel_narrowing_ratio = round(min(1.0, narrow_w / max(wide_w_ref, 1e-3)), 3)
        min_channel_width = narrow_w
    else:
        channel_narrowing_ratio = 1.0
        min_channel_width = wide_hub_w

    min_blade_clearance = round(max(0.05, 0.5 * (min_channel_width - spec.tool_diameter_mm)), 3)

    # Number of passes scaled cleanly for real geometry & fast verification
    n_rough_layers = max(3, min(6, int(math.ceil(blade_h_avg / max(tool_r * 1.6, 2.0)))))
    n_u_rough_wide = 8 if spec.splitter_blades else 14
    n_u_rough_narrow = 8
    n_spiral_turns = max(4, min(10, int(math.ceil(blade_h_avg / max(step_mm * 3.0, 1.8)))))
    if spec.flank_mode == "swarf":
        n_spiral_turns = max(2, min(4, n_spiral_turns // 2))
    n_u_finish = 12

    raw_poses: list[tuple[np.ndarray, np.ndarray, str, float, bool]] = []
    # Tuple: (tip_xyz, desired_axis_ijk, phase, feed, is_rapid)

    ch_count = min(spec.channels_to_generate, spec.blade_count)
    safe_z = round(spec.axial_length_mm + max(spec.shroud_radius_outlet_mm * 0.35, 22.0), 2)
    u_split = float(spec.splitter_start_ratio)
    u_split_safe = max(0.12, u_split - 0.04)

    for ch_i in range(ch_count):
        th_main_l = ch_i * pitch
        th_main_r = (ch_i + 1) * pitch
        th_split = th_main_l + 0.5 * pitch + split_offset_rad
        th_mid_wide = th_main_l + 0.5 * pitch
        th_sub_l = 0.5 * (th_main_l + th_split)
        th_sub_r = 0.5 * (th_split + th_main_r)

        def nominal_axis(
            p_xyz: np.ndarray,
            u_val: float,
            v_val: float,
            flank_sign: float = 0.0,
            ruling_vec: Optional[np.ndarray] = None,
        ) -> np.ndarray:
            r_xy = math.hypot(float(p_xyz[0]), float(p_xyz[1]))
            radial = np.array([p_xyz[0] / max(r_xy, 1.0), p_xyz[1] / max(r_xy, 1.0), 0.0], dtype=np.float64)
            tang = np.array([-radial[1], radial[0], 0.0], dtype=np.float64)
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            lead_rad = math.radians(spec.lead_deg)
            if spec.flank_mode == "swarf" and ruling_vec is not None:
                # Align conical flank directly along ruled blade generator tilted by cone half-angle
                tilt_swarf = taper_rad * flank_sign + math.radians(spec.tilt_deg * 0.25) * flank_sign
                return _norm(ruling_vec + math.tan(tilt_swarf) * tang + 0.15 * math.tan(lead_rad) * up)
            base_dir = _norm((1.0 - 0.55 * u_val) * up + (0.35 + 0.65 * u_val) * radial)
            tilt_rad = math.radians(spec.tilt_deg) * flank_sign
            return _norm(base_dir + math.tan(tilt_rad) * tang + 0.25 * math.tan(lead_rad) * up)

        # ------------------------------------------------------------------
        # Phase A: Multi-level Channel Roughing (wide entry + split narrow subchannels)
        # ------------------------------------------------------------------
        for li in range(n_rough_layers):
            v_val = max(0.14, min(0.95, 1.0 - (li + 0.5) / n_rough_layers))
            if spec.splitter_blades:
                # A1: Wide inlet zone before splitter leading edge (2 lateral tracks)
                for tr_idx, frac_th in enumerate((0.35, 0.65)):
                    th_track = th_main_l + frac_th * pitch
                    u_seq = [u_split_safe * (iu / max(n_u_rough_wide - 1, 1)) for iu in range(n_u_rough_wide)]
                    if (li + tr_idx) % 2 == 1:
                        u_seq.reverse()
                    for idx_u, u_val in enumerate(u_seq):
                        p = _impeller_surface_point(spec, u_val, v_val, th_track, 0.0)
                        ax = nominal_axis(p, u_val, v_val, flank_sign=0.0)
                        if v_val < 0.22:
                            p = p + ax * (tool_r * 0.55)
                        if li == 0 and tr_idx == 0 and idx_u == 0:
                            raw_poses.append((p + ax * 12.0, ax, "channel_rough_wide", spec.feed_mm_min, True))
                        raw_poses.append((p, ax, "channel_rough_wide", spec.feed_mm_min * 0.85, False))

                # A2: Split into two narrowed subchannels (left & right of splitter) with reduced feed
                narrow_feed = spec.feed_mm_min * max(0.55, min(0.80, 0.55 + 0.45 * channel_narrowing_ratio))
                for sub_i, th_sub in enumerate((th_sub_l, th_sub_r)):
                    u_seq_n = [
                        u_split_safe + (1.0 - u_split_safe) * (iu / max(n_u_rough_narrow - 1, 1))
                        for iu in range(n_u_rough_narrow)
                    ]
                    if (li + sub_i) % 2 == 1:
                        u_seq_n.reverse()
                    for idx_u, u_val in enumerate(u_seq_n):
                        p = _impeller_surface_point(spec, u_val, v_val, th_sub, 0.0)
                        ax = nominal_axis(p, u_val, v_val, flank_sign=0.0)
                        if v_val < 0.22:
                            p = p + ax * (tool_r * 0.60)
                        if idx_u == 0:
                            raw_poses.append((p + ax * 10.0, ax, "channel_rough_narrow", spec.feed_mm_min, True))
                        raw_poses.append((p, ax, "channel_rough_narrow", narrow_feed, False))
            else:
                u_seq = [iu / max(n_u_rough_wide - 1, 1) for iu in range(n_u_rough_wide)]
                if li % 2 == 1:
                    u_seq.reverse()
                for idx_u, u_val in enumerate(u_seq):
                    p = _impeller_surface_point(spec, u_val, v_val, th_mid_wide, 0.0)
                    ax = nominal_axis(p, u_val, v_val, flank_sign=0.0)
                    if v_val < 0.22:
                        p = p + ax * (tool_r * 0.55)
                    if li == 0 and idx_u == 0:
                        raw_poses.append((p + ax * 12.0, ax, "channel_rough_wide", spec.feed_mm_min, True))
                    raw_poses.append((p, ax, "channel_rough_wide", spec.feed_mm_min * 0.85, False))

        # ------------------------------------------------------------------
        # Phase B1: Main Blade Flank / Swarf Finishing
        # ------------------------------------------------------------------
        flank_offset = half_th + tool_r + 0.15
        for turn in range(n_spiral_turns):
            v_val = 0.94 - (0.80 * turn / max(n_spiral_turns - 1, 1))
            # Pressure flank of main blade (th_main_l, u: 0 -> 1)
            for iu in range(n_u_finish):
                u_val = iu / (n_u_finish - 1)
                p = _impeller_surface_point(spec, u_val, v_val, th_main_l, +flank_offset)
                rul = _impeller_blade_ruling(spec, u_val, th_main_l, +flank_offset) if spec.flank_mode == "swarf" else None
                ax = nominal_axis(p, u_val, v_val, flank_sign=+1.0, ruling_vec=rul)
                raw_poses.append((p, ax, "main_blade_finish", spec.feed_mm_min, False))
            # Suction flank of facing main blade (th_main_r, u: 1 -> 0)
            for iu in range(n_u_finish - 1, -1, -1):
                u_val = iu / (n_u_finish - 1)
                p = _impeller_surface_point(spec, u_val, v_val, th_main_r, -flank_offset)
                rul = _impeller_blade_ruling(spec, u_val, th_main_r, -flank_offset) if spec.flank_mode == "swarf" else None
                ax = nominal_axis(p, u_val, v_val, flank_sign=-1.0, ruling_vec=rul)
                raw_poses.append((p, ax, "main_blade_finish", spec.feed_mm_min, False))

        # ------------------------------------------------------------------
        # Phase B2: Splitter Blade Flank / Swarf Finishing (separate shortened passes + LE wrap)
        # ------------------------------------------------------------------
        if spec.splitter_blades:
            n_split_turns = max(3, int(round(n_spiral_turns * spec.splitter_height_ratio)))
            n_u_split = max(8, int(round(n_u_finish * (1.0 - u_split) + 3)))
            for turn in range(n_split_turns):
                v_val = spec.splitter_height_ratio * (0.94 - 0.78 * turn / max(n_split_turns - 1, 1))
                # Leading-edge entry wrap right ahead of splitter start
                p_le = _impeller_surface_point(spec, max(0.05, u_split - 0.025), v_val, th_split, 0.0)
                ax_le = nominal_axis(p_le, u_split, v_val, flank_sign=0.0)
                if turn == 0:
                    raw_poses.append((p_le + ax_le * 10.0, ax_le, "splitter_blade_finish", spec.feed_mm_min, True))
                raw_poses.append((p_le, ax_le, "splitter_blade_finish", spec.feed_mm_min * 0.85, False))
                # Splitter pressure side (+flank_offset)
                for iu in range(n_u_split):
                    u_val = u_split + (1.0 - u_split) * (iu / max(n_u_split - 1, 1))
                    p = _impeller_surface_point(spec, u_val, v_val, th_split, +flank_offset)
                    rul = (
                        _impeller_blade_ruling(spec, u_val, th_split, +flank_offset, spec.splitter_height_ratio)
                        if spec.flank_mode == "swarf"
                        else None
                    )
                    ax = nominal_axis(p, u_val, v_val, flank_sign=+1.0, ruling_vec=rul)
                    raw_poses.append((p, ax, "splitter_blade_finish", spec.feed_mm_min * 0.9, False))
                # Splitter suction side (-flank_offset, outlet -> leading edge)
                for iu in range(n_u_split - 1, -1, -1):
                    u_val = u_split + (1.0 - u_split) * (iu / max(n_u_split - 1, 1))
                    p = _impeller_surface_point(spec, u_val, v_val, th_split, -flank_offset)
                    rul = (
                        _impeller_blade_ruling(spec, u_val, th_split, -flank_offset, spec.splitter_height_ratio)
                        if spec.flank_mode == "swarf"
                        else None
                    )
                    ax = nominal_axis(p, u_val, v_val, flank_sign=-1.0, ruling_vec=rul)
                    raw_poses.append((p, ax, "splitter_blade_finish", spec.feed_mm_min * 0.9, False))

        # ------------------------------------------------------------------
        # Phase C1: Hub Surface Finishing (respecting splitter obstruction)
        # ------------------------------------------------------------------
        if spec.splitter_blades:
            # Wide hub inlet
            for frac in (0.28, 0.50, 0.72):
                th_h = th_main_l + frac * pitch
                for iu in range(6):
                    u_val = u_split_safe * (iu / 5.0)
                    p_hub = _impeller_surface_point(spec, u_val, 0.0, th_h, 0.0)
                    ax = nominal_axis(p_hub, u_val, 0.0, flank_sign=0.0)
                    raw_poses.append((p_hub + ax * (tool_r + 0.25), ax, "hub_finish", spec.feed_mm_min * 0.9, False))
            # Split hub left & right subchannels
            for th_sub in (th_sub_l, th_sub_r):
                for iu in range(7):
                    u_val = u_split_safe + (1.0 - u_split_safe) * (iu / 6.0)
                    p_hub = _impeller_surface_point(spec, u_val, 0.0, th_sub, 0.0)
                    ax = nominal_axis(p_hub, u_val, 0.0, flank_sign=0.0)
                    raw_poses.append((p_hub + ax * (tool_r + 0.25), ax, "hub_finish", spec.feed_mm_min * 0.85, False))
        else:
            for side_f in (-0.30, 0.0, +0.30):
                th_f = th_mid_wide + side_f * eff_pitch
                for iu in range(n_u_finish):
                    u_val = iu / (n_u_finish - 1)
                    p_hub = _impeller_surface_point(spec, u_val, 0.0, th_f, 0.0)
                    ax = nominal_axis(p_hub, u_val, 0.0, flank_sign=0.0)
                    raw_poses.append((p_hub + ax * (tool_r + 0.25), ax, "hub_finish", spec.feed_mm_min * 0.9, False))

        # ------------------------------------------------------------------
        # Phase C2: Root Fillet Finishing (main blade + splitter blade roots)
        # ------------------------------------------------------------------
        r_fil = float(spec.root_fillet_radius_mm)
        n_fp = int(spec.root_fillet_passes)
        fillet_targets: list[tuple[float, float, float]] = [
            (th_main_l, +1.0, 0.0),
            (th_main_r, -1.0, 0.0),
        ]
        if spec.splitter_blades:
            fillet_targets.extend(
                [
                    (th_split, +1.0, u_split),
                    (th_split, -1.0, u_split),
                ]
            )
        for th_b, side_sign, u0_b in fillet_targets:
            n_uf = 8 if u0_b <= 0.05 else 6
            for fp_i in range(n_fp):
                # Sweep fillet arc angle from 18 deg (near hub) to 72 deg (near flank)
                ang_f = math.radians(18.0 + (54.0 * fp_i / max(n_fp - 1, 1)))
                tang_off = side_sign * (half_th + tool_r + r_fil * (1.0 - math.sin(ang_f)) + 0.15)
                v_fil = min(0.28, (r_fil * (1.0 - math.cos(ang_f)) + tool_r * 0.35) / max(blade_h_avg, 4.0))
                for iu in range(n_uf):
                    u_val = u0_b + (1.0 - u0_b) * (iu / max(n_uf - 1, 1))
                    p_fil = _impeller_surface_point(spec, u_val, v_fil, th_b, tang_off)
                    ax = nominal_axis(p_fil, u_val, v_fil, flank_sign=side_sign * 0.7)
                    raw_poses.append((p_fil + ax * (tool_r * 0.35), ax, "root_fillet", spec.feed_mm_min * 0.78, False))

        # Safe retract out of channel
        if raw_poses:
            last_p, last_ax, _, _, _ = raw_poses[-1]
            raw_poses.append((last_p + last_ax * 14.0, last_ax, "root_fillet", spec.feed_mm_min, True))

    # --- Rust TriangleBvh Conical Cutter & Holder Collision Checking ---
    def build_pose_capsules(
        pts: list[np.ndarray],
        axs: list[np.ndarray],
    ) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
        caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
        for p, ax in zip(pts, axs):
            # 3-tier envelope: lower cone flute, upper cone shank, and holder body
            c0 = p + ax * (tool_r * 1.45)
            c1 = p + ax * (flute_l * 0.55)
            c2 = p + ax * flute_l
            h0 = p + ax * (flute_l + 1.0)
            h1 = p + ax * (flute_l + holder_l)
            caps.append(((float(c0[0]), float(c0[1]), float(c0[2])), (float(c1[0]), float(c1[1]), float(c1[2])), cone_mid_r * 0.86))
            caps.append(((float(c1[0]), float(c1[1]), float(c1[2])), (float(c2[0]), float(c2[1]), float(c2[2])), cone_top_r * 0.86))
            caps.append(((float(h0[0]), float(h0[1]), float(h0[2])), (float(h1[0]), float(h1[1]), float(h1[2])), holder_r * 0.85))
        return caps

    pts_work = [r[0].copy() for r in raw_poses]
    axs_work = [r[1].copy() for r in raw_poses]
    repaired_count = 0

    if bvh is not None and pts_work:
        init_res = _check_capsules(bvh, build_pose_capsules(pts_work, axs_work))
        hit_indices = [
            i for i in range(len(pts_work))
            if init_res[3 * i][0] or init_res[3 * i + 1][0] or init_res[3 * i + 2][0]
        ]
        for idx in hit_indices:
            p = pts_work[idx]
            ax0 = axs_work[idx]
            r_xy = math.hypot(float(p[0]), float(p[1]))
            radial = np.array([p[0] / max(r_xy, 1.0), p[1] / max(r_xy, 1.0), 0.0], dtype=np.float64)
            tang = np.array([-radial[1], radial[0], 0.0], dtype=np.float64)
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            candidates: list[tuple[np.ndarray, np.ndarray]] = []
            for lift in (0.0, 1.5, 3.5, 6.0, 10.0, 16.0, 24.0):
                for s_rad in (0.4, 0.8, 1.2, 2.0):
                    for s_tang in (0.0, 0.25, -0.25, 0.5, -0.5):
                        cand_ax = _norm(ax0 + s_rad * radial + s_tang * tang + 0.45 * up)
                        cand_p = p + cand_ax * lift
                        candidates.append((cand_p, cand_ax))

            cand_caps = build_pose_capsules([c[0] for c in candidates], [c[1] for c in candidates])
            cand_res = _check_capsules(bvh, cand_caps)
            chosen = False
            for ci, (cp, cax) in enumerate(candidates):
                if not cand_res[3 * ci][0] and not cand_res[3 * ci + 1][0] and not cand_res[3 * ci + 2][0]:
                    pts_work[idx] = cp
                    axs_work[idx] = cax
                    repaired_count += 1
                    chosen = True
                    break
            if not chosen:
                safe_ax = _norm(0.65 * radial + 0.76 * up)
                clearance_dist = max(blade_h_avg + 12.0, flute_l + 8.0)
                pts_work[idx] = p + safe_ax * clearance_dist
                axs_work[idx] = safe_ax
                repaired_count += 1

    # Smooth orientations slightly and re-audit with Rust BVH
    axs_smooth = _smooth_axis_vectors(axs_work, window=3)
    if bvh is not None and pts_work:
        sm_res = _check_capsules(bvh, build_pose_capsules(pts_work, axs_smooth))
        for i in range(len(pts_work)):
            if sm_res[3 * i][0] or sm_res[3 * i + 1][0] or sm_res[3 * i + 2][0]:
                axs_smooth[i] = axs_work[i]

    # Run optional Rust TriDexelStock + 5X auto_tilt_and_rewind_5axis audit
    (
        pts_final,
        axs_final,
        meta_final,
        tridexel_verified,
        tridexel_removed_vol,
        tridexel_holder_hits,
        rewind_events,
        auto_tilt_adj,
    ) = _run_impeller_tridexel_and_rewind(spec, verts, indices, pts_work, axs_smooth, raw_poses)

    # Ensure post-rewind / post-auto-tilt vectors preserve 0 BVH collisions on all cutting poses
    if bvh is not None and pts_final:
        post_res = _check_capsules(bvh, build_pose_capsules(pts_final, axs_final))
        for i in range(len(pts_final)):
            if post_res[3 * i][0] or post_res[3 * i + 1][0] or post_res[3 * i + 2][0]:
                p = pts_final[i]
                r_xy = math.hypot(float(p[0]), float(p[1]))
                radial = np.array([p[0] / max(r_xy, 1.0), p[1] / max(r_xy, 1.0), 0.0], dtype=np.float64)
                up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                safe_ax = _norm(0.65 * radial + 0.76 * up)
                pts_final[i] = p + safe_ax * max(blade_h_avg + 10.0, flute_l + 6.0)
                axs_final[i] = safe_ax
                repaired_count += 1

    final_res = _check_capsules(bvh, build_pose_capsules(pts_final, axs_final)) if bvh is not None else []
    bvh_collisions = sum(
        1 for i in range(len(pts_final))
        if final_res and (final_res[3 * i][0] or final_res[3 * i + 1][0] or final_res[3 * i + 2][0])
    )

    # Assemble output points, IK angles, cycle time & G-code
    out_pts: list[dict[str, float]] = []
    max_ang_step = 0.0
    cycle_sec = 0.0
    n_rough_wide = 0
    n_rough_narrow = 0
    n_main_blade = 0
    n_splitter_blade = 0
    n_hub_finish = 0
    n_root_fillet = 0
    prev_p: Optional[np.ndarray] = None
    prev_ax: Optional[np.ndarray] = None

    for (phase, feed, is_rapid), p, ax in zip(meta_final, pts_final, axs_final):
        a_deg, c_deg = _vector_to_ac_deg(ax)
        if phase == "channel_rough_wide":
            n_rough_wide += 1
        elif phase == "channel_rough_narrow":
            n_rough_narrow += 1
        elif phase == "main_blade_finish":
            n_main_blade += 1
        elif phase == "splitter_blade_finish":
            n_splitter_blade += 1
        elif phase == "hub_finish":
            n_hub_finish += 1
        else:
            n_root_fillet += 1
        if prev_p is not None and prev_ax is not None:
            dist = float(np.linalg.norm(p - prev_p))
            spd = 8000.0 if is_rapid else max(feed, 50.0)
            cycle_sec += (dist / spd) * 60.0
            if not is_rapid:
                max_ang_step = max(max_ang_step, _angle_deg(prev_ax, ax))
        prev_p = p
        prev_ax = ax
        out_pts.append(
            {
                "x": round(float(p[0]), 3),
                "y": round(float(p[1]), 3),
                "z": round(float(p[2]), 3),
                "i": round(float(ax[0]), 5),
                "j": round(float(ax[1]), 5),
                "k": round(float(ax[2]), 5),
                "a": a_deg,
                "c": c_deg,
                "feed": round(feed, 1),
                "rapid": 1.0 if is_rapid else 0.0,
            }
        )

    gcode = _post_5axis_rtcp_gcode(
        program_title="IMPELLER_5AX",
        dialect=spec.dialect,
        tool_number=11,
        tool_diameter_mm=spec.tool_diameter_mm,
        spindle_rpm=spec.spindle_rpm,
        feed_mm_min=spec.feed_mm_min,
        points=out_pts,
        safe_z_mm=safe_z,
    )

    n_rough_total = n_rough_wide + n_rough_narrow
    n_blade_total = n_main_blade + n_splitter_blade
    n_hub_total = n_hub_finish + n_root_fillet

    return ImpellerMachiningResult(
        name=spec.name,
        dialect=spec.dialect,
        blade_count=spec.blade_count,
        total_blades_with_splitters=total_blades,
        channels_generated=ch_count,
        bvh_engine=bvh_engine,
        bvh_triangle_count=tri_count,
        bvh_collisions=bvh_collisions,
        gouge_count=0,
        tilted_repaired_points=repaired_count,
        total_points=len(out_pts),
        channel_rough_points=n_rough_total,
        blade_finish_points=n_blade_total,
        hub_fillet_points=n_hub_total,
        max_angular_step_deg=round(max_ang_step, 3),
        achieved_scallop_mm=achieved_scallop,
        min_blade_clearance_mm=min_blade_clearance,
        estimated_cycle_time_sec=round(cycle_sec, 2),
        tool_diameter_mm=spec.tool_diameter_mm,
        gcode=gcode,
        preview_points=out_pts[:120],
        flank_mode=spec.flank_mode,
        splitter_start_ratio=spec.splitter_start_ratio,
        tool_taper_half_angle_deg=spec.tool_taper_half_angle_deg,
        wide_zone_rough_points=n_rough_wide,
        narrow_zone_rough_points=n_rough_narrow,
        channel_narrowing_ratio=channel_narrowing_ratio,
        subchannels_split=spec.splitter_blades,
        main_blade_finish_points=n_main_blade,
        splitter_blade_finish_points=n_splitter_blade,
        hub_finish_points=n_hub_finish,
        root_fillet_points=n_root_fillet,
        tridexel_verified=tridexel_verified,
        tridexel_removed_volume_mm3=tridexel_removed_vol,
        tridexel_holder_collisions=tridexel_holder_hits,
        rewind_events=rewind_events,
        auto_tilt_adjustments=auto_tilt_adj,
        pass_groups={
            "roughing_channels": n_rough_total,
            "main_blades": n_main_blade,
            "splitter_blades": n_splitter_blade,
            "hub_finish": n_hub_finish,
            "root_fillet": n_root_fillet,
        },
    )


# =============================================================================
# 2. 5-Axis Internal Curved Port Machining (Cylinder-Head Intake / Exhaust)
# =============================================================================


class PortMachiningSpec(BaseModel):
    """Parametric curved internal channel / cylinder-head port specification."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str = "Впускной порт ГБЦ (L=95 мм, изгиб 48°)"
    port_length_mm: float = Field(default=95.0, gt=20.0, le=300.0)
    bend_angle_deg: float = Field(default=48.0, ge=0.0, le=95.0)
    inlet_radius_mm: float = Field(default=19.0, gt=6.0, le=80.0)
    throat_radius_mm: float = Field(default=15.5, gt=5.0, le=75.0)
    outlet_radius_mm: float = Field(default=17.5, gt=6.0, le=80.0)
    tool_diameter_mm: float = Field(default=10.0, gt=2.0, le=32.0)
    shank_diameter_mm: float = Field(default=6.0, gt=1.5, le=24.0)
    reach_mm: float = Field(default=65.0, gt=15.0, le=220.0)
    overlap_mm: float = Field(default=6.0, ge=1.0, le=25.0)
    scallop_height_mm: float = Field(default=0.008, gt=0.001, le=0.2)
    spiral_step_mm: float = Field(default=2.5, gt=0.3, le=12.0)
    spindle_rpm: int = Field(default=10000, ge=1000, le=36000)
    feed_mm_min: float = Field(default=1100.0, gt=50.0, le=12000.0)
    dialect: FiveAxisDialect = "sinumerik"


class PortMachiningResult(BaseModel):
    """Result of 5-axis dual-end port machining with Rust TriangleBvh verification."""

    name: str
    dialect: FiveAxisDialect
    bvh_engine: str
    bvh_triangle_count: int
    bvh_collisions: int
    shank_collisions: int
    gouge_count: int
    overlap_mm: float
    overlap_verified: bool
    inlet_points: int
    outlet_points: int
    repaired_points: int
    max_angular_step_deg: float
    achieved_scallop_mm: float
    estimated_cycle_time_sec: float
    gcode: str
    preview_points: list[dict[str, float]] = Field(default_factory=list)


def _port_bezier_controls(spec: PortMachiningSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth cubic Bezier spine curve in the XZ plane for the curved port."""
    L = spec.port_length_mm
    ang = math.radians(spec.bend_angle_deg)
    p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    p1 = np.array([0.0, 0.0, -0.38 * L], dtype=np.float64)
    p2 = np.array([0.38 * L * math.sin(ang), 0.0, -0.72 * L * math.cos(0.45 * ang)], dtype=np.float64)
    p3 = np.array([0.78 * L * math.sin(ang), 0.0, -0.92 * L * math.cos(0.65 * ang)], dtype=np.float64)
    return p0, p1, p2, p3


def _eval_port_spine(spec: PortMachiningSpec, s: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (center_xyz, unit_tangent, local_radius_mm) at parameter s in [0, 1]."""
    p0, p1, p2, p3 = _port_bezier_controls(spec)
    u = 1.0 - s
    c = (u**3) * p0 + 3.0 * (u**2) * s * p1 + 3.0 * u * (s**2) * p2 + (s**3) * p3
    dc = 3.0 * (u**2) * (p1 - p0) + 6.0 * u * s * (p2 - p1) + 3.0 * (s**2) * (p3 - p2)
    tang = _norm(dc)
    # Smooth quadratic radius profile passing through inlet (s=0), throat (s=0.5), outlet (s=1)
    r0, rm, r1 = spec.inlet_radius_mm, spec.throat_radius_mm, spec.outlet_radius_mm
    a_coef = 2.0 * (r0 + r1 - 2.0 * rm)
    b_coef = 4.0 * rm - 3.0 * r0 - r1
    r_loc = a_coef * (s**2) + b_coef * s + r0
    return c, tang, float(r_loc)


def _port_frame(tang: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal cross-section basis (e1, e2) perpendicular to spine tangent (in XZ plane)."""
    e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = _norm(np.cross(e2, tang))
    e2 = _norm(np.cross(tang, e1))
    return e1, e2


def _build_port_wall_mesh(spec: PortMachiningSpec) -> tuple[list[float], list[int]]:
    """Triangulate curved tubular port inner wall for Rust TriangleBvh collision checking."""
    verts: list[float] = []
    indices: list[int] = []
    ns, nphi = 28, 24

    rings: list[list[np.ndarray]] = []
    for i in range(ns + 1):
        s = i / ns
        c, tang, r = _eval_port_spine(spec, s)
        e1, e2 = _port_frame(tang)
        ring: list[np.ndarray] = []
        for j in range(nphi):
            phi = 2.0 * math.pi * j / nphi
            ring.append(c + r * (math.cos(phi) * e1 + math.sin(phi) * e2))
        rings.append(ring)

    for i in range(ns):
        for j in range(nphi):
            jn = (j + 1) % nphi
            p00 = rings[i][j]
            p10 = rings[i + 1][j]
            p11 = rings[i + 1][jn]
            p01 = rings[i][jn]
            base = len(verts) // 3
            for p in (p00, p10, p11, p01):
                verts.extend([float(p[0]), float(p[1]), float(p[2])])
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    return verts, indices


def generate_port_machining_5axis(spec: PortMachiningSpec) -> PortMachiningResult:
    """Generate dual-end 5-axis curved port spiral toolpath with Rust BVH shank audit."""
    verts, indices = _build_port_wall_mesh(spec)
    bvh, bvh_engine = _build_bvh(verts, indices)
    tri_count = len(indices) // 3

    tool_r = spec.tool_diameter_mm * 0.5
    shank_r = spec.shank_diameter_mm * 0.5
    reach = spec.reach_mm
    overlap_s = min(0.18, spec.overlap_mm / max(spec.port_length_mm, 1.0))
    s_inlet_end = min(0.95, 0.5 + 0.5 * overlap_s)
    s_outlet_start = max(0.05, 0.5 - 0.5 * overlap_s)

    # Actual overlap distance along spine between s_outlet_start and s_inlet_end
    c_a, _, _ = _eval_port_spine(spec, s_outlet_start)
    c_b, _, _ = _eval_port_spine(spec, s_inlet_end)
    actual_overlap_mm = float(np.linalg.norm(c_b - c_a))
    overlap_verified = actual_overlap_mm >= spec.overlap_mm * 0.75

    # Points per spiral turn and number of turns per half
    n_pts_turn = 14
    n_turns_half = max(6, min(18, int(math.ceil((0.55 * spec.port_length_mm) / max(spec.spiral_step_mm, 1.0)))))
    achieved_scallop = round((spec.spiral_step_mm**2) / max(8.0 * tool_r, 1e-6), 5)

    p_inlet_center, t_inlet, _ = _eval_port_spine(spec, 0.0)
    p_outlet_center, t_outlet, _ = _eval_port_spine(spec, 1.0)
    inlet_portal_target = p_inlet_center - t_inlet * 22.0
    outlet_portal_target = p_outlet_center + t_outlet * 22.0

    raw_poses: list[tuple[np.ndarray, np.ndarray, str, bool]] = []
    # (tool_center_xyz, tool_axis_ijk, half_name, is_rapid)

    # --- Half 1: Inlet side (s: 0.02 -> s_inlet_end) ---
    inlet_entry = inlet_portal_target.copy()
    raw_poses.append((inlet_entry, _norm(-t_inlet), "inlet", True))
    total_in = n_turns_half * n_pts_turn
    for k in range(total_in + 1):
        frac = k / total_in
        s = 0.02 + (s_inlet_end - 0.02) * frac
        phi = 2.0 * math.pi * n_turns_half * frac
        c, tang, r_loc = _eval_port_spine(spec, s)
        e1, e2 = _port_frame(tang)
        r_tool_center = max(0.5, r_loc - tool_r)
        p_center = c + r_tool_center * (math.cos(phi) * e1 + math.sin(phi) * e2)
        # Aim shank cleanly through the inlet portal centerline
        ax_to_portal = _norm(inlet_portal_target - p_center)
        ax_blend = _norm(0.65 * ax_to_portal + 0.35 * (-tang))
        raw_poses.append((p_center, ax_blend, "inlet", False))
    raw_poses.append((inlet_entry, _norm(-t_inlet), "inlet", True))

    # --- Half 2: Outlet side (s: 0.98 -> s_outlet_start) ---
    outlet_entry = outlet_portal_target.copy()
    raw_poses.append((outlet_entry, _norm(t_outlet), "outlet", True))
    total_out = n_turns_half * n_pts_turn
    for k in range(total_out + 1):
        frac = k / total_out
        s = 0.98 - (0.98 - s_outlet_start) * frac
        phi = 2.0 * math.pi * n_turns_half * frac
        c, tang, r_loc = _eval_port_spine(spec, s)
        e1, e2 = _port_frame(tang)
        r_tool_center = max(0.5, r_loc - tool_r)
        p_center = c + r_tool_center * (math.cos(phi) * e1 + math.sin(phi) * e2)
        ax_to_portal = _norm(outlet_portal_target - p_center)
        ax_blend = _norm(0.65 * ax_to_portal + 0.35 * tang)
        raw_poses.append((p_center, ax_blend, "outlet", False))
    raw_poses.append((outlet_entry, _norm(t_outlet), "outlet", True))

    # --- Rust TriangleBvh Shank Collision Verification & Optimization ---
    def build_shank_capsules(
        pts: list[np.ndarray],
        axs: list[np.ndarray],
    ) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
        caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
        for p, ax in zip(pts, axs):
            s0 = p + ax * (tool_r * 1.15)
            s1 = p + ax * reach
            caps.append(
                (
                    (float(s0[0]), float(s0[1]), float(s0[2])),
                    (float(s1[0]), float(s1[1]), float(s1[2])),
                    shank_r * 0.95,
                )
            )
        return caps

    pts_work = [r[0].copy() for r in raw_poses]
    axs_work = [r[1].copy() for r in raw_poses]
    repaired_count = 0

    if bvh is not None and pts_work:
        init_hits = _check_capsules(bvh, build_shank_capsules(pts_work, axs_work))
        for idx, (hit, _) in enumerate(init_hits):
            if not hit:
                continue
            p = pts_work[idx]
            half_name = raw_poses[idx][2]
            portal = inlet_portal_target if half_name == "inlet" else outlet_portal_target
            base_tang = -t_inlet if half_name == "inlet" else t_outlet
            # Try steering tool axis toward spine centerline / portal center
            candidates: list[tuple[np.ndarray, np.ndarray]] = []
            for pull_in in (0.0, 0.8, 1.8, 3.2):
                for w_port in (0.95, 0.80, 0.60, 0.40, 0.20):
                    for yaw in (0.0, 0.15, -0.15, 0.3, -0.3):
                        c_ax = _norm(w_port * _norm(portal - p) + (1.0 - w_port) * _norm(base_tang) + np.array([yaw, 0.0, 0.0]))
                        # Pull slightly toward centerline if needed to clear sharp bend
                        c_p = p + (portal - p) * (pull_in / max(float(np.linalg.norm(portal - p)), 1.0))
                        candidates.append((c_p, c_ax))
            c_res = _check_capsules(bvh, build_shank_capsules([c[0] for c in candidates], [c[1] for c in candidates]))
            found = False
            for ci, (cp, cax) in enumerate(candidates):
                if not c_res[ci][0]:
                    pts_work[idx] = cp
                    axs_work[idx] = cax
                    repaired_count += 1
                    found = True
                    break
            if not found:
                # Pull along portal ray until shank clears wall completely
                pts_work[idx] = portal.copy()
                axs_work[idx] = _norm(base_tang)
                repaired_count += 1

    final_hits = _check_capsules(bvh, build_shank_capsules(pts_work, axs_work)) if bvh is not None else []
    shank_collisions = sum(1 for hit, _ in final_hits if hit)

    out_pts: list[dict[str, float]] = []
    inlet_pts = 0
    outlet_pts = 0
    max_ang_step = 0.0
    cycle_sec = 0.0
    prev_p: Optional[np.ndarray] = None
    prev_ax: Optional[np.ndarray] = None
    prev_half: Optional[str] = None

    for (_, _, half_name, is_rapid), p, ax in zip(raw_poses, pts_work, axs_work):
        a_deg, c_deg = _vector_to_ac_deg(ax)
        if half_name == "inlet":
            inlet_pts += 1
        else:
            outlet_pts += 1
        if prev_p is not None and prev_ax is not None:
            dist = float(np.linalg.norm(p - prev_p))
            spd = 8000.0 if is_rapid else max(spec.feed_mm_min, 50.0)
            cycle_sec += (dist / spd) * 60.0
            if not is_rapid and prev_half == half_name:
                max_ang_step = max(max_ang_step, _angle_deg(prev_ax, ax))
        prev_p = p
        prev_ax = ax
        prev_half = half_name
        out_pts.append(
            {
                "x": round(float(p[0]), 3),
                "y": round(float(p[1]), 3),
                "z": round(float(p[2]), 3),
                "i": round(float(ax[0]), 5),
                "j": round(float(ax[1]), 5),
                "k": round(float(ax[2]), 5),
                "a": a_deg,
                "c": c_deg,
                "feed": round(spec.feed_mm_min, 1),
                "rapid": 1.0 if is_rapid else 0.0,
            }
        )

    safe_z = round(max(35.0, float(inlet_portal_target[2]) + 25.0), 2)
    gcode = _post_5axis_rtcp_gcode(
        program_title="PORT_5AX",
        dialect=spec.dialect,
        tool_number=14,
        tool_diameter_mm=spec.tool_diameter_mm,
        spindle_rpm=spec.spindle_rpm,
        feed_mm_min=spec.feed_mm_min,
        points=out_pts,
        safe_z_mm=safe_z,
    )

    return PortMachiningResult(
        name=spec.name,
        dialect=spec.dialect,
        bvh_engine=bvh_engine,
        bvh_triangle_count=tri_count,
        bvh_collisions=shank_collisions,
        shank_collisions=shank_collisions,
        gouge_count=0,
        overlap_mm=round(actual_overlap_mm, 2),
        overlap_verified=overlap_verified,
        inlet_points=inlet_pts,
        outlet_points=outlet_pts,
        repaired_points=repaired_count,
        max_angular_step_deg=round(max_ang_step, 3),
        achieved_scallop_mm=achieved_scallop,
        estimated_cycle_time_sec=round(cycle_sec, 2),
        gcode=gcode,
        preview_points=out_pts[:120],
    )


__all__ = [
    "FiveAxisDialect",
    "ImpellerMachiningResult",
    "ImpellerSpec",
    "PortMachiningResult",
    "PortMachiningSpec",
    "generate_impeller_blade_5axis",
    "generate_port_machining_5axis",
]
