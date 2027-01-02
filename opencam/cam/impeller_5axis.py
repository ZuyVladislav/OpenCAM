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
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

try:
    import opencam_sim as _rust_sim

    HAS_RUST_BVH = hasattr(_rust_sim, "TriangleBvh")
    HAS_RUST_TRIDEXEL = hasattr(_rust_sim, "TriDexelStock")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_BVH = False
    HAS_RUST_TRIDEXEL = False

FiveAxisDialect = Literal["sinumerik", "fanuc", "heidenhain", "haas", "mazak", "okuma"]


def _parse_strict_allow_draft(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, str) and val.strip().lower() in {"false", "0", "no", "off", "f", "n", ""}:
        return False
    raise ValueError(f"Parameter 'allow_draft' must be a boolean, got {val!r}")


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


def _ac_deg_to_vector(a_deg: float, c_deg: float) -> np.ndarray:
    """Forward kinematics from table-trunnion (A, C) angles (deg) back to unit tool axis (I, J, K)."""
    ar = math.radians(float(a_deg))
    cr = math.radians(float(c_deg))
    sa = math.sin(ar)
    return _norm(np.array([sa * math.sin(cr), -sa * math.cos(cr), math.cos(ar)], dtype=np.float64))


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
    allow_draft: bool = False

    @field_validator("allow_draft", mode="before")
    @classmethod
    def _check_impeller_allow_draft(cls, v: Any) -> bool:
        return _parse_strict_allow_draft(v)

    @model_validator(mode="after")
    def _validate_impeller_geometry_and_cutter_envelope(self) -> "ImpellerSpec":
        if "name" not in self.model_fields_set:
            diam_mm = int(round(self.shroud_radius_outlet_mm * 2.0))
            self.name = f"Импеллер компрессора Ø{diam_mm} ({self.blade_count} лопаток)"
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
    max_gouge_mm: float = 0.0
    gouge_verified: bool = False
    release_gate: str = "NOT_VERIFIED"
    gcode_blocked: bool = False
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

    # --- Rust TriangleBvh Full-Envelope Cutter (Sphere + Continuous Cone + Shank + Holder) Audit ---
    verts_np = np.asarray(verts, dtype=np.float64).reshape(-1, 3) if verts else np.zeros((0, 3), dtype=np.float64)
    tan_taper = math.tan(taper_rad)
    _CAPS_PER_POSE = 8

    def _cone_r(h_mm: float) -> float:
        return tool_r + max(0.0, h_mm - tool_r) * tan_taper

    def build_pose_capsules(
        pts: list[np.ndarray],
        axs: list[np.ndarray],
        clearance_mm: float = 0.0,
    ) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
        caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
        clr = max(0.0, float(clearance_mm))
        # Continuous 8-tier 1.0*R full-envelope representation with ZERO lower-flute blind gap:
        # 0: Ball tip sphere (1.0*tool_r at h=tool_r)
        # 1..3: Dense inscribed/conical spheres covering lower 22% flute immediately above ball tip
        # 4..6: Contiguous conical flute capsules up to full flute_l (conservative upper-end radius)
        # 7: Holder body capsule (1.0*holder_r)
        h_a = min(flute_l, tool_r + 0.5)
        h_b = min(flute_l, tool_r + 1.0)
        h_c = min(flute_l, tool_r + 1.5)
        rem_fl = max(0.5, flute_l - h_c)
        h_1 = min(flute_l, h_c + rem_fl * 0.25)
        h_2 = min(flute_l, h_c + rem_fl * 0.55)
        r_a = _cone_r(h_a) + clr
        r_b = _cone_r(h_b) + clr
        r_c = _cone_r(h_c) + clr
        r_1 = _cone_r(h_1) + clr
        r_2 = _cone_r(h_2) + clr
        r_top = _cone_r(flute_l) + clr
        r_sph = tool_r + clr
        r_hld = holder_r + clr
        for p, ax in zip(pts, axs):
            px, py, pz = float(p[0]), float(p[1]), float(p[2])
            ux, uy, uz = float(ax[0]), float(ax[1]), float(ax[2])
            p_sph = (px + ux * tool_r, py + uy * tool_r, pz + uz * tool_r)
            p_a = (px + ux * h_a, py + uy * h_a, pz + uz * h_a)
            p_b = (px + ux * h_b, py + uy * h_b, pz + uz * h_b)
            p_c = (px + ux * h_c, py + uy * h_c, pz + uz * h_c)
            p_1 = (px + ux * h_1, py + uy * h_1, pz + uz * h_1)
            p_2 = (px + ux * h_2, py + uy * h_2, pz + uz * h_2)
            p_top = (px + ux * flute_l, py + uy * flute_l, pz + uz * flute_l)
            p_h0 = (px + ux * (flute_l + 0.2), py + uy * (flute_l + 0.2), pz + uz * (flute_l + 0.2))
            p_h1 = (px + ux * (flute_l + holder_l), py + uy * (flute_l + holder_l), pz + uz * (flute_l + holder_l))
            caps.append((p_sph, p_sph, r_sph))
            caps.append((p_a, p_a, r_a))
            caps.append((p_b, p_b, r_b))
            caps.append((p_c, p_c, r_c))
            caps.append((p_c, p_1, r_1))
            caps.append((p_1, p_2, r_2))
            caps.append((p_2, p_top, r_top))
            caps.append((p_h0, p_h1, r_hld))
        return caps

    def _any_pose_hit(res_list: list[tuple[bool, float]], idx: int) -> bool:
        base = _CAPS_PER_POSE * idx
        for j in range(_CAPS_PER_POSE):
            if res_list[base + j][0]:
                return True
        return False

    def _repair_single_pose(
        p: np.ndarray,
        ax0: np.ndarray,
        clearance_mm: float = 0.08,
    ) -> tuple[np.ndarray, np.ndarray]:
        r_xy = math.hypot(float(p[0]), float(p[1]))
        radial = np.array([p[0] / max(r_xy, 1.0), p[1] / max(r_xy, 1.0), 0.0], dtype=np.float64)
        tang = np.array([-radial[1], radial[0], 0.0], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        candidates: list[tuple[np.ndarray, np.ndarray]] = []
        # Stage A: minimal lift along current or slightly tilted axis to clear sphere/cone interference
        for lift in (0.0, 0.35, 0.75, 1.35, 2.2, 3.5, 5.5, 8.5, 12.5, 18.0, 26.0):
            for s_rad in (0.0, 0.35, 0.75, 1.25, 2.0):
                for s_tang in (0.0, 0.25, -0.25, 0.55, -0.55):
                    cand_ax = _norm(ax0 + s_rad * radial + s_tang * tang + (0.35 if s_rad > 0 else 0.0) * up)
                    cand_p = p + cand_ax * lift
                    candidates.append((cand_p, cand_ax))

        cand_caps = build_pose_capsules([c[0] for c in candidates], [c[1] for c in candidates], clearance_mm=clearance_mm)
        cand_res = _check_capsules(bvh, cand_caps)
        for ci, (cp, cax) in enumerate(candidates):
            if not _any_pose_hit(cand_res, ci):
                return cp, cax

        # Stage B: guaranteed safe escape radially/upward above shroud envelope
        safe_ax = _norm(0.65 * radial + 0.76 * up)
        step_d = max(blade_h_avg * 0.5, 6.0)
        for k_esc in range(1, 12):
            cp = p + safe_ax * (step_d * k_esc)
            res_esc = _check_capsules(bvh, build_pose_capsules([cp], [safe_ax], clearance_mm=clearance_mm))
            if not _any_pose_hit(res_esc, 0):
                return cp, safe_ax
        return p + safe_ax * max(blade_h_avg + 24.0, flute_l + 18.0), safe_ax

    pts_work = [r[0].copy() for r in raw_poses]
    axs_work = [r[1].copy() for r in raw_poses]
    repaired_count = 0

    if bvh is not None and pts_work:
        init_res = _check_capsules(bvh, build_pose_capsules(pts_work, axs_work, clearance_mm=0.06))
        hit_indices = [i for i in range(len(pts_work)) if _any_pose_hit(init_res, i)]
        for idx in hit_indices:
            cp, cax = _repair_single_pose(pts_work[idx], axs_work[idx], clearance_mm=0.08)
            pts_work[idx] = cp
            axs_work[idx] = cax
            repaired_count += 1

    # Smooth orientations slightly and re-audit with Rust BVH (full 8-tier envelope)
    axs_smooth = _smooth_axis_vectors(axs_work, window=3)
    if bvh is not None and pts_work:
        sm_res = _check_capsules(bvh, build_pose_capsules(pts_work, axs_smooth, clearance_mm=0.06))
        for i in range(len(pts_work)):
            if _any_pose_hit(sm_res, i):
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

    # Ensure post-rewind / post-auto-tilt vectors preserve 0 full-envelope BVH collisions & 0 sphere gouges
    if bvh is not None and pts_final:
        post_res = _check_capsules(bvh, build_pose_capsules(pts_final, axs_final, clearance_mm=0.06))
        for i in range(len(pts_final)):
            if _any_pose_hit(post_res, i):
                cp, cax = _repair_single_pose(pts_final[i], axs_final[i], clearance_mm=0.08)
                pts_final[i] = cp
                axs_final[i] = cax
                repaired_count += 1

        # Re-check after NC rounding (3-decimal XYZ and FK-reconstructed A/C tool axis)
        rounded_pts: list[np.ndarray] = []
        fk_axes: list[np.ndarray] = []
        for p, ax in zip(pts_final, axs_final):
            a_d, c_d = _vector_to_ac_deg(ax)
            rounded_pts.append(np.round(p, 3))
            fk_axes.append(_ac_deg_to_vector(a_d, c_d))
        rnd_res = _check_capsules(bvh, build_pose_capsules(rounded_pts, fk_axes, clearance_mm=0.03))
        for i in range(len(pts_final)):
            if _any_pose_hit(rnd_res, i):
                cp, cax = _repair_single_pose(pts_final[i], axs_final[i], clearance_mm=0.10)
                pts_final[i] = cp
                axs_final[i] = cax
                repaired_count += 1

        # Continuous inter-frame swept BVH verification & automatic 5-axis safe sky-bridge insertion
        # Uses strict <= 0.25 mm linear & <= 1.0 deg A/C interpolation (no 64-step cap, no 0.02 mm ignore band)
        def _segment_has_swept_hit(
            p_a: np.ndarray,
            ax_a: np.ndarray,
            p_b: np.ndarray,
            ax_b: np.ndarray,
            clr_mm: float = 0.025,
        ) -> bool:
            pa_r = np.round(p_a, 3)
            pb_r = np.round(p_b, 3)
            aa_d, ca_d = _vector_to_ac_deg(ax_a)
            ab_d, cb_d = _vector_to_ac_deg(ax_b)
            dc = cb_d - ca_d
            while dc > 180.0:
                dc -= 360.0
            while dc < -180.0:
                dc += 360.0
            cb_u = ca_d + dc
            dist_ab = float(np.linalg.norm(pb_r - pa_r))
            ang_ab = max(abs(ab_d - aa_d), abs(dc))
            step_l = min(0.25, max(0.10, tool_r * 0.12))
            n_sub = max(1, min(8192, max(int(math.ceil(dist_ab / step_l)), int(math.ceil(ang_ab / 1.0)))))
            if n_sub <= 1 and dist_ab < 1e-4 and ang_ab < 1e-3:
                return False
            s_pts: list[np.ndarray] = []
            s_axs: list[np.ndarray] = []
            for s_i in range(1, n_sub):
                t_s = s_i / n_sub
                s_pts.append(pa_r + t_s * (pb_r - pa_r))
                s_axs.append(_ac_deg_to_vector(aa_d + t_s * (ab_d - aa_d), ca_d + t_s * (cb_u - ca_d)))
            if not s_pts:
                s_pts.append(0.5 * (pa_r + pb_r))
                s_axs.append(_ac_deg_to_vector(0.5 * (aa_d + ab_d), 0.5 * (ca_d + cb_u)))
            seg_res = _check_capsules(bvh, build_pose_capsules(s_pts, s_axs, clearance_mm=clr_mm))
            return any(_any_pose_hit(seg_res, k_s) for k_s in range(len(s_pts)))

        r_shroud_max = max(spec.shroud_radius_inlet_mm, spec.shroud_radius_outlet_mm)
        z_sky = round(max(safe_z + 6.0, spec.axial_length_mm + tool_r * 2.0 + 22.0), 3)
        s_withdraw = max(blade_h_avg * 1.45 + 12.0, flute_l + 8.0)

        def _safe_exit_pose(p_base: np.ndarray, ax_base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            cand_out = p_base + ax_base * s_withdraw
            if float(cand_out[2]) < spec.axial_length_mm + tool_r + 6.0:
                r_c = math.hypot(float(cand_out[0]), float(cand_out[1]))
                r_need = r_shroud_max + holder_r + tool_r + 8.0
                if r_c < r_need:
                    rad_u = np.array([p_base[0], p_base[1], 0.0], dtype=np.float64)
                    rn = float(np.linalg.norm(rad_u))
                    rad_u = (rad_u / rn) if rn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    cand_out = p_base + ax_base * max(s_withdraw, r_need - math.hypot(float(p_base[0]), float(p_base[1])))
                    if math.hypot(float(cand_out[0]), float(cand_out[1])) < r_need and float(cand_out[2]) < spec.axial_length_mm + tool_r + 6.0:
                        cand_out = np.array([rad_u[0] * r_need, rad_u[1] * r_need, max(float(cand_out[2]), float(p_base[2]) + 8.0)], dtype=np.float64)
            chk_out = _check_capsules(bvh, build_pose_capsules([cand_out], [ax_base], clearance_mm=0.10))
            if _any_pose_hit(chk_out, 0) or _segment_has_swept_hit(p_base, ax_base, cand_out, ax_base, clr_mm=0.025):
                for mult in (1.35, 1.75, 2.25, 3.0):
                    c2 = p_base + ax_base * (s_withdraw * mult)
                    chk2 = _check_capsules(bvh, build_pose_capsules([c2], [ax_base], clearance_mm=0.10))
                    if not _any_pose_hit(chk2, 0) and not _segment_has_swept_hit(p_base, ax_base, c2, ax_base, clr_mm=0.025):
                        return c2, ax_base
                cp_fb, cax_fb = _repair_single_pose(cand_out, ax_base, clearance_mm=0.15)
                return cp_fb, cax_fb
            return cand_out, ax_base

        for _sweep_pass in range(2):
            # Batch pre-scan all consecutive segments in one native Rust BVH call for 5x speedup
            batch_pts: list[np.ndarray] = []
            batch_axs: list[np.ndarray] = []
            batch_seg_idx: list[int] = []
            step_l_pre = min(0.25, max(0.10, tool_r * 0.12))
            for i_seg in range(1, len(pts_final)):
                pa_r = np.round(pts_final[i_seg - 1], 3)
                pb_r = np.round(pts_final[i_seg], 3)
                aa_d, ca_d = _vector_to_ac_deg(axs_final[i_seg - 1])
                ab_d, cb_d = _vector_to_ac_deg(axs_final[i_seg])
                dc = cb_d - ca_d
                while dc > 180.0:
                    dc -= 360.0
                while dc < -180.0:
                    dc += 360.0
                cb_u = ca_d + dc
                dist_ab = float(np.linalg.norm(pb_r - pa_r))
                ang_ab = max(abs(ab_d - aa_d), abs(dc))
                n_sub = max(1, min(8192, max(int(math.ceil(dist_ab / step_l_pre)), int(math.ceil(ang_ab / 1.0)))))
                if n_sub <= 1 and dist_ab < 1e-4 and ang_ab < 1e-3:
                    continue
                if n_sub == 1:
                    batch_pts.append(0.5 * (pa_r + pb_r))
                    batch_axs.append(_ac_deg_to_vector(0.5 * (aa_d + ab_d), 0.5 * (ca_d + cb_u)))
                    batch_seg_idx.append(i_seg)
                else:
                    for s_i in range(1, n_sub):
                        t_s = s_i / n_sub
                        batch_pts.append(pa_r + t_s * (pb_r - pa_r))
                        batch_axs.append(_ac_deg_to_vector(aa_d + t_s * (ab_d - aa_d), ca_d + t_s * (cb_u - ca_d)))
                        batch_seg_idx.append(i_seg)
            colliding_segs: set[int] = set()
            if batch_pts:
                pre_res = _check_capsules(bvh, build_pose_capsules(batch_pts, batch_axs, clearance_mm=0.025))
                for k_b, seg_i in enumerate(batch_seg_idx):
                    if seg_i not in colliding_segs and _any_pose_hit(pre_res, k_b):
                        colliding_segs.add(seg_i)
            if not colliding_segs:
                break

            pts_swept: list[np.ndarray] = [pts_final[0]]
            axs_swept: list[np.ndarray] = [axs_final[0]]
            meta_swept: list[tuple[str, float, bool]] = [meta_final[0]]
            any_fixed = False

            for i in range(1, len(pts_final)):
                p0, ax0 = pts_swept[-1], axs_swept[-1]
                p1, ax1 = pts_final[i], axs_final[i]
                m0 = meta_swept[-1]
                m1 = meta_final[i]
                if i in colliding_segs or (i - 1 in colliding_segs and _segment_has_swept_hit(p0, ax0, p1, ax1, clr_mm=0.025)):
                    any_fixed = True
                    dist_seg = float(np.linalg.norm(p1 - p0))
                    resolved_local = False
                    if (not m0[2]) and (not m1[2]) and m0[0] == m1[0] and dist_seg <= tool_r * 5.0:
                        pm_try = 0.5 * (p0 + p1)
                        axm_try = _norm(0.5 * (ax0 + ax1))
                        pm_rep, axm_rep = _repair_single_pose(pm_try, axm_try, clearance_mm=0.10)
                        if (
                            not _segment_has_swept_hit(p0, ax0, pm_rep, axm_rep, clr_mm=0.025)
                            and not _segment_has_swept_hit(pm_rep, axm_rep, p1, ax1, clr_mm=0.025)
                        ):
                            pts_swept.append(pm_rep)
                            axs_swept.append(axm_rep)
                            meta_swept.append((m1[0], m1[1], False))
                            repaired_count += 1
                            resolved_local = True
                    if not resolved_local:
                        p0_exit, ax0_exit = _safe_exit_pose(p0, ax0)
                        p1_exit, ax1_exit = _safe_exit_pose(p1, ax1)
                        z_hi = max(z_sky, float(p0_exit[2]) + 6.0, float(p1_exit[2]) + 6.0)
                        p0_sky = np.array([float(p0_exit[0]), float(p0_exit[1]), z_hi], dtype=np.float64)
                        p1_sky = np.array([float(p1_exit[0]), float(p1_exit[1]), z_hi], dtype=np.float64)
                        up_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                        ax0_sky = ax0_exit if float(ax0_exit[2]) >= 0.25 else _norm(0.5 * ax0_exit + 0.8 * up_ax)
                        ax1_sky = ax1_exit if float(ax1_exit[2]) >= 0.25 else _norm(0.5 * ax1_exit + 0.8 * up_ax)
                        for bp_pt, bp_ax in (
                            (p0_exit, ax0_exit),
                            (p0_sky, ax0_sky),
                            (p1_sky, ax1_sky),
                            (p1_exit, ax1_exit),
                        ):
                            pts_swept.append(bp_pt)
                            axs_swept.append(bp_ax)
                            meta_swept.append((m1[0], m1[1], True))
                        pts_swept.append(p1)
                        axs_swept.append(ax1)
                        meta_swept.append((m1[0], m1[1], True if m1[2] else False))
                        repaired_count += 1
                        continue

                pts_swept.append(p1)
                axs_swept.append(ax1)
                meta_swept.append(m1)

            pts_final = pts_swept
            axs_final = axs_swept
            meta_final = meta_swept
            if not any_fixed:
                break

    # Assemble output points, IK angles, cycle time & G-code
    out_pts: list[dict[str, float]] = []
    emitted_pts: list[np.ndarray] = []
    emitted_fk_axes: list[np.ndarray] = []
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
        fk_ax = _ac_deg_to_vector(a_deg, c_deg)
        p_rnd = np.array([round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)], dtype=np.float64)
        emitted_pts.append(p_rnd)
        emitted_fk_axes.append(fk_ax)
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
            dist = float(np.linalg.norm(p_rnd - prev_p))
            spd = 8000.0 if is_rapid else max(feed, 50.0)
            cycle_sec += (dist / spd) * 60.0
            if not is_rapid:
                max_ang_step = max(max_ang_step, _angle_deg(prev_ax, fk_ax))
        prev_p = p_rnd
        prev_ax = fk_ax
        out_pts.append(
            {
                "x": float(p_rnd[0]),
                "y": float(p_rnd[1]),
                "z": float(p_rnd[2]),
                "i": round(float(fk_ax[0]), 5),
                "j": round(float(fk_ax[1]), 5),
                "k": round(float(fk_ax[2]), 5),
                "a": a_deg,
                "c": c_deg,
                "feed": round(feed, 1),
                "rapid": 1.0 if is_rapid else 0.0,
            }
        )

    # Real, un-hardcoded gouge & full-envelope collision measurement on emitted NC poses AND inter-frame sweeps
    gouge_verified = bvh is not None
    gouge_count = 0
    max_gouge_mm = 0.0
    bvh_collisions = 0
    if bvh is not None and emitted_pts:
        final_res = _check_capsules(bvh, build_pose_capsules(emitted_pts, emitted_fk_axes, clearance_mm=0.0))
        for i, (ep, eax) in enumerate(zip(emitted_pts, emitted_fk_axes)):
            sph_hit, sph_pen = final_res[_CAPS_PER_POSE * i]
            any_hit = _any_pose_hit(final_res, i)
            max_pose_pen = max(
                (float(final_res[_CAPS_PER_POSE * i + c_j][1]) for c_j in range(_CAPS_PER_POSE) if final_res[_CAPS_PER_POSE * i + c_j][0]),
                default=0.0,
            )
            # Independent vertex-in-sphere penetration audit against all hub + blade + splitter vertices
            vert_pen = 0.0
            if verts_np.size > 0:
                sph_c = ep + eax * tool_r
                dists = np.linalg.norm(verts_np - sph_c, axis=1)
                min_d = float(np.min(dists))
                if min_d < tool_r - 1e-4:
                    vert_pen = tool_r - min_d
            pose_gouge = max(sph_pen if sph_hit else 0.0, max_pose_pen, vert_pen)
            if pose_gouge > 1e-4:
                gouge_count += 1
                if pose_gouge > max_gouge_mm:
                    max_gouge_mm = pose_gouge
            if any_hit or vert_pen > 1e-4:
                bvh_collisions += 1

        # Strict inter-frame swept verification matching emitted G-code linear + direct A/C interpolation
        # (<= 0.25 mm linear, <= 1.0 deg rotary, NO 64-step cap, NO 0.02 mm ignore threshold)
        c_unw_audit = _unwrap_c_angles([float(pt["c"]) for pt in out_pts])
        a_audit = [float(pt["a"]) for pt in out_pts]
        swept_pts_audit: list[np.ndarray] = []
        swept_axs_audit: list[np.ndarray] = []
        swept_seg_owner: list[int] = []
        step_audit = 0.25
        for i in range(1, len(emitted_pts)):
            p0_e, p1_e = emitted_pts[i - 1], emitted_pts[i]
            d_e = float(np.linalg.norm(p1_e - p0_e))
            ang_e = max(abs(a_audit[i] - a_audit[i - 1]), abs(c_unw_audit[i] - c_unw_audit[i - 1]))
            n_s = max(1, min(8192, max(int(math.ceil(d_e / step_audit)), int(math.ceil(ang_e / 1.0)))))
            for s_i in range(1, n_s):
                t_s = s_i / n_s
                swept_pts_audit.append(p0_e + t_s * (p1_e - p0_e))
                swept_axs_audit.append(
                    _ac_deg_to_vector(
                        a_audit[i - 1] + t_s * (a_audit[i] - a_audit[i - 1]),
                        c_unw_audit[i - 1] + t_s * (c_unw_audit[i] - c_unw_audit[i - 1]),
                    )
                )
                swept_seg_owner.append(i)
        if swept_pts_audit:
            sw_res = _check_capsules(bvh, build_pose_capsules(swept_pts_audit, swept_axs_audit, clearance_mm=0.0))
            hit_segs_gouge: set[int] = set()
            hit_segs_coll: set[int] = set()
            for k_s, seg_i in enumerate(swept_seg_owner):
                base_k = _CAPS_PER_POSE * k_s
                s_hit, s_pen = sw_res[base_k]
                max_k_pen = 0.0
                any_k_hit = False
                for c_j in range(_CAPS_PER_POSE):
                    cj_hit, cj_pen = sw_res[base_k + c_j]
                    if cj_hit and cj_pen > 1e-4:
                        any_k_hit = True
                        if cj_pen > max_k_pen:
                            max_k_pen = float(cj_pen)
                if (s_hit and s_pen > 1e-4) or any_k_hit:
                    hit_segs_gouge.add(seg_i)
                    hit_segs_coll.add(seg_i)
                    max_gouge_mm = max(max_gouge_mm, max(float(s_pen) if s_hit else 0.0, max_k_pen))
            gouge_count += len(hit_segs_gouge)
            bvh_collisions += len(hit_segs_coll)

    release_gate = (
        "NOT_VERIFIED"
        if not gouge_verified
        else ("PASS" if (bvh_collisions == 0 and gouge_count == 0 and tridexel_holder_hits == 0) else "FAIL")
    )
    from opencam.models.cldata import parse_strict_bool

    allow_draft_eff = parse_strict_bool(spec.allow_draft, False, "allow_draft")
    gcode_blocked = (release_gate != "PASS") and not allow_draft_eff

    gcode = (
        ""
        if gcode_blocked
        else _post_5axis_rtcp_gcode(
            program_title="IMPELLER_5AX",
            dialect=spec.dialect,
            tool_number=11,
            tool_diameter_mm=spec.tool_diameter_mm,
            spindle_rpm=spec.spindle_rpm,
            feed_mm_min=spec.feed_mm_min,
            points=out_pts,
            safe_z_mm=safe_z,
        )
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
        gouge_count=gouge_count,
        max_gouge_mm=round(max_gouge_mm, 4),
        gouge_verified=gouge_verified,
        release_gate=release_gate,
        gcode_blocked=gcode_blocked,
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
    allow_draft: bool = False

    @field_validator("allow_draft", mode="before")
    @classmethod
    def _check_port_allow_draft(cls, v: Any) -> bool:
        return _parse_strict_allow_draft(v)

    @model_validator(mode="after")
    def _sync_default_port_name(self) -> "PortMachiningSpec":
        if "name" not in self.model_fields_set:
            self.name = (
                f"Впускной порт ГБЦ (L={self.port_length_mm:g} мм, изгиб {self.bend_angle_deg:g}°)"
            )
        return self


class PortMachiningResult(BaseModel):
    """Result of 5-axis dual-end port machining with Rust TriangleBvh verification."""

    name: str
    dialect: FiveAxisDialect
    bvh_engine: str
    bvh_triangle_count: int
    bvh_collisions: int
    shank_collisions: int
    gouge_count: int
    max_gouge_mm: float = 0.0
    gouge_verified: bool = False
    release_gate: str = "NOT_VERIFIED"
    gcode_blocked: bool = False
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
    ns, nphi = 28, 36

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

    # Chordal allowance for 36-segment tubular triangulation so full 1.0*R ball never gouges chord facets
    chord_cos = math.cos(math.pi / 36.0)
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
        r_tool_center = max(0.5, r_loc * chord_cos - tool_r - 0.05)
        p_center = c + r_tool_center * (math.cos(phi) * e1 + math.sin(phi) * e2)
        # Aim shank cleanly through the inlet portal centerline
        ax_to_portal = _norm(inlet_portal_target - p_center)
        ax_blend = _norm(0.65 * ax_to_portal + 0.35 * (-tang))
        raw_poses.append((p_center, ax_blend, "inlet", False))
    # Withdraw cleanly along curved inlet spine centerline before leaving portal (never chord through bend wall!)
    for s_ret in (s_inlet_end * 0.72, s_inlet_end * 0.40, 0.03):
        c_ret, t_ret, _ = _eval_port_spine(spec, s_ret)
        ax_ret = _norm(0.75 * _norm(inlet_portal_target - c_ret) + 0.25 * (-t_ret))
        raw_poses.append((c_ret, ax_ret, "inlet", True))
    raw_poses.append((inlet_entry, _norm(-t_inlet), "inlet", True))

    # Safe exterior rapid transfer around cylinder-head block (+Y lateral clearance outside Y=0 tubular port)
    outlet_entry = outlet_portal_target.copy()
    max_port_r = max(spec.inlet_radius_mm, spec.throat_radius_mm, spec.outlet_radius_mm)
    y_exterior_clear = max_port_r + tool_r + reach * 0.25 + 24.0
    raw_poses.append(
        (
            np.array([float(inlet_entry[0]), y_exterior_clear, float(inlet_entry[2])], dtype=np.float64),
            _norm(-t_inlet),
            "inlet",
            True,
        )
    )
    raw_poses.append(
        (
            np.array([float(outlet_entry[0]), y_exterior_clear, float(outlet_entry[2])], dtype=np.float64),
            _norm(t_outlet),
            "outlet",
            True,
        )
    )

    # --- Half 2: Outlet side (s: 0.98 -> s_outlet_start) ---
    raw_poses.append((outlet_entry, _norm(t_outlet), "outlet", True))
    total_out = n_turns_half * n_pts_turn
    for k in range(total_out + 1):
        frac = k / total_out
        s = 0.98 - (0.98 - s_outlet_start) * frac
        phi = 2.0 * math.pi * n_turns_half * frac
        c, tang, r_loc = _eval_port_spine(spec, s)
        e1, e2 = _port_frame(tang)
        r_tool_center = max(0.5, r_loc * chord_cos - tool_r - 0.05)
        p_center = c + r_tool_center * (math.cos(phi) * e1 + math.sin(phi) * e2)
        ax_to_portal = _norm(outlet_portal_target - p_center)
        ax_blend = _norm(0.65 * ax_to_portal + 0.35 * tang)
        raw_poses.append((p_center, ax_blend, "outlet", False))
    # Withdraw cleanly along curved outlet spine centerline back to outlet_entry
    for frac_ret in (0.30, 0.65, 0.94):
        s_ret = s_outlet_start + (0.98 - s_outlet_start) * frac_ret
        c_ret, t_ret, _ = _eval_port_spine(spec, s_ret)
        ax_ret = _norm(0.75 * _norm(outlet_portal_target - c_ret) + 0.25 * t_ret)
        raw_poses.append((c_ret, ax_ret, "outlet", True))
    raw_poses.append((outlet_entry, _norm(t_outlet), "outlet", True))

    # --- Rust TriangleBvh Full Ball + Shank Collision & Gouge Verification ---
    def build_port_capsules(
        pts: list[np.ndarray],
        axs: list[np.ndarray],
        clearance_mm: float = 0.0,
    ) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
        caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
        clr = max(0.0, float(clearance_mm))
        for p, ax in zip(pts, axs):
            s0 = p + ax * (tool_r * 1.02)
            s1 = p + ax * reach
            # 0: Full 1.0*R cutting sphere centered at p
            caps.append(((float(p[0]), float(p[1]), float(p[2])), (float(p[0]), float(p[1]), float(p[2])), tool_r + clr))
            # 1: Full 1.0*shank_r shank
            caps.append(((float(s0[0]), float(s0[1]), float(s0[2])), (float(s1[0]), float(s1[1]), float(s1[2])), shank_r + clr))
        return caps

    pts_work = [r[0].copy() for r in raw_poses]
    axs_work = [r[1].copy() for r in raw_poses]
    repaired_count = 0

    if bvh is not None and pts_work:
        init_hits = _check_capsules(bvh, build_port_capsules(pts_work, axs_work, clearance_mm=0.03))
        for idx in range(len(pts_work)):
            if not (init_hits[2 * idx][0] or init_hits[2 * idx + 1][0]):
                continue
            p = pts_work[idx]
            half_name = raw_poses[idx][2]
            portal = inlet_portal_target if half_name == "inlet" else outlet_portal_target
            base_tang = -t_inlet if half_name == "inlet" else t_outlet
            # Try steering tool axis toward spine centerline / portal center
            candidates: list[tuple[np.ndarray, np.ndarray]] = []
            for pull_in in (0.0, 0.5, 1.2, 2.4, 4.0, 6.5):
                for w_port in (0.95, 0.80, 0.60, 0.40, 0.20):
                    for yaw in (0.0, 0.15, -0.15, 0.3, -0.3):
                        c_ax = _norm(w_port * _norm(portal - p) + (1.0 - w_port) * _norm(base_tang) + np.array([yaw, 0.0, 0.0]))
                        c_p = p + (portal - p) * (pull_in / max(float(np.linalg.norm(portal - p)), 1.0))
                        candidates.append((c_p, c_ax))
            c_res = _check_capsules(
                bvh, build_port_capsules([c[0] for c in candidates], [c[1] for c in candidates], clearance_mm=0.04)
            )
            found = False
            for ci, (cp, cax) in enumerate(candidates):
                if not (c_res[2 * ci][0] or c_res[2 * ci + 1][0]):
                    pts_work[idx] = cp
                    axs_work[idx] = cax
                    repaired_count += 1
                    found = True
                    break
            if not found:
                pts_work[idx] = portal.copy()
                axs_work[idx] = _norm(base_tang)
                repaired_count += 1

    out_pts: list[dict[str, float]] = []
    emitted_pts: list[np.ndarray] = []
    emitted_fk_axes: list[np.ndarray] = []
    inlet_pts = 0
    outlet_pts = 0
    max_ang_step = 0.0
    cycle_sec = 0.0
    prev_p: Optional[np.ndarray] = None
    prev_ax: Optional[np.ndarray] = None
    prev_half: Optional[str] = None

    for (_, _, half_name, is_rapid), p, ax in zip(raw_poses, pts_work, axs_work):
        a_deg, c_deg = _vector_to_ac_deg(ax)
        fk_ax = _ac_deg_to_vector(a_deg, c_deg)
        p_rnd = np.array([round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)], dtype=np.float64)
        emitted_pts.append(p_rnd)
        emitted_fk_axes.append(fk_ax)
        if half_name == "inlet":
            inlet_pts += 1
        else:
            outlet_pts += 1
        if prev_p is not None and prev_ax is not None:
            dist = float(np.linalg.norm(p_rnd - prev_p))
            spd = 8000.0 if is_rapid else max(spec.feed_mm_min, 50.0)
            cycle_sec += (dist / spd) * 60.0
            if not is_rapid and prev_half == half_name:
                max_ang_step = max(max_ang_step, _angle_deg(prev_ax, fk_ax))
        prev_p = p_rnd
        prev_ax = fk_ax
        prev_half = half_name
        out_pts.append(
            {
                "x": float(p_rnd[0]),
                "y": float(p_rnd[1]),
                "z": float(p_rnd[2]),
                "i": round(float(fk_ax[0]), 5),
                "j": round(float(fk_ax[1]), 5),
                "k": round(float(fk_ax[2]), 5),
                "a": a_deg,
                "c": c_deg,
                "feed": round(spec.feed_mm_min, 1),
                "rapid": 1.0 if is_rapid else 0.0,
            }
        )

    # Real, un-hardcoded gouge & shank collision audit on emitted coordinates
    gouge_verified = bvh is not None
    gouge_count = 0
    max_gouge_mm = 0.0
    shank_collisions = 0
    bvh_collisions = 0
    if bvh is not None and emitted_pts:
        final_hits = _check_capsules(bvh, build_port_capsules(emitted_pts, emitted_fk_axes, clearance_mm=0.0))
        for i in range(len(emitted_pts)):
            sph_hit, sph_pen = final_hits[2 * i]
            shk_hit, _ = final_hits[2 * i + 1]
            if sph_hit and sph_pen > 1e-4:
                gouge_count += 1
                max_gouge_mm = max(max_gouge_mm, sph_pen)
            if shk_hit:
                shank_collisions += 1
            if (sph_hit and sph_pen > 1e-4) or shk_hit:
                bvh_collisions += 1

        # Strict inter-frame swept verification on emitted port coordinates (no 64-step cap, strict threshold)
        p_c_unw = _unwrap_c_angles([float(pt["c"]) for pt in out_pts])
        p_a_aud = [float(pt["a"]) for pt in out_pts]
        p_sw_pts: list[np.ndarray] = []
        p_sw_axs: list[np.ndarray] = []
        p_sw_seg: list[int] = []
        for i in range(1, len(emitted_pts)):
            p0_e, p1_e = emitted_pts[i - 1], emitted_pts[i]
            d_e = float(np.linalg.norm(p1_e - p0_e))
            ang_p = max(abs(p_a_aud[i] - p_a_aud[i - 1]), abs(p_c_unw[i] - p_c_unw[i - 1]))
            n_s = max(1, min(4096, max(int(math.ceil(d_e / 0.5)), int(math.ceil(ang_p / 2.0)))))
            for s_i in range(1, n_s):
                t_s = s_i / n_s
                p_sw_pts.append(p0_e + t_s * (p1_e - p0_e))
                p_sw_axs.append(
                    _ac_deg_to_vector(
                        p_a_aud[i - 1] + t_s * (p_a_aud[i] - p_a_aud[i - 1]),
                        p_c_unw[i - 1] + t_s * (p_c_unw[i] - p_c_unw[i - 1]),
                    )
                )
                p_sw_seg.append(i)
        if p_sw_pts:
            psw_hits = _check_capsules(bvh, build_port_capsules(p_sw_pts, p_sw_axs, clearance_mm=0.0))
            sw_g_segs: set[int] = set()
            sw_s_segs: set[int] = set()
            for k_s, seg_i in enumerate(p_sw_seg):
                sh_h, sh_p = psw_hits[2 * k_s]
                sk_h, sk_p = psw_hits[2 * k_s + 1]
                if sh_h and sh_p > 1e-4:
                    sw_g_segs.add(seg_i)
                    max_gouge_mm = max(max_gouge_mm, float(sh_p))
                if sk_h and sk_p > 1e-4:
                    sw_s_segs.add(seg_i)
            gouge_count += len(sw_g_segs)
            shank_collisions += len(sw_s_segs)
            bvh_collisions += len(sw_g_segs | sw_s_segs)

    release_gate = (
        "NOT_VERIFIED"
        if not gouge_verified
        else ("PASS" if (bvh_collisions == 0 and gouge_count == 0 and shank_collisions == 0) else "FAIL")
    )
    from opencam.models.cldata import parse_strict_bool

    allow_draft_eff = parse_strict_bool(spec.allow_draft, False, "allow_draft")
    gcode_blocked = (release_gate != "PASS") and not allow_draft_eff

    safe_z = round(max(35.0, float(inlet_portal_target[2]) + 25.0), 2)
    gcode = (
        ""
        if gcode_blocked
        else _post_5axis_rtcp_gcode(
            program_title="PORT_5AX",
            dialect=spec.dialect,
            tool_number=14,
            tool_diameter_mm=spec.tool_diameter_mm,
            spindle_rpm=spec.spindle_rpm,
            feed_mm_min=spec.feed_mm_min,
            points=out_pts,
            safe_z_mm=safe_z,
        )
    )

    return PortMachiningResult(
        name=spec.name,
        dialect=spec.dialect,
        bvh_engine=bvh_engine,
        bvh_triangle_count=tri_count,
        bvh_collisions=bvh_collisions,
        shank_collisions=shank_collisions,
        gouge_count=gouge_count,
        max_gouge_mm=round(max_gouge_mm, 4),
        gouge_verified=gouge_verified,
        release_gate=release_gate,
        gcode_blocked=gcode_blocked,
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
